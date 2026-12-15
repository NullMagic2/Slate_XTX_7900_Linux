use crate::{
    Dialog, Failure,
    json::{self as serde_json, Value},
};
use std::process::{Child, Command};

const CTL: &str = "/usr/bin/slate-xtx-ctl";
pub const DESCRIPTION: &str = "Keep the desktop responsive using shared graphics memory while maximizing external GPU memory available to applications.";
pub const APP_POWER_PLANS: [(&str, &str); 5] = [
    ("", "Global plan (default)"),
    ("power-saver", "Power Saver"),
    ("balanced", "Balanced"),
    ("gaming", "Gaming"),
    ("compute", "Compute"),
];

pub struct Search(pub hex_toolkit::editable::EditableModel);

impl Default for Search {
    fn default() -> Self {
        let entry = hex_toolkit::editable::EditableModel::new("").unwrap();
        entry.set_max_length(100).unwrap();
        Self(entry)
    }
}

impl Search {
    pub fn set_text(&self, text: &str) {
        self.0.select_region(0, None);
        let _ = self.0.replace_selection(text);
    }

    #[allow(dead_code)]
    pub fn edit(&self, sym: u32, shift: bool, ctrl: bool) -> bool {
        let e = &self.0;
        match sym {
            0x61 | 0x41 if ctrl => e.select_region(0, None),
            0xff08 => return e.delete_backward().is_ok(),
            0xffff => return e.delete_forward().is_ok(),
            0xff50 | 0xff51 | 0xff53 | 0xff57 => {
                let pos = e.get_selection_bounds();
                let end = match sym {
                    0xff50 => 0,
                    0xff51 => pos.cursor.saturating_sub(1),
                    0xff53 => (pos.cursor + 1).min(e.length()),
                    _ => e.length(),
                };
                if shift {
                    e.select_region(pos.anchor, Some(end))
                } else {
                    e.set_position(Some(end))
                }
            }
            _ if !ctrl => {
                if let Some(c) =
                    hex_toolkit::keysym::keyval_to_unicode(sym).filter(|c| !c.is_control())
                {
                    return e.replace_selection(&c.to_string()).is_ok();
                }
                return false;
            }
            _ => return false,
        }
        true
    }
}

#[derive(Default)]
pub struct Memory {
    pub card: String,
    pub integrated_card: String,
    pub available: bool,
    pub supported: bool,
    pub shared: bool,
    pub steps: i32,
    initial_shared: bool,
    initial_steps: i32,
    pub pending: Option<Child>,
    pub list: Value,
    pub search: Search,
    pub file: Option<String>,
    pub picker: Option<Child>,
    pub filter: usize,
}

impl Memory {
    pub fn read() -> Self {
        let state = Command::new(CTL)
            .arg("gui-status")
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| serde_json::from_slice(&o.stdout).ok());
        Self::from_state(state.unwrap_or_default())
    }

    fn from_state(state: Value) -> Self {
        let supported = state["supported"] == true;
        let available = supported && state["integrated"] == true;
        let shared = available && state["shared"] == true;
        let steps = ((state["mib"].as_i64().unwrap_or(2048) + 256) / 512).clamp(1, 16) as i32;
        Self {
            integrated_card: field(&state, "integrated_card").into(),
            card: state["card"].as_str().unwrap_or_default().into(),
            available,
            supported,
            shared,
            steps,
            initial_shared: shared,
            initial_steps: steps,
            ..Default::default()
        }
    }

    pub fn changed(&self) -> bool {
        self.shared != self.initial_shared || self.steps != self.initial_steps
    }

    pub fn apply(&mut self) -> Result<bool, Failure> {
        if self.card.is_empty()
            || (self.shared && !self.available)
            || !(1..=16).contains(&self.steps)
        {
            return Err("Memory controls unavailable".into());
        }
        if !self.changed() {
            return Ok(false);
        }
        self.pending = Some(
            Command::new("/usr/bin/pkexec")
                .args([
                    CTL,
                    "--card",
                    &self.card,
                    "set-gui",
                    if self.shared { "shared" } else { "vram" },
                    &(self.steps * 512).to_string(),
                ])
                .spawn()?,
        );
        Ok(true)
    }

    pub fn rows(&self, dialog: Dialog) -> Vec<&Value> {
        let apps = dialog == Dialog::Apps;
        let mut rows = vec![];
        if !apps {
            rows.push(&Value::Null);
            if self.shared {
                rows.push(auto_gpu_row());
            }
        }
        if let Some(items) = self.list[if apps { "apps" } else { "gpus" }].as_array() {
            let query = self.search.0.text().to_lowercase();
            rows.extend(items.iter().filter(|r| {
                if !apps {
                    return true;
                }
                if self.filter == 1 && r["running"] != true
                    || self.filter == 2
                        && field(r, "gpu").is_empty()
                        && field(r, "power").is_empty()
                {
                    return false;
                }
                ["name", "id"]
                    .iter()
                    .any(|k| field(r, k).to_lowercase().contains(&query))
            }));
        }
        rows
    }
}

fn auto_gpu_row() -> &'static Value {
    static AUTO: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
    AUTO.get_or_init(|| json!({"id": "auto", "name": "Coordinated (Auto-offload)"}))
}

pub fn field<'a>(item: &'a Value, key: &str) -> &'a str {
    item[key].as_str().unwrap_or("")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn search_edits_unicode_and_filters_running_apps() {
        let mut m = Memory::default();
        m.list =
            json!({"apps":[{"name":"App One","running":true},{"name":"App Two","running":false}]});
        m.filter = 1;
        assert_eq!(m.rows(Dialog::Apps).len(), 1);
        assert!(m.search.edit(0x010003b1, false, false));
        assert_eq!(m.search.0.text(), "α");
        assert!(m.rows(Dialog::Apps).is_empty());
        assert!(m.search.edit(0x61, false, true));
        assert!(m.search.edit(0x41, false, false));
        assert_eq!(m.search.0.text(), "A");
        assert_eq!(m.rows(Dialog::Apps).len(), 1);
        assert!(m.search.edit(0xff08, false, false));
        assert_eq!(m.search.0.text(), "");
    }

    #[test]
    fn coordination_needs_integrated_graphics() {
        for (integrated, supported) in [(false, true), (true, false), (true, true)] {
            let mut m = Memory::from_state(
                json!({"card":"0000:03:00.0","integrated":integrated,"supported":supported,"shared":true,"mib":4096}),
            );
            assert_eq!(m.available, integrated && supported);
            assert_eq!(m.shared, m.available);
            assert_eq!(m.steps, 8);
            assert!(!m.changed());
            assert_eq!(m.apply().unwrap(), false);
            assert!(m.pending.is_none());
            m.steps = 6;
            assert!(m.changed());
        }
    }
}
