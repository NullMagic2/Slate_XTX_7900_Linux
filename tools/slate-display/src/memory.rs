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
    pub live: bool,
    pub shared: bool,
    pub steps: i32,
    initial_shared: bool,
    initial_steps: i32,
    status_query: Option<(Child, std::time::Instant)>,
    pub pending: Option<Child>,
    pub list: Value,
    pub draft_gpu: String,
    pub draft_power: String,
    pub draft_cores: Vec<usize>,
    pub search: Search,
    pub file: Option<String>,
    pub picker: Option<Child>,
    pub filter: usize,
}

fn ctl_read_bin() -> String {
    std::env::var("SLATE_XTX_CTL").unwrap_or_else(|_| CTL.into())
}

impl Memory {
    pub fn read() -> Self {
        let state = Command::new(ctl_read_bin())
            .arg("gui-status")
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| serde_json::from_slice(&o.stdout).ok());
        Self::from_state(state.unwrap_or_default())
    }

    // The Memory page and application picker must work even when probing
    // the driver is slow. Only the controls backed by gui-status need to wait.
    pub fn begin_read() -> Self {
        let query = Command::new(ctl_read_bin())
            .arg("gui-status")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn()
            .ok()
            .map(|child| (child, std::time::Instant::now()));
        Self { status_query: query, ..Self::from_state(Value::Null) }
    }

    pub fn loading(&self) -> bool {
        self.status_query.is_some()
    }

    pub fn poll_status(&mut self) -> bool {
        let Some((child, started)) = self.status_query.as_mut() else { return false };
        match child.try_wait() {
            Ok(None) => {
                if started.elapsed() >= std::time::Duration::from_secs(5) {
                    let _ = child.kill();
                }
                return false;
            }
            Ok(Some(_)) => (),
            Err(_) => {
                self.status_query = None;
                return true;
            }
        }
        let (child, _) = self.status_query.take().unwrap();
        if let Some(state) = child.wait_with_output().ok()
            .filter(|o| o.status.success())
            .and_then(|o| serde_json::from_slice(&o.stdout).ok())
        {
            self.update_status(state);
        }
        true
    }

    fn from_state(state: Value) -> Self {
        let mut memory = Self::default();
        memory.update_status(state);
        memory
    }

    // Preserve a picker, search or draft assignment opened during detection.
    fn update_status(&mut self, state: Value) {
        let supported = state["supported"] == true;
        let available = supported && state["integrated"] == true;
        let shared = available && state["shared"] == true;
        let steps = ((state["mib"].as_i64().unwrap_or(2048) + 256) / 512).clamp(1, 16) as i32;
        self.integrated_card = field(&state, "integrated_card").into();
        self.card = field(&state, "card").into();
        self.available = available;
        self.supported = supported;
        self.live = state["live"].as_bool().unwrap_or(true);
        self.shared = shared;
        self.steps = steps;
        self.initial_shared = shared;
        self.initial_steps = steps;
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

    pub fn core_count(&self) -> usize {
        self.list["cores"].as_array().map_or(0, |a| a.len())
    }

    pub fn thread_count(&self) -> usize {
        self.list["cores"].as_array().map_or(0, |cores| {
            cores
                .iter()
                .map(|c| c["cpus"].as_array().map_or(1, |cpus| cpus.len().max(1)))
                .sum()
        })
    }

    pub fn max_dedicated_cores(&self) -> usize {
        self.core_count().saturating_sub(1)
    }

    pub fn toggle_core(&mut self, core: usize) -> Result<(), Failure> {
        let total = self.core_count();
        if total <= 1 {
            return Err("At least two CPU cores are required.".into());
        }
        if core >= total {
            return Err("CPU core unavailable. Reopen the list.".into());
        }
        if let Some(pos) = self.draft_cores.iter().position(|&c| c == core) {
            self.draft_cores.remove(pos);
            return Ok(());
        }
        if self.draft_cores.len() + 1 >= total {
            return Err("Leave at least one CPU core free for the system.".into());
        }
        self.draft_cores.push(core);
        self.draft_cores.sort_unstable();
        self.draft_cores.dedup();
        Ok(())
    }

    pub fn clear_cores(&mut self) {
        self.draft_cores.clear();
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
                        && cores_of(r).is_empty()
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

pub fn cores_of(item: &Value) -> Vec<usize> {
    let mut cores: Vec<usize> = item["cores"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_u64().and_then(|n| usize::try_from(n).ok()))
                .collect()
        })
        .unwrap_or_default();
    cores.sort_unstable();
    cores.dedup();
    cores
}

pub fn format_cores(cores: &[usize]) -> String {
    let mut ranges = Vec::new();
    let mut i = 0;
    while i < cores.len() {
        let start = cores[i];
        let mut end = start;
        while i + 1 < cores.len() && cores[i + 1] == end + 1 {
            i += 1;
            end = cores[i];
        }
        if end >= start + 2 {
            ranges.push(format!("{start}–{end}"));
        } else if end == start + 1 {
            ranges.push(start.to_string());
            ranges.push(end.to_string());
        } else {
            ranges.push(start.to_string());
        }
        i += 1;
    }
    ranges.join(", ")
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
    fn delayed_status_preserves_application_edits() {
        let mut m = Memory::default();
        m.list = json!({"apps":[{"id":"probe.desktop"}]});
        m.search.set_text("probe");
        m.draft_gpu = "0000:11:00.0".into();
        m.draft_power = "balanced".into();
        // The helper cannot finish until the test releases its input.
        use std::io::Write;
        use std::process::Stdio;
        let mut query = Command::new("cat")
            .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
        let mut input = query.stdin.take().unwrap();
        m.status_query = Some((query, std::time::Instant::now()));
        assert!(!m.poll_status());
        assert!(m.loading());
        input.write_all(br#"{"supported":true,"integrated":true,"shared":true,"mib":2048}"#).unwrap();
        drop(input);
        m.status_query.as_mut().unwrap().0.wait().unwrap();
        assert!(m.poll_status());
        assert!(!m.loading());
        assert!(m.shared && !m.changed());
        assert_eq!(m.steps, 4);
        assert_eq!(m.search.0.text(), "probe");
        assert_eq!(m.list["apps"][0]["id"], json!("probe.desktop"));
        assert_eq!(m.draft_gpu, "0000:11:00.0");
        assert_eq!(m.draft_power, "balanced");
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

    #[test]
    fn saved_non_live_status_enables_memory_and_auto_offload_controls() {
        let m = Memory::from_state(json!({
            "card": "0000:03:00.0",
            "supported": true,
            "integrated": true,
            "integrated_card": "0000:11:00.0",
            "shared": true,
            "mib": 2048,
            "live": false
        }));
        assert!(m.supported && m.available && m.shared && !m.live);
        assert_eq!(m.card, "0000:03:00.0");
        assert_eq!(m.integrated_card, "0000:11:00.0");
        assert_eq!(m.steps, 4);
        assert!(!m.changed());
        let rows = m.rows(Dialog::Gpus(0));
        assert!(rows.iter().any(|r| field(r, "id") == "auto"));
    }

    #[test]
    fn cpu_core_selection_allows_multiple_but_never_all() {
        let mut m = Memory::default();
        m.list = json!({
            "apps": [
                {"id": "a.desktop", "name": "Alpha", "gpu": "", "power": "", "cores": [0, 2]},
                {"id": "b.desktop", "name": "Beta", "gpu": "", "power": "", "cores": []}
            ],
            "cores": [
                {"id": 0, "cpus": [0, 4]},
                {"id": 1, "cpus": [1, 5]},
                {"id": 2, "cpus": [2, 6]},
                {"id": 3, "cpus": [3, 7]}
            ]
        });
        assert_eq!(m.core_count(), 4);
        assert_eq!(m.thread_count(), 8);
        assert_eq!(m.max_dedicated_cores(), 3);
        m.toggle_core(2).unwrap();
        m.toggle_core(0).unwrap();
        m.toggle_core(1).unwrap();
        assert_eq!(m.draft_cores, vec![0, 1, 2]);
        assert_eq!(format_cores(&m.draft_cores), "0–2");
        assert!(m.toggle_core(3).is_err());
        assert_eq!(m.draft_cores, vec![0, 1, 2]);
        m.toggle_core(1).unwrap();
        assert_eq!(m.draft_cores, vec![0, 2]);
        assert_eq!(format_cores(&m.draft_cores), "0, 2");
        m.filter = 2;
        let assigned = m.rows(Dialog::Apps);
        assert_eq!(assigned.len(), 1);
        assert_eq!(field(assigned[0], "id"), "a.desktop");
        m.clear_cores();
        assert!(m.draft_cores.is_empty());

        m.list["cores"] = json!([{"id": 0, "cpus": [0]}]);
        assert_eq!(m.max_dedicated_cores(), 0);
        assert!(m.toggle_core(0).is_err());
    }
}
