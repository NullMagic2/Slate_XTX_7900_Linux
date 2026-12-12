use crate::{Action, App, Canvas, Dialog, Failure, Hit, button, card};
use serde_json::Value;
use std::process::{Child, Command};

const CTL: &str = "/usr/bin/slate-xtx-ctl";
const PAGE: usize = 6;
const DESCRIPTION: &str = "Keep the desktop responsive using shared graphics memory while maximizing external GPU memory available to applications.";

pub struct Search(pub hex_toolkit::editable::EditableModel);

impl Default for Search {
    fn default() -> Self {
        let entry = hex_toolkit::editable::EditableModel::new("").unwrap();
        entry.set_max_length(100).unwrap();
        Self(entry)
    }
}

impl Search {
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

fn draw_search(p: &mut Canvas, app: &App, hits: &mut Vec<Hit>) {
    let c = app.ui.colors();
    let focused = app.focus == Some(Action::Search);
    let entry = &app.memory.search.0;
    let text = entry.text();
    let edge = if focused { c.accent } else { c.muted };
    p.round(179, 170, 632, 42, 10, edge);
    p.round(181, 172, 628, 38, 8, c.bg);
    p.dot(200, 189, 7, edge);
    p.dot(200, 189, 5, c.bg);
    p.line(205, 194, 210, 199, edge);
    let mut start = 0;
    let cursor = entry.get_position();
    let prefix = |p: &mut Canvas, a, b| {
        p.text_width(
            &text.chars().skip(a).take(b - a).collect::<String>(),
            15,
            c.text,
        )
    };
    while start < cursor && prefix(p, start, cursor) > 535 {
        start += 1;
    }
    let mut end = entry.length();
    while end > cursor && prefix(p, start, end) > 535 {
        end -= 1;
    }
    if text.is_empty() {
        p.text_fit(
            227,
            191,
            app.ui.tr("Search applications"),
            15,
            false,
            c.muted,
            0,
            535,
        );
    } else {
        let sel = entry.selection_bounds();
        if focused && !sel.is_empty() {
            let left = prefix(p, start, sel.start.max(start));
            let right = prefix(p, start, sel.end.min(end));
            p.rect(223 + left, 180, right - left, 22, c.selected);
        }
        p.text(
            223,
            191,
            &text
                .chars()
                .skip(start)
                .take(end - start)
                .collect::<String>(),
            15,
            false,
            c.text,
            0,
        );
        p.line(783, 186, 793, 196, c.muted);
        p.line(783, 196, 793, 186, c.muted);
    }
    if focused {
        let dx = prefix(p, start, cursor);
        p.rect(223 + dx, 181, 2, 20, c.accent);
    }
    hits.push(Hit(
        Action::Search,
        179,
        170,
        if text.is_empty() { 632 } else { 590 },
        42,
    ));
    if !text.is_empty() {
        hits.push(Hit(Action::ClearSearch, 769, 170, 42, 42));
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
        Self {
            integrated_card: field(&state, "integrated_card").into(),
            card: state["card"].as_str().unwrap_or_default().into(),
            available,
            supported,
            shared,
            steps: ((state["mib"].as_i64().unwrap_or(2048) + 256) / 512).clamp(1, 16) as i32,
            ..Default::default()
        }
    }

    pub fn apply(&mut self) -> Result<(), Failure> {
        if self.card.is_empty()
            || (self.shared && !self.available)
            || !(1..=16).contains(&self.steps)
        {
            return Err("Memory controls unavailable".into());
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
        Ok(())
    }

    pub fn rows(&self, dialog: Dialog) -> Vec<&Value> {
        let apps = dialog == Dialog::Apps;
        let mut rows = vec![];
        if !apps {
            rows.push(&Value::Null);
        }
        if let Some(items) = self.list[if apps { "apps" } else { "gpus" }].as_array() {
            let query = self.search.0.text().to_lowercase();
            rows.extend(items.iter().filter(|r| {
                if !apps {
                    return true;
                }
                if self.filter == 1 && r["running"] != true
                    || self.filter == 2 && field(r, "gpu").is_empty()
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

fn field<'a>(item: &'a Value, key: &str) -> &'a str {
    item[key].as_str().unwrap_or("")
}

pub fn render(p: &mut Canvas, app: &App, hits: &mut Vec<Hit>) {
    use Action::*;
    let c = app.ui.colors();
    let t = |s: &'static str| app.ui.tr(s);
    let m = &app.memory;
    let busy = m.pending.is_some();
    let gpu_page = matches!(app.dialog, Dialog::Gpus(_));
    card(p, c, 145, 50, 700, 566);
    let title = match app.dialog {
        Dialog::Memory => "Video RAM Coordination",
        Dialog::Apps => "Discrete GPU assignments",
        _ => "Choose a GPU",
    };
    p.text_fit(179, 96, t(title), 23, true, c.text, 0, 530);
    if app.dialog != Dialog::Apps {
        p.rect(179, 130, 632, 1, c.border);
    }
    if app.dialog == Dialog::Memory {
        let x = 761;
        p.round(
            x,
            83,
            50,
            26,
            13,
            if m.shared {
                c.accent
            } else if m.available {
                c.track
            } else {
                c.button
            },
        );
        p.dot(
            x + if m.shared { 37 } else { 13 },
            96,
            10,
            if !m.available {
                c.muted
            } else if m.shared {
                c.on_accent
            } else {
                c.text
            },
        );
        if m.available {
            hits.push(Hit(Coordination, x - 6, 76, 62, 40));
        }
        let desc = t(DESCRIPTION);
        let mut start = 0;
        for (index, word) in desc.split_whitespace().enumerate() {
            if index > 0 && start + word.len() / 2 > desc.len() / 2 {
                break;
            }
            start += word.len() + 1;
        }
        let (first, second) = desc.split_at(start.min(desc.len()));
        p.text_fit(179, 161, first, 16, false, c.text, 0, 632);
        p.text_fit(179, 185, second, 16, false, c.text, 0, 632);
        if !m.card.is_empty() && m.supported {
            let reason = if !m.available {
                "Integrated GPU unavailable. Check the BIOS setting."
            } else if m.shared {
                "Shared system memory"
            } else {
                "Local video memory"
            };
            p.dot(185, 225, 4, if m.available { c.accent } else { c.muted });
            p.text_fit(199, 225, t(reason), 14, true, c.muted, 0, 610);
        } else {
            p.rect(179, 230, 632, 1, c.border);
        }
        p.text_fit(179, 278, t("Reserved GUI memory"), 17, true, c.text, 0, 470);
        let format = |v: i32| {
            if v % 2 == 0 {
                format!("{} GB", v / 2)
            } else {
                format!("{}{}5 GB", v / 2, if app.ui.lang == 0 { "." } else { "," })
            }
        };
        let color = if m.card.is_empty() { c.muted } else { c.accent };
        let w = (m.steps - 1) * 41;
        p.text(
            811,
            278,
            if m.card.is_empty() {
                "—".into()
            } else {
                format(m.steps)
            }
            .as_str(),
            18,
            true,
            color,
            2,
        );
        p.round(187, 310, 615, 6, 3, c.track);
        if !m.card.is_empty() {
            if w > 0 {
                p.round(187, 310, w, 6, 3, color);
            }
            p.dot(187 + w, 313, 9, c.text);
            p.dot(187 + w, 313, 5, color);
            hits.push(Hit(Reserve, 177, 296, 635, 34));
        }
        p.text(179, 348, &format(1), 13, false, c.muted, 0);
        p.text(811, 348, &format(16), 13, false, c.muted, 2);
        p.rect(179, 376, 632, 1, c.border);
        p.round(179, 403, 632, 80, 12, c.button);
        p.text_fit(
            197,
            428,
            t("Discrete GPU assignments"),
            16,
            true,
            c.text,
            0,
            560,
        );
        p.text_fit(
            197,
            456,
            t("Only selected applications use a GPU override."),
            14,
            false,
            c.muted,
            0,
            560,
        );
        p.line(781, 437, 787, 443, c.text);
        p.line(787, 443, 781, 449, c.text);
        hits.push(Hit(Apps, 179, 403, 632, 80));
        if !m.card.is_empty() {
            button(
                p,
                c,
                619,
                548,
                192,
                if busy {
                    t("Applying…")
                } else {
                    t("Apply changes")
                },
                true,
            );
            hits.push(Hit(Commit, 619, 548, 192, 40));
            button(p, c, 381, 548, 218, t("Reset to defaults"), false);
            hits.push(Hit(Reset, 381, 548, 218, 40));
        }
    } else {
        if !gpu_page {
            for (i, label) in ["All applications", "Running", "Selected"]
                .iter()
                .enumerate()
            {
                let x = [179, 395, 611][i];
                let w = 200;
                button(p, c, x, 119, w, t(label), m.filter == i);
                hits.push(Hit(Filter(i), x, 119, w, 40));
            }
        }
        let selected = if let Dialog::Gpus(i) = app.dialog {
            Some(&m.list["apps"][i])
        } else {
            None
        };
        if let Some(item) = selected {
            let info = format!(
                "{}  ·  {}",
                field(item, "name"),
                t("Takes effect on next launch")
            );
            p.text_fit(179, 160, &info, 15, false, c.muted, 0, 630);
        } else {
            draw_search(p, app, hits);
            button(p, c, 334, 548, 143, t("From file…"), m.file.is_some());
            hits.push(Hit(FromFile, 334, 548, 143, 40));
        }
        let rows = m.rows(app.dialog);
        let pages = rows.len().div_ceil(PAGE).max(1);
        for (i, item) in rows.iter().enumerate().skip(app.page * PAGE).take(PAGE) {
            let y = (if gpu_page { 193 } else { 222 }) + 47 * (i % PAGE) as i32;
            let id = field(item, "id");
            let gpu = field(item, "gpu");
            let active = selected.map_or(!gpu.is_empty(), |a| field(a, "gpu") == id);
            let label = if id.is_empty() {
                t("System default")
            } else {
                field(item, "name")
            };
            let sub = if gpu_page {
                id
            } else if gpu.is_empty() {
                t("System default")
            } else {
                m.list["gpus"]
                    .as_array()
                    .and_then(|v| v.iter().find(|g| field(g, "id") == gpu))
                    .map_or(gpu, |g| field(g, "name"))
            };
            let remove = active && !gpu_page;
            p.round(
                179,
                y,
                632,
                42,
                9,
                if active { c.selected } else { c.button },
            );
            if active {
                p.dot(196, y + 21, 4, c.accent);
            }
            let role = if !gpu_page || id.is_empty() {
                ""
            } else if id == m.integrated_card {
                t("Integrated")
            } else if id == m.card {
                t("Discrete")
            } else {
                ""
            };
            p.text_fit(
                211,
                y + 21,
                label,
                15,
                true,
                c.text,
                0,
                if gpu_page {
                    300
                } else if remove {
                    190
                } else {
                    280
                },
            );
            if !role.is_empty() {
                p.text_fit(616, y + 21, role, 13, true, c.text, 2, 100);
            }
            p.text_fit(
                if remove { 688 } else { 794 },
                y + 21,
                sub,
                14,
                false,
                if active { c.text } else { c.muted },
                2,
                if gpu_page {
                    165
                } else if remove {
                    275
                } else {
                    290
                },
            );
            hits.push(Hit(Choose(i), 179, y, if remove { 518 } else { 632 }, 42));
            if remove {
                p.round(699, y + 5, 105, 32, 7, c.panel);
                p.text_fit(752, y + 21, t("Remove"), 13, true, c.text, 1, 95);
                hits.push(Hit(Remove(i), 699, y + 5, 105, 32));
            }
        }
        if rows.is_empty() {
            p.text(
                495,
                320,
                t(if m.filter == 1 {
                    "No running applications with matching launchers"
                } else {
                    "No applications found"
                }),
                16,
                false,
                c.muted,
                1,
            );
        }
        if gpu_page && rows.len() == 1 {
            p.text(
                495,
                316,
                t("No compatible GPU detected"),
                16,
                false,
                c.muted,
                1,
            );
        }
        if pages > 1 {
            p.text(
                654,
                568,
                &format!("{} / {}", app.page + 1, pages),
                14,
                true,
                c.text,
                1,
            );
            if app.page > 0 {
                button(p, c, 488, 548, 107, t("Previous"), false);
                hits.push(Hit(Previous, 488, 548, 107, 40));
            }
            if app.page + 1 < pages {
                button(p, c, 704, 548, 107, t("Next"), false);
                hits.push(Hit(Next, 704, 548, 107, 40));
            }
        }
    }
    if !app.warning.is_empty() {
        p.text_fit(
            179,
            520,
            app.ui.tr(&app.warning),
            14,
            false,
            c.warning,
            0,
            632,
        );
    } else {
        p.text_fit(179, 520, app.ui.tr(&app.note), 14, false, c.muted, 0, 632);
    }
    button(
        p,
        c,
        179,
        548,
        135,
        if app.dialog == Dialog::Memory {
            t("Cancel")
        } else {
            t("Back")
        },
        false,
    );
    hits.push(Hit(Cancel, 179, 548, 135, 40));
    if busy || m.picker.is_some() {
        hits.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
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
            let m = Memory::from_state(
                json!({"integrated":integrated,"supported":supported,"shared":true,"mib":4096}),
            );
            assert_eq!(m.available, integrated && supported);
            assert_eq!(m.shared, m.available);
            assert_eq!(m.steps, 8);
        }
    }
}
