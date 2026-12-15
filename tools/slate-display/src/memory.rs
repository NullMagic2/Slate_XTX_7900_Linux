use crate::{Action, App, Canvas, Dialog, Failure, Hit, button, card, json::{self as serde_json, Value}};
use std::process::{Child, Command};

const CTL: &str = "/usr/bin/slate-xtx-ctl";
const PAGE: usize = 6;
const GPU_PAGE: usize = 4;
const DESCRIPTION: &str = "Keep the desktop responsive using shared graphics memory while maximizing external GPU memory available to applications.";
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
        10,
    ));
    if !text.is_empty() {
        hits.push(Hit(Action::ClearSearch, 769, 170, 42, 42, 10));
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
                    || self.filter == 2 && field(r, "gpu").is_empty() && field(r, "power").is_empty()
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
        Dialog::Apps => "Application GPU assignments",
        _ => "Choose GPU & Power",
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
            hits.push(Hit(Coordination, x, 83, 50, 26, 13));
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
            hits.push(Hit(Reserve, 177, 296, 635, 34, 8));
        }
        p.text(179, 348, &format(1), 13, false, c.muted, 0);
        p.text(811, 348, &format(16), 13, false, c.muted, 2);
        p.rect(179, 376, 632, 1, c.border);
        p.round(179, 403, 632, 80, 12, c.button);
        p.text_fit(
            197,
            428,
            t("Application GPU assignments"),
            16,
            true,
            c.text,
            0,
            560,
        );
        p.text_fit(
            197,
            456,
            t("Pin applications to the external or integrated GPU, or leave automatic."),
            14,
            false,
            c.muted,
            0,
            560,
        );
        p.line(781, 437, 787, 443, c.text);
        p.line(787, 443, 781, 449, c.text);
        hits.push(Hit(Apps, 179, 403, 632, 80, 12));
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
                m.changed(),
            );
            hits.push(Hit(Commit, 619, 548, 192, 40, 10));
            button(p, c, 381, 548, 218, t("Reset to defaults"), false);
            hits.push(Hit(Reset, 381, 548, 218, 40, 10));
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
                hits.push(Hit(Filter(i), x, 119, w, 40, 10));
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
            p.text_fit(179, 150, &info, 14, false, c.muted, 0, 630);
            p.text_fit(179, 174, t("Graphics processor"), 16, true, c.text, 0, 420);
        } else {
            draw_search(p, app, hits);
            button(p, c, 334, 548, 143, t("From file…"), m.file.is_some());
            hits.push(Hit(FromFile, 334, 548, 143, 40, 10));
        }
        let default_label = t("System default");
        let rows = m.rows(app.dialog);
        let per_page = if gpu_page { GPU_PAGE } else { PAGE };
        let pages = rows.len().div_ceil(per_page).max(1);
        for (i, item) in rows.iter().enumerate().skip(app.page * per_page).take(per_page) {
            let y = (if gpu_page { 188 } else { 222 }) + (if gpu_page { 36 } else { 47 }) * (i % per_page) as i32;
            let row_h = if gpu_page { 33 } else { 42 };
            let mid_y = y + row_h / 2;
            let id = field(item, "id");
            let gpu = field(item, "gpu");
            let power_id = field(item, "power");
            let active = selected.map_or(
                !gpu.is_empty() || !power_id.is_empty(),
                |a| field(a, "gpu") == id,
            );
            let label = if id.is_empty() {
                default_label
            } else if id == "auto" {
                t("Coordinated (Auto-offload)")
            } else {
                field(item, "name")
            };
            let gpu_name = if gpu.is_empty() {
                default_label
            } else if gpu == "auto" {
                t("Coordinated (Auto-offload)")
            } else {
                m.list["gpus"]
                    .as_array()
                    .and_then(|v| v.iter().find(|g| field(g, "id") == gpu))
                    .map_or(gpu, |g| field(g, "name"))
            };
            let power_label = APP_POWER_PLANS
                .iter()
                .find(|&&(pid, _)| !pid.is_empty() && pid == power_id)
                .map(|&(_, pname)| t(pname));
            let summary = if gpu_page {
                if id == "auto" {
                    t("iGPU when eGPU busy").to_owned()
                } else {
                    id.to_owned()
                }
            } else if let Some(pname) = power_label {
                format!("{} · {}", gpu_name, pname)
            } else {
                gpu_name.to_owned()
            };
            let remove = active && !gpu_page;
            p.round(
                179,
                y,
                632,
                row_h,
                9,
                if active { c.selected } else { c.button },
            );
            if active {
                p.dot(196, mid_y, 4, c.accent);
            }
            let role = if !gpu_page || id.is_empty() {
                ""
            } else if id == "auto" {
                t("Dynamic")
            } else if id == m.integrated_card {
                t("Integrated GPU (forced)")
            } else if id == m.card {
                t("External GPU (forced)")
            } else {
                t("Discrete")
            };
            p.text_fit(
                211,
                mid_y,
                label,
                15,
                true,
                c.text,
                0,
                if gpu_page {
                    250
                } else if remove {
                    185
                } else {
                    270
                },
            );
            if !role.is_empty() {
                p.text_fit(626, mid_y, role, 13, true, c.text, 2, 160);
            }
            p.text_fit(
                if remove { 688 } else { 794 },
                mid_y,
                &summary,
                14,
                false,
                if active { c.text } else { c.muted },
                2,
                if gpu_page {
                    155
                } else if remove {
                    285
                } else {
                    300
                },
            );
            hits.push(Hit(Choose(i), 179, y, if remove { 518 } else { 632 }, row_h, 9));
            if remove {
                p.round(699, y + 5, 105, 32, 7, c.panel);
                p.text_fit(752, mid_y, t("Remove"), 13, true, c.text, 1, 95);
                hits.push(Hit(Remove(i), 699, y + 5, 105, 32, 7));
            }
        }
        if let Some(item) = selected {
            let cur_power = field(item, "power");
            p.rect(179, 336, 632, 1, c.border);
            p.text_fit(179, 362, t("Power profile"), 16, true, c.text, 0, 380);
            p.text_fit(811, 362, t("Active while running"), 13, false, c.muted, 2, 230);
            let slots: [(i32, i32, i32); 5] = [
                (179, 382, 308),
                (503, 382, 308),
                (179, 430, 200),
                (395, 430, 200),
                (611, 430, 200),
            ];
            for (idx, (&(pid, pname), &(sx, sy, sw))) in
                APP_POWER_PLANS.iter().zip(slots.iter()).enumerate()
            {
                let active = cur_power == pid;
                p.round(sx, sy, sw, 40, 9, if active { c.selected } else { c.button });
                if active {
                    p.dot(sx + 16, sy + 20, 4, c.accent);
                }
                p.text_fit(
                    sx + if active { 28 } else { 16 },
                    sy + 20,
                    t(pname),
                    14,
                    true,
                    if active { c.accent } else { c.text },
                    0,
                    sw - if active { 38 } else { 28 },
                );
                hits.push(Hit(AppPower(idx), sx, sy, sw, 40, 9));
            }
            button(p, c, 676, 548, 135, t("Done"), true);
            hits.push(Hit(Commit, 676, 548, 135, 40, 10));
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
        if gpu_page && m.list["gpus"].as_array().is_none_or(|g| g.is_empty()) {
            p.text(
                495,
                262,
                t("No compatible GPU detected"),
                15,
                false,
                c.muted,
                1,
            );
        }
        if pages > 1 {
            let nav_x = if gpu_page { 485 } else { 654 };
            let prev_x = if gpu_page { 334 } else { 488 };
            let next_x = if gpu_page { 535 } else { 704 };
            p.text(
                nav_x,
                568,
                &format!("{} / {}", app.page + 1, pages),
                14,
                true,
                c.text,
                1,
            );
            if app.page > 0 {
                button(p, c, prev_x, 548, 107, t("Previous"), false);
                hits.push(Hit(Previous, prev_x, 548, 107, 40, 10));
            }
            if app.page + 1 < pages {
                button(p, c, next_x, 548, 107, t("Next"), false);
                hits.push(Hit(Next, next_x, 548, 107, 40, 10));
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
    hits.push(Hit(Cancel, 179, 548, 135, 40, 10));
    if busy || m.picker.is_some() {
        hits.clear();
    }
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
