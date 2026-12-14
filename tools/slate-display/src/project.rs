// Projection choices use compositor output IDs. Display numbers are for labels only.
use crate::{Action, App, Canvas, Failure, HEIGHT, Hit, WIDTH, button, card};
use crate::json::Value;

pub const SIZE: [i32; 2] = [552, 530];
pub const CONFIRM_SECONDS: u64 = 30;
pub const PER_PAGE: usize = 4;

#[derive(Debug, PartialEq)]
pub enum Mode {
    Single {
        id: String,
        number: u64,
        details: String,
    },
    Mirror,
    Extend,
}
impl Mode {
    fn title(&self, app: &App) -> String {
        match self {
            Mode::Single { number, .. } => app
                .ui
                .tr("Show only on display {}")
                .replace("{}", &number.to_string()),
            Mode::Mirror => app.ui.tr("Duplicate").into(),
            Mode::Extend => app.ui.tr("Extend").into(),
        }
    }
    fn description<'a>(&'a self, app: &'a App) -> &'a str {
        match self {
            Mode::Single { details, .. } => details,
            Mode::Mirror => app.ui.tr("Show the same content on all displays."),
            Mode::Extend => app.ui.tr("Use the displays as one larger desktop."),
        }
    }
    pub fn request(&self) -> Value {
        match self {
            Mode::Single { id, .. } => json!({"op":"project","mode":"single","id":id}),
            Mode::Mirror => json!({"op":"project","mode":"mirror"}),
            Mode::Extend => json!({"op":"project","mode":"extend"}),
        }
    }
}

#[derive(Default)]
pub struct Layout {
    pub choices: Vec<Mode>,
    pub current: Option<usize>,
    mirror: bool,
    extend: bool,
}
impl Layout {
    pub fn parse(value: Value) -> Result<Self, Failure> {
        let displays = value["displays"].as_array().ok_or("No display detected")?;
        let multiple = displays.len() >= 2;
        let mut choices = Vec::new();
        for (i, d) in displays.iter().enumerate() {
            let id = d["id"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or("Invalid display response")?
                .to_owned();
            let number = d["number"].as_u64().unwrap_or(i as u64 + 1);
            let details = ["name", "connector"]
                .iter()
                .filter_map(|&k| d[k].as_str())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join("   ·   ");
            choices.push(Mode::Single {
                id,
                number,
                details,
            });
            if i == 0 {
                choices.extend([Mode::Mirror, Mode::Extend])
            }
        }
        let current = choices.iter().position(|m| match m {
            Mode::Single { id, .. } => value["mode"] == "single" && value["selected"] == *id,
            Mode::Mirror => multiple && value["mode"] == "mirror",
            Mode::Extend => multiple && value["mode"] == "extend",
        });
        Ok(Self {
            choices,
            current,
            mirror: multiple && value["mirror"] == true,
            extend: multiple && value["extend"] == true,
        })
    }
    pub fn available(&self, i: usize) -> bool {
        match self.choices.get(i) {
            Some(Mode::Single { .. }) => true,
            Some(Mode::Mirror) => self.mirror,
            Some(Mode::Extend) => self.extend,
            None => false,
        }
    }
    pub fn step(&self, from: Option<usize>, back: bool) -> Option<usize> {
        let n = self.choices.len();
        let current = from.unwrap_or(if back { 0 } else { n.saturating_sub(1) });
        (1..=n)
            .map(|d| (current + if back { n - d } else { d }) % n)
            .find(|&i| self.available(i))
    }
}

fn screens(p: &mut Canvas, x: i32, y: i32, mode: &Mode, ink: u32, bg: u32) {
    let mut monitor = |x, y, w, h, number: Option<u64>| {
        p.round(x, y, w, h, 4, ink);
        p.round(x + 2, y + 2, w - 4, h - 4, 2, bg);
        p.rect(x + w / 2 - 1, y + h, 2, 4, ink);
        p.rect(x + w / 2 - 6, y + h + 4, 12, 2, ink);
        if let Some(n) = number {
            p.text(x + w / 2, y + h / 2, &n.to_string(), 12, true, ink, 1)
        }
    };
    match mode {
        Mode::Single { number, .. } => monitor(x + 7, y + 2, 38, 25, Some(*number)),
        Mode::Mirror => {
            monitor(x + 4, y, 33, 21, None);
            monitor(x + 15, y + 9, 33, 21, None)
        }
        Mode::Extend => {
            monitor(x, y + 5, 25, 19, None);
            monitor(x + 28, y + 5, 25, 19, None)
        }
    }
}

pub fn render(p: &mut Canvas, app: &App, hits: &mut Vec<Hit>) {
    let c = app.ui.colors();
    let t = |key: &'static str| app.ui.tr(key);
    let [w, h] = SIZE;
    let (x, y) = if app.standalone {
        (0, 0)
    } else {
        ((WIDTH - w) / 2, (HEIGHT - h) / 2)
    };
    if app.standalone {
        p.rect(0, 0, w, h, c.panel)
    } else {
        card(p, c, x, y, w, h)
    }
    let left = x + 24;
    let right = x + w - 24;
    if let Some(sec) = app.remaining() {
        let target;
        let (mode, title, question) = match app.dialog {
            crate::Dialog::ProjectConfirm(_, i) => {
                let mode = &app.layout.choices[i];
                (mode, mode.title(app), "Are these display settings correct?")
            }
            crate::Dialog::MonitorConfirm(..) => {
                let device = &app.displays[app.selected];
                target = Mode::Single {
                    id: device.id.clone(),
                    number: app.selected as u64 + 1,
                    details: device.details.clone(),
                };
                (&target, device.name.clone(), "Is this the correct monitor?")
            }
            _ => unreachable!(),
        };
        p.text_fit(x + w / 2, y + 50, t(question), 22, true, c.text, 1, w - 48);
        screens(p, x + w / 2 - 26, y + 107, mode, c.accent, c.panel);
        p.text_fit(
            x + w / 2,
            y + 180,
            &title,
            19,
            true,
            c.accent,
            1,
            w - 60,
        );
        p.text_fit(
            x + w / 2,
            y + 221,
            mode.description(app),
            15,
            false,
            c.muted,
            1,
            w - 60,
        );
        p.text_fit(
            x + w / 2,
            y + 298,
            t("Keep changes to confirm. Otherwise the previous settings will return."),
            15,
            true,
            c.text,
            1,
            w - 60,
        );
        p.text_fit(
            x + w / 2,
            y + 345,
            &t("Reverting in {} s").replace("{}", &sec.to_string()),
            20,
            true,
            c.text,
            1,
            w - 60,
        );
        p.round(left, y + 382, w - 48, 6, 3, c.button);
        p.round(
            left,
            y + 382,
            ((w - 48) as u64 * sec / CONFIRM_SECONDS) as i32,
            6,
            3,
            c.accent,
        );
        for (a, label, xx, primary) in [
            (Action::Cancel, "Revert", left, false),
            (Action::Commit, "Keep changes", right - 206, true),
        ] {
            button(p, c, xx, y + 462, 206, t(label), primary);
            hits.push(Hit(a, xx, y + 462, 206, 40, 10));
        }
        return;
    }
    p.text_fit(left, y + 38, t("Project"), 23, true, c.text, 0, w - 80);
    let n = app.layout.choices.len();
    let subtitle = if n == 0 {
        "No display detected"
    } else if n < 4 {
        "Connect another display to duplicate or extend."
    } else if app.layout.current.is_none() {
        "Current layout is custom."
    } else {
        "Choose how to use your displays."
    };
    p.text_fit(left, y + 72, t(subtitle), 14, false, c.muted, 0, w - 48);
    let start = app.page * PER_PAGE;
    for i in start..(start + PER_PAGE).min(n) {
        let mode = &app.layout.choices[i];
        let top = y + 100 + (i - start) as i32 * 77;
        let selected = app.layout.current == Some(i);
        let enabled = app.layout.available(i);
        let focused = app.focus == Some(Action::Choose(i));
        let bg = if selected {
            c.selected
        } else if enabled {
            c.button
        } else {
            c.bg
        };
        let ink = if selected || focused {
            c.accent
        } else {
            c.muted
        };
        p.round(left, top, w - 48, 68, 12, bg);
        screens(p, left + 13, top + 17, mode, ink, bg);
        p.text_fit(
            left + 81,
            top + 23,
            &mode.title(app),
            16,
            true,
            if enabled { c.text } else { c.muted },
            0,
            w - 236,
        );
        let details = if enabled || n < 4 {
            mode.description(app)
        } else {
            t("Unavailable for these displays.")
        };
        p.text_fit(left + 81, top + 46, details, 14, false, c.muted, 0, w - 148);
        if selected {
            p.text_fit(
                right - 37,
                top + 22,
                t("Current"),
                13,
                true,
                c.accent,
                2,
                85,
            );
            p.line(right - 28, top + 22, right - 24, top + 26, c.accent);
            p.line(right - 24, top + 26, right - 16, top + 17, c.accent);
        }
        if enabled {
            hits.push(Hit(Action::Choose(i), left, top, w - 48, 68, 12))
        }
    }
    if app.warning.is_empty() {
        // HexTk's default Sans face lacks the arrow symbols on some desktops.
        for (cx, sign) in [(left + 6, -1), (left + 19, 1)] {
            let tip = y + 427 + sign * 5;
            p.line(cx, tip, cx, y + 427 - sign * 5, c.muted);
            p.line(cx - 4, y + 427 + sign, cx, tip, c.muted);
            p.line(cx + 4, y + 427 + sign, cx, tip, c.muted);
        }
        p.text_fit(
            left + 32,
            y + 427,
            t("Choose     Enter   Select     Esc   Cancel"),
            13,
            false,
            c.muted,
            0,
            w - 80,
        );
    } else {
        p.text_fit(
            left,
            y + 427,
            app.ui.tr(&app.warning),
            14,
            false,
            c.warning,
            0,
            w - 48,
        )
    }
    for (a, label, xx, width, show) in [
        (Action::Previous, "Back", left, 90, app.page > 0),
        (Action::Next, "Next", left + 98, 90, start + PER_PAGE < n),
        (Action::Detect, "Detect", right - 260, 126, true),
        (Action::Cancel, "Cancel", right - 126, 126, true),
    ] {
        if show {
            button(p, c, xx, y + 462, width, t(label), false);
            hits.push(Hit(a, xx, y + 462, width, 40, 10))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn projection_targets_safe_ids_and_skips_unavailable_modes() {
        let list=Layout::parse(json!({"displays":[{"number":1,"id":"internal"},{"number":3,"id":"external"}],"mode":"single","selected":"external","mirror":false,"extend":true})).unwrap();
        assert_eq!(list.current, Some(3));
        assert_eq!(list.step(Some(0), false), Some(2));
        assert_eq!(list.step(Some(0), true), Some(3));
        assert_eq!(
            list.choices[3].request(),
            json!({"op":"project","mode":"single","id":"external"})
        );
        assert_eq!(
            list.choices[2].request(),
            json!({"op":"project","mode":"extend"})
        );
    }
    #[test]
    fn projection_with_one_display_never_enables_multi_output_modes() {
        let list=Layout::parse(json!({"displays":[{"id":"only"}],"mode":"single","selected":"only","mirror":true,"extend":true})).unwrap();
        assert_eq!(list.step(list.current, false), Some(0));
        assert!(!list.available(1) && !list.available(2));
    }
}
