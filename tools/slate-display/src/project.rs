// Projection choices use compositor output IDs. Display numbers are for labels only.
use crate::json::Value;
use crate::{App, Failure};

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
    pub fn title(&self, app: &App) -> String {
        match self {
            Mode::Single { number, .. } => app
                .ui
                .tr("Show only on display {}")
                .replace("{}", &number.to_string()),
            Mode::Mirror => app.ui.tr("Duplicate").into(),
            Mode::Extend => app.ui.tr("Extend").into(),
        }
    }
    pub fn description<'a>(&'a self, app: &'a App) -> &'a str {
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
