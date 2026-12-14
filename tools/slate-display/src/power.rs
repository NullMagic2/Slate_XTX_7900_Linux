use crate::{
    Action, App, Canvas, Failure, Hit, button, card,
    json::{self as serde_json, Value},
};
use std::process::{Child, Command};

const CTL: &str = "/usr/bin/slate-xtx-ctl";
pub const PLANS: [(&str, &str, &str); 4] = [
    ("power-saver", "Power Saver", "Quietest fans, lower power cap"),
    ("balanced", "Balanced", "Quiet moderate gaming, full boost"),
    ("gaming", "Gaming", "Responsive 3D clock curve"),
    ("compute", "Compute", "Sustained ROCm & AI workloads"),
];

pub struct Power {
    pub card: String,
    pub supported: bool,
    pub dynamic: bool,
    pub plan: usize,
    pub power_w: i32,
    pub cap_w: i32,
    pub cap_min_w: i32,
    pub cap_max_w: i32,
    pub cap_default_w: i32,
    pub custom_cap: bool,
    pub reset_pending: bool,
    initial_dynamic: bool,
    initial_plan: usize,
    initial_cap_w: i32,
    initial_custom_cap: bool,
    pub temp_c: i32,
    pub fan_rpm: i32,
    pub pending: Option<Child>,
}

impl Default for Power {
    fn default() -> Self {
        Self {
            card: String::new(),
            supported: false,
            dynamic: true,
            plan: 1,
            power_w: 0,
            cap_w: 303,
            cap_min_w: 272,
            cap_max_w: 350,
            cap_default_w: 303,
            custom_cap: false,
            reset_pending: false,
            initial_dynamic: true,
            initial_plan: 1,
            initial_cap_w: 303,
            initial_custom_cap: false,
            temp_c: 0,
            fan_rpm: 0,
            pending: None,
        }
    }
}

impl Power {
    pub fn read() -> Self {
        let ctl = std::env::var("SLATE_XTX_CTL").unwrap_or_else(|_| CTL.into());
        let state = Command::new(ctl)
            .arg("power-status")
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| serde_json::from_slice(&o.stdout).ok());
        Self::from_state(state.unwrap_or_default())
    }

    pub fn refresh_telemetry(&mut self) -> bool {
        if !self.supported || self.pending.is_some() {
            return false;
        }
        let fresh = Self::read();
        if !fresh.supported {
            return false;
        }
        let changed = (self.power_w, self.temp_c, self.fan_rpm)
            != (fresh.power_w, fresh.temp_c, fresh.fan_rpm);
        self.power_w = fresh.power_w;
        self.temp_c = fresh.temp_c;
        self.fan_rpm = fresh.fan_rpm;
        changed
    }

    pub fn from_state(state: Value) -> Self {
        let supported = state["supported"] == true;
        let plan_id = state["plan"].as_str().unwrap_or("balanced");
        let plan = PLANS
            .iter()
            .position(|(id, _, _)| *id == plan_id)
            .unwrap_or(1);
        let cap_min_w = state["cap_min_w"].as_i64().unwrap_or(272).max(1) as i32;
        let cap_default_w = state["cap_default_w"]
            .as_i64()
            .unwrap_or(303)
            .max(cap_min_w as i64) as i32;
        let cap_max_w = state["cap_max_w"]
            .as_i64()
            .unwrap_or(cap_default_w as i64)
            .max(cap_default_w as i64) as i32;
        let raw_cap = state["cap_w"].as_i64().unwrap_or(cap_default_w as i64) as i32;
        let cap_w = raw_cap.clamp(cap_min_w, cap_max_w);
        let plan_default = if plan == 0 { cap_min_w } else { cap_default_w };
        let dynamic = state["dynamic"].as_bool().unwrap_or(true);
        let custom_cap = (cap_w - plan_default).abs() > 1;
        Self {
            card: state["card"].as_str().unwrap_or_default().into(),
            supported,
            dynamic,
            plan,
            power_w: state["power_w"].as_i64().unwrap_or(0).max(0) as i32,
            cap_w,
            cap_min_w,
            cap_max_w,
            cap_default_w,
            custom_cap,
            reset_pending: false,
            initial_dynamic: dynamic,
            initial_plan: plan,
            initial_cap_w: cap_w,
            initial_custom_cap: custom_cap,
            temp_c: state["temp_c"].as_i64().unwrap_or(0).max(0) as i32,
            fan_rpm: state["fan_rpm"].as_i64().unwrap_or(0).max(0) as i32,
            pending: None,
        }
    }

    pub fn toggle_dynamic(&mut self) {
        self.dynamic = !self.dynamic;
        self.reset_pending = false;
    }

    pub fn select_plan(&mut self, index: usize) {
        if index < PLANS.len() {
            self.plan = index;
            self.cap_w = if index == 0 {
                self.cap_min_w
            } else {
                self.cap_default_w
            };
            self.custom_cap = false;
            self.reset_pending = false;
        }
    }

    pub fn set_cap(&mut self, watts: i32) {
        self.cap_w = watts.clamp(self.cap_min_w, self.cap_max_w);
        let plan_default = if self.plan == 0 {
            self.cap_min_w
        } else {
            self.cap_default_w
        };
        self.custom_cap = self.cap_w != plan_default;
        self.reset_pending = false;
    }

    pub fn reset_defaults(&mut self) {
        self.dynamic = true;
        self.select_plan(1);
        self.reset_pending = true;
    }

    pub fn changed(&self) -> bool {
        self.reset_pending
            || self.dynamic != self.initial_dynamic
            || self.plan != self.initial_plan
            || self.custom_cap != self.initial_custom_cap
            || (self.custom_cap && self.cap_w != self.initial_cap_w)
    }

    pub fn apply(&mut self) -> Result<bool, Failure> {
        if self.card.is_empty() || !self.supported {
            return Err("Power controls unavailable".into());
        }
        if !self.changed() {
            return Ok(false);
        }
        let child = if self.reset_pending {
            Command::new("/usr/bin/pkexec")
                .args([CTL, "--card", &self.card, "set-power", "reset"])
                .spawn()?
        } else {
            let cap_arg = if self.custom_cap {
                self.cap_w.to_string()
            } else {
                "default".into()
            };
            Command::new("/usr/bin/pkexec")
                .args([
                    CTL,
                    "--card",
                    &self.card,
                    "set-power",
                    if self.dynamic { "on" } else { "off" },
                    PLANS[self.plan].0,
                    &cap_arg,
                ])
                .spawn()?
        };
        self.pending = Some(child);
        Ok(true)
    }
}

pub fn render(p: &mut Canvas, app: &App, hits: &mut Vec<Hit>) {
    use Action::*;
    let c = app.ui.colors();
    let t = |s: &'static str| app.ui.tr(s);
    let pw = &app.power;
    let busy = pw.pending.is_some();

    card(p, c, 145, 50, 700, 566);
    p.text_fit(179, 94, t("Power & Cooling"), 23, true, c.text, 0, 340);

    if pw.supported && !pw.card.is_empty() {
        let fan_text = if pw.fan_rpm == 0 {
            t("Zero RPM").to_owned()
        } else {
            format!("{} RPM", pw.fan_rpm)
        };
        let status = format!(
            "{} W / {} W  ·  {} °C  ·  {}",
            pw.power_w, pw.cap_w, pw.temp_c, fan_text
        );
        p.text_fit(811, 95, &status, 14, true, c.muted, 2, 300);
    }
    p.rect(179, 128, 632, 1, c.border);

    p.text_fit(179, 158, t("Dynamic power save"), 17, true, c.text, 0, 540);
    p.text_fit(
        179,
        184,
        t("Scale clocks, voltage and Zero-RPM fans automatically to reduce fan noise."),
        14,
        false,
        c.muted,
        0,
        555,
    );
    let tx = 761;
    p.round(
        tx,
        155,
        50,
        26,
        13,
        if pw.dynamic && pw.supported {
            c.accent
        } else if pw.supported {
            c.track
        } else {
            c.button
        },
    );
    p.dot(
        tx + if pw.dynamic { 37 } else { 13 },
        168,
        10,
        if !pw.supported {
            c.muted
        } else if pw.dynamic {
            c.on_accent
        } else {
            c.text
        },
    );
    if pw.supported {
        hits.push(Hit(DynamicPower, tx, 155, 50, 26, 13));
    }

    p.rect(179, 214, 632, 1, c.border);
    p.text_fit(179, 244, t("Power plan"), 17, true, c.text, 0, 470);

    for (i, (_, name, subtitle)) in PLANS.iter().enumerate() {
        let col = (i % 2) as i32;
        let row = (i / 2) as i32;
        let x = 179 + col * 324;
        let y = 266 + row * 68;
        let active = pw.plan == i;
        p.round(
            x,
            y,
            308,
            58,
            10,
            if active { c.selected } else { c.button },
        );
        if active {
            p.dot(x + 18, y + 21, 4, c.accent);
        }
        p.text_fit(
            x + if active { 31 } else { 18 },
            y + 21,
            t(name),
            15,
            true,
            if active { c.accent } else { c.text },
            0,
            265,
        );
        p.text_fit(x + 18, y + 42, t(subtitle), 13, false, c.muted, 0, 272);
        if pw.supported {
            hits.push(Hit(Choose(i), x, y, 308, 58, 10));
        }
    }

    p.rect(179, 414, 632, 1, c.border);
    p.text_fit(179, 443, t("Power limit"), 17, true, c.text, 0, 400);
    let color = if pw.supported { c.accent } else { c.muted };
    p.text(
        811,
        443,
        &if pw.supported {
            format!("{} W", pw.cap_w)
        } else {
            "—".into()
        },
        18,
        true,
        color,
        2,
    );
    p.round(187, 473, 615, 6, 3, c.track);
    if pw.supported {
        let span = (pw.cap_max_w - pw.cap_min_w).max(1);
        let w = ((pw.cap_w - pw.cap_min_w) * 615 / span).clamp(0, 615);
        if w > 0 {
            p.round(187, 473, w, 6, 3, color);
        }
        p.dot(187 + w, 476, 9, c.text);
        p.dot(187 + w, 476, 5, color);
        if pw.cap_max_w > pw.cap_min_w {
            hits.push(Hit(PowerCap, 177, 459, 635, 34, 8));
        }
    }
    p.text(179, 504, &format!("{} W", pw.cap_min_w), 13, false, c.muted, 0);
    p.text(811, 504, &format!("{} W", pw.cap_max_w), 13, false, c.muted, 2);

    if !app.warning.is_empty() {
        p.text_fit(179, 526, app.ui.tr(&app.warning), 14, false, c.warning, 0, 632);
    } else if !pw.supported {
        p.text_fit(
            179,
            526,
            t("Power controls unavailable"),
            14,
            false,
            c.muted,
            0,
            632,
        );
    } else if !app.note.is_empty() {
        p.text_fit(179, 526, app.ui.tr(&app.note), 14, false, c.muted, 0, 632);
    }

    if pw.supported {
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
            pw.changed(),
        );
        hits.push(Hit(Commit, 619, 548, 192, 40, 10));
        button(p, c, 381, 548, 218, t("Reset to defaults"), false);
        hits.push(Hit(Reset, 381, 548, 218, 40, 10));
    }
    button(p, c, 179, 548, 135, t("Cancel"), false);
    hits.push(Hit(Cancel, 179, 548, 135, 40, 10));
    if busy {
        hits.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn power_plans_parse_and_track_default_vs_custom_caps() {
        let mut pw = Power::from_state(json!({
            "card": "0000:03:00.0",
            "supported": true,
            "dynamic": true,
            "plan": "balanced",
            "power_w": 38,
            "cap_w": 303,
            "cap_min_w": 272,
            "cap_max_w": 350,
            "cap_default_w": 303,
            "temp_c": 52,
            "hotspot_c": 60,
            "fan_rpm": 0
        }));
        assert!(pw.supported && pw.dynamic);
        assert_eq!(pw.plan, 1);
        assert!(!pw.custom_cap);
        assert!(!pw.changed());
        assert_eq!(pw.apply().unwrap(), false);
        assert!(pw.pending.is_none());

        pw.select_plan(0);
        assert!(pw.changed());
        assert_eq!(pw.cap_w, 272);
        assert!(!pw.custom_cap);

        pw.set_cap(285);
        assert_eq!(pw.cap_w, 285);
        assert!(pw.custom_cap);

        pw.reset_defaults();
        assert!(pw.dynamic);
        assert_eq!(pw.plan, 1);
        assert_eq!(pw.cap_w, 303);
        assert!(!pw.custom_cap);
        assert!(pw.reset_pending);

        pw.toggle_dynamic();
        assert!(!pw.dynamic);
        assert!(!pw.reset_pending);
    }
}
