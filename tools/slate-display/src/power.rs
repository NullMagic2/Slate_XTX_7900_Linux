use crate::{
    Failure,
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

    pub fn set_dynamic(&mut self, dynamic: bool) {
        self.dynamic = dynamic;
        self.reset_pending = false;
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
