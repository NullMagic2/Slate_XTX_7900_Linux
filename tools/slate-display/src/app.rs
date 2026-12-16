use crate::{DEFAULTS, Failure, LIMITS, Settings, model::*};
use std::time::{Duration, Instant};

#[allow(dead_code)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Action {
    Memory,
    Power,
    DynamicPower,
    PowerCap,
    AppPower(usize),
    AppCore(usize),
    ClearCores,
    Apps,
    Filter(usize),
    Search,
    ClearSearch,
    FromFile,
    Coordination,
    Reserve,
    Project,
    Theme,
    Language,
    Detect,
    Display,
    Compare,
    Split,
    Profiles,
    Icc,
    Save,
    Slider(usize),
    Reset,
    Apply,
    Cancel,
    Choose(usize),
    Remove(usize),
    Commit,
    Previous,
    Next,
}
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Dialog {
    Memory,
    Power,
    Apps,
    Gpus(usize),
    Project,
    ProjectConfirm(Instant, usize),
    MonitorConfirm(Instant, usize),
    Languages,
    Main,
    Displays,
    Profiles,
    Icc,
    Save,
    Delete(usize),
}
pub struct App {
    pub standalone: bool,
    pub layout: crate::project::Layout,
    pub ui: crate::ui::Preferences,
    pub memory: crate::memory::Memory,
    pub power: crate::power::Power,
    bridge: Bridge,
    pub displays: Vec<Device>,
    pub selected: usize,
    pub values: Settings,
    pub current: Settings,
    pub icc: Vec<(String, String)>,
    pub icc_index: usize,
    original_icc: usize,
    live: Option<(Settings, usize)>,
    pub compare: bool,
    pub split: i32,
    pub profiles: Profiles,
    pub name: String,
    pub active_profile: Option<usize>,
    pub dialog: Dialog,
    pub page: usize,
    pub note: String,
    pub warning: String,
    pub focus: Option<Action>,
    pub hover: Option<Action>,
    pub drag: Option<Action>,
    profile_issue: bool,
}
impl App {
    pub fn new(standalone: bool) -> Result<Self, Failure> {
        let profiles = load_profiles();
        let mut app = Self {
            standalone,
            layout: Default::default(),
            ui: crate::ui::Preferences::load(),
            memory: Default::default(),
            power: Default::default(),
            bridge: Bridge::open()?,
            displays: vec![],
            selected: 0,
            values: DEFAULTS,
            current: DEFAULTS,
            icc: vec![],
            icc_index: 0,
            original_icc: 0,
            live: None,
            compare: false,
            split: 227,
            profile_issue: profiles.is_err(),
            profiles: profiles
                .unwrap_or_else(|_| PRESETS.iter().map(|(n, v)| (n.to_string(), *v)).collect()),
            active_profile: None,
            name: String::new(),
            dialog: Dialog::Main,
            page: 0,
            note: String::new(),
            warning: String::new(),
            focus: None,
            hover: None,
            drag: None,
        };
        if standalone {
            app.activate(Action::Project)
        } else if let Err(e) = app.refresh() {
            app.warning = e.to_string()
        }
        Ok(app)
    }
    pub fn desktop_icon_theme(&mut self) -> Option<String> {
        let name = self.bridge.request(json!({"op":"icon-theme"})).ok()?;
        name.as_str().filter(|name| !name.is_empty()).map(str::to_owned)
    }

    pub fn display(&self) -> Option<&Device> {
        self.displays.get(self.selected)
    }
    fn refresh(&mut self) -> Result<(), Failure> {
        let devices = self.bridge.devices()?;
        let index = devices
            .iter()
            .position(|d| self.display().is_some_and(|s| s.id == d.id))
            .or_else(|| devices.iter().position(|d| d.reason.is_empty()))
            .unwrap_or(0);
        self.displays = devices;
        self.select(index)
    }
    fn project_menu(&mut self) -> Result<(), Failure> {
        self.rollback()?;
        self.show(Dialog::Project);
        self.layout = Default::default();
        self.layout = crate::project::Layout::parse(self.bridge.request(json!({"op":"layout"}))?)?;
        self.focus = self
            .layout
            .current
            .filter(|&i| self.layout.available(i))
            .or_else(|| self.layout.step(None, false))
            .map(Action::Choose)
            .or(Some(Action::Detect));
        if let Some(Action::Choose(i)) = self.focus {
            self.page = i / crate::project::PER_PAGE;
        }
        Ok(())
    }

    fn rollback(&mut self) -> Result<(), Failure> {
        self.drag = None;
        self.values = self.current;
        self.icc_index = self.original_icc;
        if self.live.take().is_some() {
            self.bridge.request(json!({"op":"revert"}))?;
        }
        Ok(())
    }

    fn update_colors(&mut self) -> Result<(), Failure> {
        let draft = (self.values, self.icc_index);
        if self.live.unwrap_or((self.current, self.original_icc)) == draft {
            return Ok(());
        }
        if draft == (self.current, self.original_icc) {
            let drag = self.drag;
            self.rollback()?;
            self.drag = drag;
            return Ok(());
        }
        let device = self.display().ok_or("No display selected")?;
        if !device.reason.is_empty() {
            return Err(device.reason.clone().into());
        }
        self.bridge
            .request(json!({"op":"apply","settings":settings_json(self.values),
            "profile":self.icc.get(self.icc_index).map(|entry| &entry.0),"id":device.id}))?;
        self.live = Some(draft);
        Ok(())
    }

    pub fn flush_colors(&mut self) {
        if let Err(e) = self.update_colors() {
            let _ = self.rollback();
            let _ = self.refresh();
            self.warning = e.to_string();
        }
    }

    pub fn refresh_monitors(&mut self) -> bool {
        if self.remaining().is_some() {
            return false;
        }
        if self.bridge.request(json!({"op":"changed"})).ok() != Some(json!(true)) {
            return false;
        }
        if self.dialog == Dialog::Project {
            self.activate(Action::Detect);
            return true;
        }
        let _ = self.rollback();
        if self.dialog == Dialog::Icc {
            self.show(Dialog::Main);
        }
        if let Err(e) = self.refresh() {
            self.warning = e.to_string();
        } else {
            self.warning.clear();
        }
        if self.dialog == Dialog::Displays {
            self.page = 0;
            self.focus = None;
            self.hover = None;
        }
        true
    }
    fn select(&mut self, index: usize) -> Result<(), Failure> {
        self.rollback()?;
        self.icc.clear();
        self.icc_index = 0;
        self.original_icc = 0;
        self.selected = index;
        self.current = DEFAULTS;
        self.values = DEFAULTS;
        self.active_profile = None;
        let device = self
            .displays
            .get_mut(index)
            .ok_or("No display found. Click the display selector to retry.")?;
        if device.reason.is_empty() {
            match self.bridge.current(&device.id) {
                Ok(s) => {
                    if let Ok(data) = self.bridge.request(json!({"op":"icc","id":device.id})) {
                        self.icc = data["items"]
                            .as_array()
                            .map(|items| {
                                items
                                    .iter()
                                    .filter_map(|it| {
                                        let pair = it.as_array()?;
                                        Some((
                                            pair.first()?.as_str()?.to_owned(),
                                            pair.get(1)?.as_str()?.to_owned(),
                                        ))
                                    })
                                    .collect()
                            })
                            .unwrap_or_default();
                        self.icc_index = self
                            .icc
                            .iter()
                            .position(|entry| data["active"] == entry.0)
                            .unwrap_or(0);
                        self.original_icc = self.icc_index;
                    }
                    self.current = s;
                    self.values = s;
                }
                Err(e) => {
                    device.reason = e.to_string();
                    return Err(e);
                }
            }
        }
        Ok(())
    }
    pub fn profile_name(&self) -> &str {
        self.active_profile
            .and_then(|i| self.profiles.get(i))
            .filter(|(_, v)| *v == self.values)
            .or_else(|| self.profiles.iter().find(|(_, v)| *v == self.values))
            .map_or("Custom", |(s, _)| s)
    }
    pub fn profile_label(&self) -> &str {
        let name = self.profile_name();
        if self
            .profiles
            .iter()
            .skip(PRESETS.len())
            .any(|(s, _)| s == name)
        {
            name
        } else {
            self.ui.tr(name)
        }
    }
    fn show(&mut self, d: Dialog) {
        self.dialog = d;
        self.page = 0;
        self.drag = None;
        self.hover = None;
        self.focus = None;
        self.warning.clear();
        self.note.clear();
    }
    pub fn remaining(&self) -> Option<u64> {
        if let Dialog::ProjectConfirm(deadline, _) | Dialog::MonitorConfirm(deadline, _) = self.dialog {
            Some(
                deadline
                    .saturating_duration_since(Instant::now())
                    .as_secs_f64()
                    .ceil() as u64,
            )
        } else {
            None
        }
    }
    fn route(&mut self, id: String, gpu: String, power: String, cores: Vec<usize>) -> Result<(), Failure> {
        let cores_json = crate::json::Value::Array(
            cores.iter().map(|&c| crate::json::Value::Int(c as i64)).collect(),
        );
        self.memory.list = self.bridge.request(json!({
            "op":"route", "app":id, "gpu":gpu, "power":power, "cores":cores_json,
            "running": self.memory.filter == 1, "file": self.memory.file,
        }))?;
        let cleared = gpu.is_empty() && power.is_empty() && cores.is_empty();
        self.show(Dialog::Apps);
        if !cleared {
            self.note = "Takes effect on next launch".into();
        }
        Ok(())
    }
    pub fn poll_memory(&mut self) -> bool {
        if let Some(child) = self.memory.picker.as_mut() {
            if matches!(child.try_wait(), Ok(None)) { return false; }
            let child = self.memory.picker.take().unwrap();
            let Ok(output) = child.wait_with_output() else {return true};
            if !output.status.success() {return true;}
            let path = String::from_utf8_lossy(&output.stdout).trim_end_matches('\n').to_owned();
            match self.bridge.request(json!({"op":"apps","file":path})) {
                Ok(list) => {
                    self.memory.file = Some(path);
                    self.memory.list = list;
                    self.memory.filter = 3;
                    self.memory.search = Default::default();
                    self.show(Dialog::Apps);
                    self.focus = Some(Action::Search);
                    self.note = "Choose an application to assign a GPU".into();
                }
                Err(error) => self.warning = error.to_string(),
            }
            return true;
        }
        // Coordination can add a GPU choice while the picker is visible.
        let mut changed = self.memory.poll_status()
            && matches!(self.dialog, Dialog::Memory | Dialog::Gpus(_));
        if let Some(child) = self.power.pending.as_mut() {
            match child.try_wait() {
                Ok(None) => {}
                Ok(Some(status)) if status.success() => {
                    self.power = crate::power::Power::read();
                    self.show(Dialog::Main);
                    self.note = "Power settings saved".into();
                    changed = true;
                }
                _ => {
                    self.power.pending = None;
                    self.warning = "Could not apply power settings".into();
                    changed = true;
                }
            }
        }
        let Some(child) = self.memory.pending.as_mut() else { return changed };
        match child.try_wait() {
            Ok(None) => return changed,
            Ok(Some(status)) if status.success() => {
                self.memory.pending = None;
                self.show(Dialog::Main);
                self.note = "Memory settings saved".into();
            }
            _ => {
                self.memory.pending = None;
                self.warning = "Could not apply memory settings".into();
            }
        }
        true
    }
    pub fn activate(&mut self, a: Action) {
        if self.memory.pending.is_some() || self.memory.picker.is_some() || self.power.pending.is_some() { return; }
        self.warning.clear();
        self.note.clear();
        if let Err(e) = self.handle(a) {
            self.warning = e.to_string()
        }
    }
    fn handle(&mut self, a: Action) -> Result<(), Failure> {
        use Action::*;
        match (self.dialog, a) {
            (Dialog::Main, Memory) => {
                if !self.memory.loading() {
                    self.memory = crate::memory::Memory::begin_read();
                }
                self.show(Dialog::Memory);
            }
            (Dialog::Main, Power) => {
                self.power = crate::power::Power::read();
                self.show(Dialog::Power);
            }
            (Dialog::Power, DynamicPower) if self.power.supported => {
                self.power.toggle_dynamic();
            }
            (Dialog::Power, Choose(i)) if self.power.supported => {
                self.power.select_plan(i);
            }
            (Dialog::Power, Reset) if self.power.supported => {
                self.power.reset_defaults();
            }
            (Dialog::Power, Commit) => {
                if !self.power.apply()? {
                    self.show(Dialog::Main);
                    self.note = "These settings are already active".into();
                }
            }
            (Dialog::Memory, Coordination) if self.memory.available => {
                self.memory.shared = !self.memory.shared;
                self.memory.steps = if self.memory.shared {8} else {4};
            }
            (Dialog::Memory, Reset) => {
                self.memory.shared = self.memory.available;
                self.memory.steps = if self.memory.shared {8} else {4};
            }
            (Dialog::Memory, Commit) => {
                if !self.memory.apply()? {
                    self.show(Dialog::Main);
                    self.note = "These settings are already active".into();
                }
            }
            (Dialog::Memory, Apps) | (Dialog::Apps, Filter(_)) => {
                let filter = if let Filter(i) = a { i } else { 0 };
                self.memory.list = self.bridge.request(json!({"op":"apps","running":filter == 1}))?;
                self.memory.filter = filter;
                self.memory.file = None;
                self.memory.search = Default::default();
                self.show(Dialog::Apps);
                self.focus = Some(Search);
            }
            (Dialog::Apps, Search | ClearSearch) => {
                if a == ClearSearch {
                    self.memory.search = Default::default();
                    self.page = 0;
                }
                self.focus = Some(Search);
            }
            (Dialog::Apps, FromFile) => {
                self.memory.picker = Some(std::process::Command::new("/usr/bin/zenity")
                    .args(["--file-selection", "--title", self.ui.tr("Choose an application or list")])
                    .stdout(std::process::Stdio::piped()).spawn()?);
            }
            (Dialog::Apps, Remove(i)) => {
                let rows = self.memory.rows(self.dialog);
                let id = &rows.get(i).ok_or("Application unavailable")?["id"];
                self.route(
                    id.as_str().ok_or("Application unavailable")?.to_owned(),
                    String::new(),
                    String::new(),
                    Vec::new(),
                )?;
            }
            (Dialog::Apps, Choose(i)) => {
                let rows = self.memory.rows(self.dialog);
                let id = &rows.get(i).ok_or("Application unavailable")?["id"];
                let index = self.memory.list["apps"].as_array().unwrap().iter()
                    .position(|v| &v["id"] == id).ok_or("Application unavailable")?;
                let item = &self.memory.list["apps"][index];
                let gpu = item["gpu"].as_str().unwrap_or_default();
                self.memory.draft_gpu = if gpu == "?" { String::new() } else { gpu.to_owned() };
                self.memory.draft_power = item["power"].as_str().unwrap_or_default().to_owned();
                self.memory.draft_cores = crate::memory::cores_of(item);
                self.show(Dialog::Gpus(index));
            }
            (Dialog::Gpus(_), Choose(i)) => {
                let rows = self.memory.rows(self.dialog);
                self.memory.draft_gpu = rows.get(i).ok_or("GPU unavailable")?["id"]
                    .as_str().unwrap_or_default().to_owned();
            }
            (Dialog::Gpus(_), AppPower(i)) => {
                self.memory.draft_power = crate::memory::APP_POWER_PLANS
                    .get(i).ok_or("Power profile unavailable")?.0.to_owned();
            }
            (Dialog::Gpus(_), AppCore(core)) => {
                self.memory.toggle_core(core)?;
            }
            (Dialog::Gpus(_), ClearCores) => {
                self.memory.clear_cores();
            }
            (Dialog::Gpus(_), Reset) => {
                self.memory.draft_gpu.clear();
                self.memory.draft_power.clear();
                self.memory.clear_cores();
            }
            (Dialog::Gpus(index), Apply | Commit) => {
                let id = self.memory.list["apps"][index]["id"].as_str()
                    .ok_or("Application unavailable")?.to_owned();
                self.route(
                    id,
                    self.memory.draft_gpu.clone(),
                    self.memory.draft_power.clone(),
                    self.memory.draft_cores.clone(),
                )?;
            }
            (Dialog::Gpus(_), Cancel) => self.show(Dialog::Apps),
            (Dialog::Apps, Cancel) => self.show(Dialog::Memory),
            (Dialog::Main, Project) | (Dialog::Project, Detect) => self.project_menu()?,
            (Dialog::Project, Choose(i)) if self.layout.available(i) => {
                if self.layout.current == Some(i) {
                    if self.standalone {
                        self.show(Dialog::Main);
                    } else {
                        self.warning = "This layout is already active.".into();
                    }
                    return Ok(());
                }
                self.bridge.request(self.layout.choices[i].request())?;
                self.show(Dialog::ProjectConfirm(
                    Instant::now() + Duration::from_secs(crate::project::CONFIRM_SECONDS),
                    i,
                ));
                self.focus = Some(Cancel);
            }
            (Dialog::ProjectConfirm(_, _), Commit | Cancel) => {
                let keep = a == Commit && self.remaining() != Some(0);
                if let Err(e) = self
                    .bridge
                    .request(json!({"op":if keep{"confirm"}else{"revert"}}))
                {
                    self.project_menu()?;
                    return Err(e);
                }
                self.show(Dialog::Main);
                if !self.standalone {
                    self.refresh()?;
                    self.note = if keep {
                        "Display settings applied"
                    } else {
                        "Previous settings restored"
                    }
                    .into();
                }
            }
            (Dialog::Project, Cancel) => {
                self.show(Dialog::Main);
                if !self.standalone {
                    self.refresh()?;
                }
            }
            (Dialog::MonitorConfirm(_, previous), Commit | Cancel) => {
                let keep = a == Commit && self.remaining() != Some(0);
                self.show(Dialog::Main);
                // Resolve by the old device ID in refresh, even after a hotplug.
                if !keep {
                    self.selected = previous;
                }
                self.refresh()?;
            }
            (_, Cancel) => {
                self.show(Dialog::Main);
                if a == Cancel {
                    self.name.clear()
                }
            }
            (Dialog::Main, Theme) => {
                self.ui.light = !self.ui.light;
                self.ui.save()?;
            }
            (Dialog::Main, Language) => {
                self.show(Dialog::Languages);
                self.focus = Some(Choose(self.ui.lang));
            }
            (Dialog::Languages, Choose(index)) if index < crate::ui::LANGS.len() => {
                self.ui.lang = index;
                self.show(Dialog::Main);
                self.ui.save()?;
            }
            (Dialog::Main, Display) | (Dialog::Displays, Detect) => {
                if self.live.is_none() || a == Detect {
                    self.rollback()?;
                    self.refresh()?;
                }
                self.show(Dialog::Displays)
            }
            (Dialog::Main, Compare) => self.compare = !self.compare,
            (Dialog::Main, Profiles) => self.show(Dialog::Profiles),
            (Dialog::Main, Icc) if !self.icc.is_empty() => {
                self.show(Dialog::Icc);
                self.page = self.icc_index / 6;
            }
            (Dialog::Icc, Choose(i)) if i < self.icc.len() => {
                self.icc_index = i;
                self.show(Dialog::Main);
            }
            (Dialog::Main, Reset) => {
                let id = self.display().ok_or("No display selected")?.id.clone();
                let result = self.bridge.request(json!({"op":"reset","id":id}));
                self.live = None;
                self.refresh()?;
                result?;
                self.note = "System defaults restored".into();
            }
            (Dialog::Main, Save) => {
                if self.profile_issue {
                    return Err("Cannot read saved presets. Check profiles.json.".into());
                }
                self.name.clear();
                self.show(Dialog::Save)
            }
            (Dialog::Main, Apply) => {
                let Some(device) = self.display() else {
                    return Err("No display selected".into());
                };
                if !device.reason.is_empty() {
                    return Err(device.reason.clone().into());
                }
                self.update_colors()?;
                if self.live.take().is_some() {
                    if let Err(e) = self.bridge.request(json!({"op":"confirm"})) {
                        self.refresh()?;
                        return Err(e);
                    }
                    self.current = self.values;
                    self.original_icc = self.icc_index;
                    self.note = "Display settings applied".into();
                } else {
                    self.note = "These settings are already active".into();
                }
            }
            (Dialog::Profiles, Choose(i)) => {
                self.values = self.profiles[i].1;
                self.active_profile = Some(i);
                self.show(Dialog::Main)
            }
            (Dialog::Displays, Choose(i)) => {
                self.show(Dialog::Main);
                if i != self.selected && i < self.displays.len() {
                    let previous = self.selected;
                    if let Err(error) = self.select(i) {
                        self.selected = previous;
                        self.refresh()?;
                        return Err(error);
                    }
                    self.show(Dialog::MonitorConfirm(Instant::now() + Duration::from_secs(crate::project::CONFIRM_SECONDS), previous));
                    self.focus = Some(Cancel);
                }
            }
            (Dialog::Profiles, Remove(i)) => {
                self.show(Dialog::Delete(i));
                self.focus = Some(Cancel)
            }
            (Dialog::Delete(i), Commit) => {
                let mut names = self.profiles.clone();
                names.remove(i);
                store_profiles(&names)?;
                self.profiles = names;
                self.active_profile = None;
                self.show(Dialog::Profiles)
            }
            (Dialog::Save, Commit) => {
                let name = self.name.trim();
                if name.is_empty() {
                    return Err("Enter a name for your preset.".into());
                }
                if self.profiles.iter().any(|(n, _)| {
                    n.to_lowercase() == name.to_lowercase()
                        || self.ui.tr(n).to_lowercase() == name.to_lowercase()
                }) {
                    return Err("Choose a different name. This one is in use.".into());
                }
                let mut names = self.profiles.clone();
                names.push((name.to_string(), self.values));
                store_profiles(&names)?;
                self.profiles = names;
                self.active_profile = Some(self.profiles.len() - 1);
                self.show(Dialog::Main);
                self.note = "Preset saved".into()
            }
            (_, Previous) => {
                self.page = self.page.saturating_sub(1);
                self.focus = None
            }
            (_, Next) => {
                self.page += 1;
                self.focus = None
            }
            _ => (),
        }
        Ok(())
    }
    pub fn is_busy(&self) -> bool {
        self.memory.pending.is_some()
            || self.memory.picker.is_some()
            || self.power.pending.is_some()
    }
    pub fn rollback_live(&mut self) {
        let _ = self.rollback();
    }
    pub fn set_compare(&mut self, compare: bool) {
        self.compare = compare;
    }
    pub fn set_slider(&mut self, index: usize, value: i32) {
        self.change(Action::Slider(index), value);
    }
    pub fn set_reserve_steps(&mut self, steps: i32) {
        self.change(Action::Reserve, steps);
    }
    pub fn set_power_cap(&mut self, watts: i32) {
        self.change(Action::PowerCap, watts);
    }
    pub fn set_split(&mut self, split: i32) {
        self.change(Action::Split, split);
    }
    pub fn set_dynamic_power(&mut self, on: bool) {
        if self.power.supported && !self.is_busy() {
            self.power.set_dynamic(on);
            self.note.clear();
            self.warning.clear();
        }
    }
    pub fn set_shared_memory(&mut self, on: bool) {
        if self.memory.available && !self.is_busy() && self.memory.shared != on {
            self.memory.shared = on;
            self.memory.steps = if on { 8 } else { 4 };
            self.note.clear();
            self.warning.clear();
        }
    }
    pub fn set_search_text(&mut self, text: &str) {
        self.memory.search.set_text(text);
        self.page = 0;
        self.note.clear();
        self.warning.clear();
    }
    pub fn set_preset_name(&mut self, text: &str) {
        self.name = text.chars().take(20).collect();
        self.warning.clear();
    }
    pub fn select_language(&mut self, index: usize) {
        if index < crate::ui::LANGS.len() {
            self.ui.lang = index;
            if self.dialog == Dialog::Languages {
                self.show(Dialog::Main);
            }
            if let Err(e) = self.ui.save() {
                self.warning = e.to_string();
            }
        }
    }
    pub fn set_dialog(&mut self, d: Dialog) {
        self.dialog = d;
    }
    fn change(&mut self, a: Action, value: i32) {
        match a {
            Action::Slider(i) => {
                let [lo, hi] = LIMITS[i];
                self.values[i] = value.clamp(lo, hi);
                self.active_profile = None;
            }
            Action::Reserve => self.memory.steps = value.clamp(1, 16),
            Action::PowerCap => self.power.set_cap(value),
            Action::Split => self.split = value.clamp(30, 424),
            _ => return,
        }
        self.note.clear();
        self.warning.clear();
    }
    #[allow(dead_code)]
    pub fn motion(&mut self, x: i32) {
        match self.drag {
            Some(a @ Action::Slider(i)) => {
                let [lo, hi] = LIMITS[i];
                self.change(a, lo + ((x - 568) * (hi - lo) + 184) / 368)
            }
            Some(a @ Action::Reserve) => self.change(a, 1 + (x - 187 + 20) / 41),
            Some(a @ Action::PowerCap) => {
                let lo = self.power.cap_min_w;
                let span = (self.power.cap_max_w - lo).max(1);
                self.change(a, lo + ((x - 187) * span + 307) / 615)
            }
            Some(a @ Action::Split) => self.change(a, x - 50),
            _ => (),
        }
    }
    #[allow(dead_code)]
    pub fn step(&mut self, a: Action, delta: i32) {
        match a {
            Action::Slider(i) => self.change(a, self.values[i] + delta),
            Action::Reserve => self.change(a, self.memory.steps + delta),
            Action::PowerCap => self.change(a, self.power.cap_w + delta * 5),
            Action::Split => self.change(a, self.split + delta * 5),
            _ => (),
        }
    }
    #[allow(dead_code)]
    pub fn key(&mut self, sym: u32, shift: bool, ctrl: bool, actions: &[Action]) {
        use Action::*;
        if self.dialog == Dialog::Project && matches!(sym, 0xff52 | 0xff54) {
            let index = if let Some(Choose(i)) = self.focus {
                Some(i)
            } else {
                None
            };
            if let Some(i) = self.layout.step(index, sym == 0xff52) {
                self.focus = Some(Choose(i));
                self.page = i / crate::project::PER_PAGE;
            }
            return;
        }
        if self.remaining().is_some() && matches!(sym, 0xff51..=0xff54) {
            self.focus = Some(if self.focus == Some(Cancel) {
                Commit
            } else {
                Cancel
            });
            return;
        }
        if self.dialog == Dialog::Languages && matches!(sym, 0xff52 | 0xff54) {
            let i = match self.focus {
                Some(Choose(i)) => i,
                _ => self.ui.lang,
            };
            let n = crate::ui::LANGS.len();
            self.focus = Some(Choose((i + if sym == 0xff52 { n - 1 } else { 1 }) % n));
            return;
        }
        match sym {
            0xff09 | 0xfe20 => {
                let len = actions.len();
                if len == 0 {
                    return;
                }
                let pos = actions.iter().position(|a| Some(*a) == self.focus);
                self.focus = Some(
                    actions[if shift {
                        (pos.unwrap_or(0) + len - 1) % len
                    } else {
                        (pos.map_or(0, |i| i + 1)) % len
                    }],
                );
            }
            0xff1b if self.dialog == Dialog::Apps && self.memory.search.0.length()>0 => {
                self.activate(ClearSearch);
            }
            0xff0d | 0xff8d if self.dialog == Dialog::Apps && self.focus == Some(Search) => {
                if let Some(&choice) = actions.iter().find(|a|matches!(a,Choose(_))) {
                    self.activate(choice);
                }
            }
            0xff1b => {
                if self.dialog == Dialog::Main {
                    let _ = self.rollback();
                    self.compare = false;
                    self.note.clear();
                    self.warning.clear()
                } else {
                    self.activate(Cancel)
                }
            }
            0xff0d | 0xff8d => {
                if let Some(a) = self.focus {
                    self.activate(a)
                } else if self.dialog == Dialog::Save {
                    self.activate(Commit)
                }
            }
            _ if self.dialog == Dialog::Apps && (sym != 0x20 || self.focus == Some(Search)) => {
                if ctrl && matches!(sym,0x46 | 0x66) {
                    self.focus = Some(Search);
                    self.memory.search.0.select_region(0,None);
                } else if sym == 0xff55 || sym == 0xff56 {
                    let action = if sym == 0xff55 { Previous } else { Next };
                    if actions.contains(&action) {self.activate(action);}
                } else if self.memory.search.edit(sym, shift, ctrl) {
                    self.page = 0;
                    self.focus = Some(Search);
                    self.note.clear();
                    self.warning.clear();
                }
            }
            0xff08 if self.dialog == Dialog::Save => {
                self.name.pop();
                self.warning.clear();
            }
            _ if self.dialog == Dialog::Save => {
                if let Some(c) =
                    hex_toolkit::keysym::keyval_to_unicode(sym).filter(|c| !c.is_control() && !ctrl)
                {
                    if self.name.chars().count() < 20 {
                        self.name.push(c);
                        self.warning.clear();
                    }
                }
            }
            0x20 => {
                if let Some(a) = self.focus {
                    self.activate(a)
                }
            }
            0xff51..=0xff54 | 0xff50 | 0xff57 => {
                if let Some(a) = self.focus {
                    self.step(
                        a,
                        match sym {
                            0xff50 => -200,
                            0xff57 => 200,
                            0xff51 | 0xff54 => {
                                if shift {
                                    -10
                                } else {
                                    -1
                                }
                            }
                            _ => {
                                if shift {
                                    10
                                } else {
                                    1
                                }
                            }
                        },
                    )
                }
            }
            _ => (),
        }
    }
}
