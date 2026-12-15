#[macro_use]
mod json;
mod app;
mod landscape;
mod memory;
mod model;
mod panel;
mod power;
mod project;
mod surfaces;
mod ui;

use app::{Action, App, Dialog};
use hex_toolkit::RgbProfile;

pub type Failure = Box<dyn std::error::Error>;
pub type Settings = [i32; 6];

pub const WIDTH: i32 = 990;
pub const HEIGHT: i32 = 666;
pub const LABELS: [&str; 6] = ["Brightness", "Contrast", "Gamma", "Red", "Green", "Blue"];
pub const LIMITS: [[i32; 2]; 6] = [
    [40, 150],
    [50, 150],
    [50, 200],
    [50, 120],
    [50, 120],
    [50, 120],
];
pub const DEFAULTS: Settings = [100; 6];

fn main() -> Result<(), Failure> {
    let mut args = std::env::args().skip(1);
    let command = args.next();
    let view_arg = if command.as_deref() == Some("--screenshot") {
        std::env::args().nth(3)
    } else {
        None
    };
    let standalone = command.as_deref() == Some("--project")
        || (command.as_deref() == Some("--screenshot") && view_arg.as_deref() == Some("picker"));

    let mut app = App::new(standalone)?;

    match command.as_deref() {
        Some("--screenshot") => {
            let path = args.next().ok_or("--screenshot needs a path")?;
            let view = args.next();
            // Offscreen rendering has no event loop to poll the status query.
            if matches!(view.as_deref(), Some("memory" | "apps" | "gpus" | "running")) {
                app.memory = memory::Memory::read();
                app.set_dialog(Dialog::Memory);
            }
            match view.as_deref() {
                Some("project") => app.activate(Action::Project),
                Some("picker") => (),
                Some("memory") => (),
                Some("power") => app.activate(Action::Power),
                Some("save") | Some("save-hover") => app.activate(Action::Save),
                Some("apps" | "gpus" | "running") => {
                    app.activate(Action::Apps);
                    if view.as_deref() == Some("running") {
                        app.activate(Action::Filter(1));
                    }
                    if view.as_deref() == Some("gpus") && app.memory.list["apps"][0].is_object() {
                        app.activate(Action::Choose(0));
                    }
                }
                Some("languages") => app.set_dialog(Dialog::Languages),
                Some("displays") => app.set_dialog(Dialog::Displays),
                Some("confirm") => {
                    let deadline = std::time::Instant::now()
                        + std::time::Duration::from_secs(project::CONFIRM_SECONDS);
                    app.set_dialog(Dialog::MonitorConfirm(deadline, app.selected));
                }
                Some("icc") => app.set_dialog(Dialog::Icc),
                Some("light") => app.ui.light = true,
                Some("dark") => app.ui.light = false,
                Some("compare") => app.set_compare(true),
                Some("profiles") => app.set_dialog(Dialog::Profiles),
                None => (),
                _ => return Err("Unknown screenshot view".into()),
            }
            let surface = panel::render_offscreen(app, 2)?;
            let encoded = hex_toolkit::png::encode_png_rgba(
                surface.dimensions(),
                surface.pixels(),
                RgbProfile::Srgb,
                Default::default(),
            )?;
            std::fs::write(path, encoded.into_bytes())?;
            Ok(())
        }
        None | Some("--project") => panel::run(app),
        _ => Err(
            "Usage: slate-display [--project | --screenshot FILE.png [dark|light|compare|project|picker|memory|power|apps|gpus|running|languages|displays|profiles|icc|save|confirm]]"
                .into(),
        ),
    }
}
