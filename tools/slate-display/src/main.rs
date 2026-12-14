#[macro_use]
mod json;
mod memory;
mod power;
mod project;
mod ui;
use ui::Colors;
mod app;
mod model;
mod native;
use app::{Action, App, Dialog};
use model::{adjust, preview_lut};
mod canvas;
mod landscape;
use canvas::*;
use hex_toolkit::{CpuSurface, PixelDimensions, RgbProfile};
type Failure = Box<dyn std::error::Error>;
const WIDTH: i32 = 990;
const HEIGHT: i32 = 666;
const LABELS: [&str; 6] = ["Brightness", "Contrast", "Gamma", "Red", "Green", "Blue"];
const LIMITS: [[i32; 2]; 6] = [
    [20, 120],
    [50, 150],
    [50, 200],
    [0, 125],
    [0, 125],
    [0, 125],
];
type Settings = [i32; 6];
const DEFAULTS: Settings = [100; 6];
fn small(p: &mut Canvas, c: Colors, x: i32, y: i32, s: &str) {
    p.text_fit(
        x,
        y,
        s,
        14,
        false,
        c.muted,
        0,
        if x == 272 { 446 } else { 480 },
    )
}
fn chevron(p: &mut Canvas, c: Colors, x: i32, y: i32) {
    p.line(x - 4, y - 2, x, y + 2, c.muted);
    p.line(x, y + 2, x + 4, y - 2, c.muted)
}
fn button(p: &mut Canvas, c: Colors, x: i32, y: i32, w: i32, s: &str, primary: bool) {
    p.round(x, y, w, 40, 10, if primary { c.accent } else { c.button });
    p.text_fit(
        x + w / 2,
        y + 20,
        s,
        14,
        true,
        if primary { c.on_accent } else { c.text },
        1,
        w - 12,
    );
}
fn card(p: &mut Canvas, c: Colors, x: i32, y: i32, w: i32, h: i32) {
    p.round(x, y, w, h, 16, c.border);
    p.round(x + 1, y + 1, w - 2, h - 2, 15, c.panel)
}
fn short(text: &str, n: usize) -> String {
    let label = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if label.chars().count() > n {
        format!(
            "{}…",
            label.chars().take(n.saturating_sub(1)).collect::<String>()
        )
    } else {
        label
    }
}
fn render(p: &mut Canvas, scene: &[u32], app: &App) -> Vec<Hit> {
    use Action::*;
    let c = app.ui.colors();
    let t = |key: &'static str| app.ui.tr(key);
    let mut hits = vec![];
    let values = app.values;
    let lut = preview_lut(app.current, values);
    let preview = |x: i32, c: u32| {
        if !app.compare || x >= app.split {
            c
        } else {
            adjust(&lut, c)
        }
    };
    let device = app.display();
    p.rect(0, 84, WIDTH, 1, c.border);
    toolbar(p, app, &mut hits);
    hits.push(Hit(Display, 676, 12, 284, 61, 12));
    hits.push(Hit(Compare, 383, 123, 121, 32, 8));
    for i in 0..3 {
        for j in 0..10 {
            p.round(
                36 - j / 2,
                24 + i * 13 + j,
                35,
                1,
                0,
                [0x76f5ce, 0x57c4ea, 0x8a86fc][i as usize],
            )
        }
    }
    p.text(82, 42, "Slate", 28, true, c.text, 0);
    p.rect(180, 29, 1, 28, c.border);
    p.text_fit(200, 43, t("Display color"), 20, false, c.text, 0, 170);
    p.round(676, 12, 284, 61, 12, c.panel);
    p.round(693, 31, 27, 18, 4, c.accent);
    p.round(695, 33, 23, 14, 2, c.panel);
    p.rect(705, 49, 3, 3, c.accent);
    p.rect(699, 52, 15, 2, c.accent);
    p.text_fit(
        733,
        31,
        device.map_or(t("No display"), |d| &d.name),
        15,
        true,
        c.text,
        0,
        186,
    );
    p.text_fit(
        733,
        52,
        device.map_or(t("Select to refresh"), |d| &d.details),
        13,
        false,
        c.muted,
        0,
        190,
    );
    chevron(p, c, 938, 42);
    card(p, c, 30, 108, 494, 342);
    p.text(50, 139, t("Preview"), 19, true, c.text, 0);
    p.round(
        383,
        123,
        121,
        32,
        8,
        if app.compare { c.selected } else { c.button },
    );
    p.rect(398, 133, 6, 12, c.muted);
    p.rect(407, 131, 1, 16, c.text);
    p.rect(410, 133, 6, 12, 0x657590);
    p.text_fit(428, 139, t("Compare"), 14, true, c.text, 0, 69);
    let d = p.density;
    let (width, height) = (454 * d, 227 * d);
    let r = 10 * d;
    for y in 0..height {
        for x in 0..width {
            let dx = (r - x.min(width - 1 - x)).max(0);
            let dy = (r - y.min(height - 1 - y)).max(0);
            if dx * dx + dy * dy <= r * r {
                let color = preview(x / d, scene[(y * width + x) as usize]);
                let _ = p
                    .surface
                    .set_pixel((50 * d + x) as u32, (168 * d + y) as u32, rgb(color));
            }
        }
    }
    if app.compare {
        hits.push(Hit(Split, 50, 168, 454, 227, 10));
        let x = 50 + app.split;
        p.rect(x, 168, 2, 227, c.text);
        p.dot(x + 1, 282, 14, c.text);
        p.line(x - 3, 278, x - 7, 282, c.bg);
        p.line(x - 7, 282, x - 3, 286, c.bg);
        p.line(x + 5, 278, x + 9, 282, c.bg);
        p.line(x + 9, 282, x + 5, 286, c.bg);
        if app.split > 90 {
            p.round(60, 177, 72, 24, 6, c.bg);
            p.text(96, 189, t("Current"), 12, true, c.text, 1)
        }
        if app.split < 324 {
            p.round(376, 177, 118, 24, 6, c.bg);
            p.text_fit(435, 189, t("Preview"), 12, true, c.text, 1, 108)
        }
    }
    p.rect(49, 407, 455, 24, c.border);
    for i in 0..16 {
        let x = i * 454 / 16;
        let next = (i + 1) * 454 / 16;
        p.rect(
            50 + x,
            408,
            next - x - 1,
            22,
            preview(x, mix(0, 0xffffff, i as f32 / 15.)),
        );
    }
    card(p, c, 30, 468, 494, 112);
    p.text_fit(48, 499, t("Preset"), 15, true, c.text, 0, 124);
    p.round(178, 479, 199, 40, 10, c.button);
    for (i, color) in [0xff868e, c.accent, 0x7d9ff8].into_iter().enumerate() {
        p.dot(193 + i as i32 * 7, 499, 5, color)
    }
    p.text_fit(220, 499, app.profile_label(), 14, false, c.text, 0, 123);
    chevron(p, c, 358, 499);
    button(p, c, 385, 479, 119, t("Save"), false);
    hits.push(Hit(Profiles, 178, 479, 199, 40, 10));
    hits.push(Hit(Save, 385, 479, 119, 40, 10));
    p.text_fit(48, 549, t("Monitor ICC"), 15, true, c.text, 0, 124);
    p.round(178, 529, 326, 40, 10, c.button);
    if let Some(entry) = app.icc.get(app.icc_index) {
        p.text_fit(193, 549, &entry.1, 14, false, c.text, 0, 270);
        chevron(p, c, 484, 549);
        hits.push(Hit(Icc, 178, 529, 326, 40, 10));
    } else {
        p.text_fit(193, 549, t("Unavailable"), 14, false, c.muted, 0, 286);
    }
    card(p, c, 544, 108, 416, 472);
    p.text(568, 139, t("Tone"), 19, true, c.text, 0);
    p.text(568, 376, t("Color balance"), 19, true, c.text, 0);
    p.rect(568, 344, 368, 1, c.border);
    for i in 0..6 {
        let y = if i < 3 {
            181 + i as i32 * 57
        } else {
            417 + (i as i32 - 3) * 57
        };
        hits.push(Hit(Slider(i), 558, y - 15, 388, 52, 8));
        let tone = if i < 3 { c.accent } else { c.channels[i - 3] };
        p.text(568, y, t(LABELS[i]), 16, false, c.text, 0);
        p.text(
            936,
            y,
            &if i == 2 {
                format!("{:.2}", values[i] as f64 / 100.)
                    .replace('.', if app.ui.lang == 0 { "." } else { "," })
            } else {
                format!("{}%", values[i])
            },
            15,
            true,
            tone,
            2,
        );
        let [lo, hi] = LIMITS[i];
        let w = (values[i] - lo) * 368 / (hi - lo);
        p.round(568, y + 20, 368, 6, 3, c.track);
        p.round(568, y + 20, w, 6, 3, tone);
        p.dot(568 + w, y + 23, 10, c.panel);
        p.dot(568 + w, y + 23, 8, c.text);
        p.dot(568 + w, y + 23, 4, tone);
    }
    p.rect(0, 603, WIDTH, 1, c.border);
    button(p, c, 30, 615, 126, t("Memory"), false);
    hits.push(Hit(Memory, 30, 615, 126, 40, 10));
    button(p, c, 166, 615, 126, t("Power"), false);
    hits.push(Hit(Power, 166, 615, 126, 40, 10));
    let problem = if !app.warning.is_empty() {
        &app.warning
    } else {
        device.map_or("No display detected", |d| &d.reason)
    };
    if !problem.is_empty() {
        p.text_fit(306, 635, app.ui.tr(problem), 14, false, c.warning, 0, 232)
    } else if !app.note.is_empty() {
        p.text_fit(306, 635, app.ui.tr(&app.note), 14, false, c.muted, 0, 232)
    }
    p.text_fit(740, 635, t("Reset to defaults"), 14, true, c.muted, 2, 191);
    let available = device.is_some_and(|d| d.reason.is_empty());
    button(p, c, 769, 615, 191, t("Apply changes"), available);
    hits.push(Hit(Reset, 544, 615, 205, 40, 10));
    if available {
        hits.push(Hit(Apply, 769, 615, 191, 40, 10));
    }
    if app.dialog == Dialog::Languages {
        hits.clear();
        language_menu(p, app, &mut hits);
    } else if app.dialog != Dialog::Main {
        p.surface.composite_rect(
            p.surface.dimensions().bounds(),
            hex_toolkit::RgbaPixel::new(5, 10, 18, 185),
        );
        hits.clear();
        modal(p, app, &mut hits);
    }
    highlights(p, app, hits)
}
fn highlights(p: &mut Canvas, app: &App, hits: Vec<Hit>) -> Vec<Hit> {
    use Action::*;
    let c = app.ui.colors();
    for Hit(a, x, y, w, h, r) in &hits {
        if Some(*a) == app.focus && *a != Search {
            p.rect(*x + 5, y + h + 1, w - 10, 2, c.accent)
        }
        if Some(*a) == app.hover && !matches!(a, Slider(_) | Split | Reserve | PowerCap | Search) {
            p.tint_round(
                *x,
                *y,
                *w,
                *h,
                *r,
                if app.ui.light {
                    hex_toolkit::RgbaPixel::new(5, 49, 83, 22)
                } else {
                    hex_toolkit::RgbaPixel::new(255, 255, 255, 18)
                },
            );
        }
    }
    hits
}

struct Hit(Action, i32, i32, i32, i32, i32);
impl Hit {
    fn contains(&self, x: i32, y: i32) -> bool {
        x >= self.1 && x < self.1 + self.3 && y >= self.2 && y < self.2 + self.4
    }
}
fn modal(p: &mut Canvas, app: &App, hits: &mut Vec<Hit>) {
    use Action::*;
    let c = app.ui.colors();
    let t = |key: &'static str| app.ui.tr(key);
    let (title, subtitle, submit) = match app.dialog {
        Dialog::Project | Dialog::ProjectConfirm(..) | Dialog::MonitorConfirm(..) => return project::render(p, app, hits),
        Dialog::Memory | Dialog::Apps | Dialog::Gpus(_) => return memory::render(p, app, hits),
        Dialog::Power => return power::render(p, app, hits),
        Dialog::Languages | Dialog::Main => return,
        Dialog::Save => (
            "Save new preset",
            "Reuse these adjustments on any display.",
            "Save preset",
        ),
        Dialog::Delete(_) => (
            "Delete preset?",
            "The current display settings will remain unchanged.",
            "Delete",
        ),
        Dialog::Icc => (
            "Monitor profile (ICC)",
            "Applies across the desktop on this monitor.",
            "",
        ),
        Dialog::Displays => (
            "Choose a display",
            "Switching displays discards unapplied edits.",
            "",
        ),
        Dialog::Profiles => ("Presets", "Choose a preset or a saved adjustment.", ""),
    };
    let list = matches!(
        app.dialog,
        Dialog::Displays | Dialog::Profiles | Dialog::Icc
    );
    let y = if list { 86 } else { 204 };
    let bottom = HEIGHT - y;
    card(p, c, 246, y, 498, bottom - y);
    p.text(272, y + 36, app.ui.tr(title), 21, true, c.text, 0);
    small(p, c, 272, y + 66, app.ui.tr(subtitle));
    let mut button_at = |a, x, w, label: &str, main| {
        hits.push(Hit(a, x, bottom - 65, w, 40, 10));
        button(p, c, x, bottom - 65, w, app.ui.tr(label), main)
    };
    button_at(
        Cancel,
        if list { 602 } else { 272 },
        116,
        if list { "Done" } else { "Cancel" },
        false,
    );
    if !list {
        button_at(Commit, 543, 175, submit, true)
    }
    match app.dialog {
        Dialog::Save => {
            p.round(272, y + 98, 446, 48, 8, c.accent);
            p.round(273, y + 99, 444, 46, 7, c.bg);
            let (name, color) = if app.name.is_empty() {
                (t("Preset name").to_owned(), c.muted)
            } else {
                (format!("{}│", app.name), c.text)
            };
            p.text_fit(285, y + 122, &name, 16, false, color, 0, 414);
        }
        Dialog::Delete(i) => p.text(
            272,
            y + 124,
            &short(&app.profiles[i].0, 21),
            18,
            true,
            c.text,
            0,
        ),
        Dialog::Profiles | Dialog::Displays | Dialog::Icc => {
            let icc = app.dialog == Dialog::Icc;
            let displays = app.dialog == Dialog::Displays;
            let len = if icc {
                app.icc.len()
            } else if displays {
                app.displays.len()
            } else {
                app.profiles.len()
            };
            let per = 6;
            let start = app.page * per;
            for i in start..(start + per).min(len) {
                let top = y + 93 + (i - start) as i32 * 52;
                let (name, selected) = if icc {
                    (app.icc[i].1.as_str(), app.icc_index == i)
                } else if displays {
                    (app.displays[i].name.as_str(), app.selected == i)
                } else {
                    (
                        app.profiles[i].0.as_str(),
                        app.profile_name() == app.profiles[i].0,
                    )
                };
                let delete = !icc && !displays && i >= model::PRESETS.len();
                let w = if delete { 350 } else { 446 };
                p.round(
                    272,
                    top,
                    w,
                    46,
                    8,
                    if selected { c.selected } else { c.button },
                );
                p.text_fit(
                    284,
                    top + if displays { 14 } else { 23 },
                    if !icc && !displays && !delete {
                        app.ui.tr(name)
                    } else {
                        name
                    },
                    15,
                    true,
                    if selected { c.accent } else { c.text },
                    0,
                    w - 24,
                );
                if displays {
                    let d = &app.displays[i];
                    p.text_fit(
                        284,
                        top + 33,
                        if d.reason.is_empty() {
                            &d.details
                        } else {
                            app.ui.tr(&d.reason)
                        },
                        13,
                        false,
                        c.muted,
                        0,
                        415,
                    )
                }
                hits.push(Hit(Choose(i), 272, top, w, 46, 8));
                if delete {
                    p.text(675, top + 23, t("Delete"), 14, true, c.warning, 1);
                    hits.push(Hit(Remove(i), 632, top, 86, 46, 8))
                }
            }
            if displays && len == 0 {
                small(p, c, 272, y + 147, t("No display detected"));
            }
            if displays {
                button(p, c, 467, bottom - 65, 120, t("Detect"), false);
                hits.push(Hit(Detect, 467, bottom - 65, 120, 40, 10));
            }
            if app.page > 0 {
                hits.push(Hit(Previous, 272, bottom - 65, 90, 40, 10));
                button(p, c, 272, bottom - 65, 90, t("Back"), false)
            }
            if start + per < len {
                hits.push(Hit(Next, 370, bottom - 65, 90, 40, 10));
                button(p, c, 370, bottom - 65, 90, t("Next"), false)
            }
        }
        Dialog::Memory | Dialog::Power | Dialog::Apps | Dialog::Gpus(_) | Dialog::Languages | Dialog::Main | Dialog::Project | Dialog::ProjectConfirm(..) | Dialog::MonitorConfirm(..) => (),
    }
    if !app.warning.is_empty() {
        p.text_fit(
            272,
            bottom - 92,
            app.ui.tr(&app.warning),
            13,
            false,
            c.warning,
            0,
            446,
        )
    }
}

fn toolbar(p: &mut Canvas, app: &App, hits: &mut Vec<Hit>) {
    let c = app.ui.colors();
    let icon = if app.ui.light { c.text } else { c.accent };
    p.round(382, 21, 118, 42, 11, c.button);
    p.round(394, 32, 19, 14, 3, icon);
    p.round(396, 34, 15, 10, 1, c.button);
    p.round(400, 38, 19, 14, 3, icon);
    p.round(402, 40, 15, 10, 1, c.button);
    p.text_fit(456, 42, app.ui.tr("Project"), 14, true, c.text, 1, 72);
    hits.push(Hit(Action::Project, 382, 21, 118, 42, 11));
    p.round(512, 21, 46, 42, 11, c.button);
    if app.ui.light {
        p.dot(535, 42, 11, icon);
        p.dot(540, 38, 10, c.button);
    } else {
        p.dot(535, 42, 6, icon);
        for (x, y) in [
            (0, 10),
            (7, 7),
            (10, 0),
            (7, -7),
            (0, -10),
            (-7, -7),
            (-10, 0),
            (-7, 7),
        ] {
            p.line(535 + x, 42 + y, 535 + x * 13 / 10, 42 + y * 13 / 10, icon);
        }
    }
    p.round(
        570,
        21,
        82,
        42,
        11,
        if app.dialog == Dialog::Languages {
            c.selected
        } else {
            c.button
        },
    );
    ui::flag(p, app.ui.lang, 586, 33);
    chevron(p, c, 633, 42);
    hits.push(Hit(Action::Theme, 512, 21, 46, 42, 11));
    hits.push(Hit(Action::Language, 570, 21, 82, 42, 11));
    if app.hover == Some(Action::Theme) || app.focus == Some(Action::Theme) {
        let hint = app.ui.tr(if app.ui.light {
            "Dark theme"
        } else {
            "Light theme"
        });
        p.round(459, 68, 152, 28, 7, c.text);
        p.text(535, 82, hint, 13, true, c.bg, 1);
    }
}
fn language_menu(p: &mut Canvas, app: &App, hits: &mut Vec<Hit>) {
    let c = app.ui.colors();
    for pad in 0i32..7 {
        let color = hex_toolkit::RgbaPixel::new(9, 19, 36, 7);
        let radius = 16 + pad;
        for row in 0..radius {
            let inset = (radius as f32 - ((radius * radius - (radius - row).pow(2)) as f32).sqrt())
                .round() as i32;
            for y in [73 - pad + row, 320 + pad - row] {
                p.tint(386 - pad + inset, y, 266 + 2 * (pad - inset), 1, color);
            }
        }
        p.tint(386 - pad, 89, 266 + 2 * pad, 216, color);
    }
    card(p, c, 386, 69, 266, 248);
    for (i, (_, name)) in ui::LANGS.iter().enumerate() {
        let y = 78 + i as i32 * 46;
        let selected = i == app.ui.lang;
        if selected {
            p.round(394, y, 250, 44, 9, c.selected)
        }
        ui::flag(p, i, 406, y + 13);
        p.text(
            443,
            y + 22,
            name,
            15,
            selected,
            if selected { c.accent } else { c.text },
            0,
        );
        if selected {
            p.line(618, y + 22, 622, y + 26, c.accent);
            p.line(622, y + 26, 630, y + 17, c.accent)
        }
        hits.push(Hit(Action::Choose(i), 394, y, 250, 44, 9));
    }
}
fn main() -> Result<(), Failure> {
    let mut fonts = Fonts::new();
    let mut scenes: [Option<Vec<u32>>; 3] = Default::default();
    let mut args = std::env::args().skip(1);
    let command = args.next();
    let standalone = command.as_deref() == Some("--project")
        || (command.as_deref() == Some("--screenshot")
            && std::env::args().nth(3).as_deref() == Some("picker"));
    let mut app = App::new(standalone)?;
    let mut draw = |app: &App, density: i32| {
        let [width, height] = if app.standalone {
            project::SIZE
        } else {
            [WIDTH, HEIGHT]
        };
        let surface = CpuSurface::new(
            PixelDimensions::new((width * density) as u32, (height * density) as u32).unwrap(),
            rgb(app.ui.colors().bg),
        )
        .unwrap();
        let mut p = Canvas {
            surface,
            fonts: &mut fonts,
            density,
        };
        if app.standalone {
            let mut hits = Vec::new();
            project::render(&mut p, app, &mut hits);
            let hits = highlights(&mut p, app, hits);
            return (p.surface, hits);
        }
        let scene = scenes[density as usize - 1]
            .get_or_insert_with(|| landscape::draw(454 * density, 227 * density));
        let hits = render(&mut p, scene, app);
        (p.surface, hits)
    };
    match command.as_deref() {
        Some("--screenshot") => {
            let path = args.next().ok_or("--screenshot needs a path")?;
            match args.next().as_deref() {
                Some("project") => app.activate(Action::Project),
                Some("picker") => (),
                Some("memory") => app.activate(Action::Memory),
                Some("power") => app.activate(Action::Power),
                Some("save-hover") => app.hover = Some(Action::Save),
                Some("apps" | "gpus" | "running") => {
                    app.activate(Action::Memory);
                    app.activate(Action::Apps);
                    if std::env::args().nth(3).as_deref() == Some("running") { app.activate(Action::Filter(1)); }
                    if std::env::args().nth(3).as_deref() == Some("gpus") && app.memory.list["apps"][0].is_object() {
                        app.activate(Action::Choose(0));
                    }
                }
                Some("languages") => app.dialog = Dialog::Languages,
                Some("displays") => app.dialog = Dialog::Displays,
                Some("confirm") if app.display().is_some() => {
                    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(project::CONFIRM_SECONDS);
                    app.dialog = Dialog::MonitorConfirm(deadline, app.selected);
                    app.focus = Some(Action::Cancel);
                }
                Some("icc") => app.dialog = Dialog::Icc,
                Some("theme") => app.hover = Some(Action::Theme),
                Some("profiles") => app.dialog = Dialog::Profiles,
                None => (),
                _ => return Err("Unknown screenshot view".into()),
            }
            let (surface, _) = draw(&app, 2);
            let encoded = hex_toolkit::png::encode_png_rgba(
                surface.dimensions(),
                surface.pixels(),
                RgbProfile::Srgb,
                Default::default(),
            )?;
            std::fs::write(path, encoded.into_bytes())?;
            Ok(())
        }
        None | Some("--project") => native::run(app, draw),
        _ => Err("Usage: slate-display [--project | --screenshot FILE.png [project|picker|languages|displays|profiles|icc|theme|confirm]]".into()),
    }
}
