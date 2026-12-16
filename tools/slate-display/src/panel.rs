use crate::{
    Action, App, Dialog, Failure, HEIGHT, LABELS, LIMITS, WIDTH, landscape,
    memory::{self, APP_POWER_PLANS},
    model::PRESETS,
    power::PLANS,
    project,
    surfaces::{self, Color},
    ui::{self, LANGS},
};
use hex_toolkit::{
    Application, ApplicationRuntime, BoxOrientation, Button, Entry, EventControllerKey,
    GdkNativeDisplayManager, Grid, GridAttachment, Image, Label, ListBox, ListSelectionMode,
    MenuButton, OffscreenWindow, OwnedWidget, PixelDimensions, Popover, ProgressBar, RgbProfile,
    Scale, ScaleFactor, ScrolledWindow, Separator, Switch, TextEllipsizeMode, ToggleButton,
    WidgetAlignment, WidgetBox, WidgetBoxChildId, WidgetLayoutAxis, WidgetMargins, WidgetState,
    Window, WindowEnvironment,
    application::ApplicationFlags,
    button_box::{ButtonBox, ButtonBoxStyle},
    css::CssProvider,
    menu_button::MenuButtonDirection,
    popover::PopoverPosition,
    scrolled_window::{ScrolledWindowPolicies, ScrolledWindowPolicy},
    widget::WidgetChange,
};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    time::Instant,
};

const CSS_PRIORITY: u32 = 600;
const APP_ID: &str = "io.github.NullMagic2.SlateDisplay";

// Use the launcher artwork even when running directly from the build directory.
// Keep the X11 icon property small and provide a dedicated size for HexTk's title bar.
fn set_window_icon(window: &Window, runtime: &ApplicationRuntime) -> Result<(), Failure> {
    use hex_toolkit::{icon_theme::IconLookupFlags, image::ImagePixels, png::PngDecodeOptions};

    let theme = runtime.window_environment().icon_theme();
    if !theme.has_icon(APP_ID) {
        let pixels = ImagePixels::from_png(
            include_bytes!("../assets/slate-display.png"),
            PngDecodeOptions::pixbuf(),
        )?;
        theme.add_builtin_icon(APP_ID, pixels.dimensions().width(), pixels.into())?;
    }
    let flags = IconLookupFlags { force_size: true, ..Default::default() };
    let icons = [20, 16, 32, 48]
        .into_iter()
        .map(|size| theme.load_icon(APP_ID, size, flags))
        .collect::<Result<Vec<_>, _>>()?;
    runtime.context().wait_future(window.set_icon_list(&icons), std::time::Duration::from_secs(1))??;
    Ok(())
}

fn hex(c: Color) -> String {
    format!("#{:06x}", c & 0x00ff_ffff)
}

pub fn theme_css(light: bool) -> String {
    let c = (ui::Preferences { lang: 0, light }).colors();
    let bg = hex(c.bg);
    let panel = hex(c.panel);
    let border = hex(c.border);
    let text = hex(c.text);
    let muted = hex(c.muted);
    let accent = hex(c.accent);
    let button = hex(c.button);
    let button_hover = hex(surfaces::mix(c.button, c.accent, if light { 0.16 } else { 0.20 }));
    let button_active = hex(surfaces::mix(c.button, c.accent, if light { 0.28 } else { 0.34 }));
    let selected = hex(c.selected);
    let warning = hex(c.warning);
    let track = hex(c.track);
    let on_accent = hex(c.on_accent);
    let chan_r = hex(c.channels[0]);
    let chan_g = hex(c.channels[1]);
    let chan_b = hex(c.channels[2]);
    let primary_hover = hex(surfaces::mix(c.accent, 0xffffff, if light { 0.12 } else { 0.18 }));
    let danger_bg = hex(surfaces::mix(c.panel, c.warning, if light { 0.12 } else { 0.18 }));
    let knob_bg = if light { "#ffffff".to_string() } else { "#f5f7fd".to_string() };

    // Keep application styles off the native title bar and its window controls.
    format!(
        r#"
.slate-root label {{
    color: {text};
}}
.slate-root label.brand {{
    font-size: 20px;
    font-weight: bold;
    color: {text};
}}
.slate-root label.subtitle {{
    font-size: 14px;
    color: {muted};
}}
.slate-root label.title {{
    font-size: 18px;
    font-weight: bold;
    color: {text};
}}
.slate-root label.section {{
    font-size: 14px;
    font-weight: bold;
    color: {text};
}}
.slate-root label.muted {{
    font-size: 12px;
    color: {muted};
}}
.slate-root label.value {{
    font-size: 13px;
    font-weight: bold;
    color: {accent};
}}
.slate-root label.warning {{
    font-size: 13px;
    font-weight: bold;
    color: {warning};
}}
.slate-root label.note {{
    font-size: 13px;
    font-weight: bold;
    color: {accent};
}}
.slate-root label.badge {{
    font-size: 12px;
    font-weight: bold;
    color: {accent};
}}
buttonbox.slate-root {{
    font-size: 14px;
    background-color: {bg};
    color: {text};
    border: 0;
    border-radius: 0;
    padding: 0;
}}
buttonbox.card {{
    background-color: {panel};
    border: 1px solid {border};
    border-radius: 14px;
    padding: 14px 16px;
}}
buttonbox.inner-card {{
    background-color: {bg};
    border: 1px solid {border};
    border-radius: 10px;
    padding: 10px 12px;
}}
separator {{
    background-color: {border};
    min-width: 1px;
    min-height: 1px;
}}
.slate-root button {{
    background-color: {button};
    color: {text};
    border: 1px solid {border};
    border-radius: 9px;
    padding: 5px 12px;
    min-height: 18px;
}}
.slate-root button:hover {{
    background-color: {button_hover};
    border-color: {accent};
}}
.slate-root button:active {{
    background-color: {button_active};
    border-color: {accent};
}}
.slate-root button:focus {{
    border-color: {accent};
}}
.slate-root button:disabled {{
    opacity: 0.48;
}}
.slate-root button:checked,
.slate-root button.selected {{
    background-color: {selected};
    border-color: {accent};
    color: {text};
}}
.slate-root button.primary {{
    background-color: {accent};
    color: {on_accent};
    border-color: {accent};
    font-weight: bold;
}}
.slate-root button.primary label {{
    color: {on_accent};
    font-weight: bold;
}}
.slate-root button.primary:hover {{
    background-color: {primary_hover};
    border-color: {primary_hover};
}}
.slate-root button.destructive {{
    background-color: {danger_bg};
    color: {warning};
    border-color: {warning};
    font-weight: bold;
}}
.slate-root button.destructive label {{
    color: {warning};
    font-weight: bold;
}}
.slate-root button.flat {{
    background-color: transparent;
    border-color: transparent;
}}
.slate-root button.flat:hover {{
    background-color: {button};
    border-color: {border};
}}
.slate-root button.card-btn {{
    padding: 9px 12px;
    border-radius: 11px;
}}
buttonbox.memory-row, .slate-root button.memory-row {{
    padding: 6px 12px;
}}
.slate-root button.header-btn {{
    padding: 4px 10px;
    min-height: 16px;
    border-radius: 9px;
}}
.slate-root button.icon-btn {{
    padding: 4px 7px;
    min-height: 16px;
    border-radius: 9px;
}}
.slate-root button.display-btn {{
    padding: 3px 10px;
    min-height: 16px;
    border-radius: 9px;
}}
.slate-root button.pill {{
    padding: 4px 11px;
    min-height: 16px;
    border-radius: 999px;
}}
switch {{
    background-color: {track};
    border: 1px solid {border};
    border-radius: 999px;
    min-width: 48px;
    min-height: 26px;
    padding: 2px;
}}
switch:checked {{
    background-color: {accent};
    border-color: {accent};
}}
switch slider {{
    background-color: {knob_bg};
    border-radius: 999px;
    min-width: 20px;
    min-height: 20px;
}}
scale {{
    min-height: 24px;
    padding: 4px 0;
}}
scale.compact {{
    min-height: 20px;
    padding: 0;
}}
scale trough {{
    background-color: {track};
    border-radius: 999px;
    min-height: 6px;
}}
scale highlight {{
    background-color: {accent};
    border-radius: 999px;
    min-height: 6px;
}}
scale slider {{
    background-color: {knob_bg};
    border: 2px solid {accent};
    border-radius: 999px;
    min-width: 16px;
    min-height: 16px;
}}
scale.chan-r highlight {{
    background-color: {chan_r};
}}
scale.chan-r slider {{
    border-color: {chan_r};
}}
scale.chan-g highlight {{
    background-color: {chan_g};
}}
scale.chan-g slider {{
    border-color: {chan_g};
}}
scale.chan-b highlight {{
    background-color: {chan_b};
}}
scale.chan-b slider {{
    border-color: {chan_b};
}}
entry {{
    background-color: {bg};
    color: {text};
    border: 1px solid {border};
    border-radius: 10px;
    padding: 8px 12px;
    min-height: 22px;
}}
entry:focus {{
    border-color: {accent};
}}
progressbar trough {{
    background-color: {track};
    border-radius: 999px;
    min-height: 8px;
}}
progressbar progress {{
    background-color: {accent};
    border-radius: 999px;
    min-height: 8px;
}}
scrolledwindow {{
    background-color: transparent;
    border: 0;
}}
listbox {{
    background-color: transparent;
}}
listbox row {{
    background-color: transparent;
    border-radius: 10px;
    padding: 2px 0;
}}
popover {{
    background-color: {panel};
    color: {text};
    border: 1px solid {border};
    border-radius: 12px;
    padding: 8px;
}}
"#
    )
}

fn add_class(w: &WidgetState, class: &str) {
    if let Ok(ctx) = w.get_style_context() {
        let _ = ctx.add_class(class);
    }
}

fn set_class(w: &WidgetState, class: &str, enabled: bool) {
    if let Ok(ctx) = w.get_style_context() {
        if enabled {
            let _ = ctx.add_class(class);
        } else {
            ctx.remove_class(class);
        }
    }
}

fn set_hexpand(w: &WidgetState, expand: bool) {
    let _ = w.set_expand(WidgetLayoutAxis::Horizontal, expand);
}

fn set_vexpand(w: &WidgetState, expand: bool) {
    let _ = w.set_expand(WidgetLayoutAxis::Vertical, expand);
}

fn set_align(w: &WidgetState, h: WidgetAlignment, v: WidgetAlignment) {
    let _ = w.set_alignment(WidgetLayoutAxis::Horizontal, h);
    let _ = w.set_alignment(WidgetLayoutAxis::Vertical, v);
}

fn set_margins(w: &WidgetState, left: i16, right: i16, top: i16, bottom: i16) {
    let _ = w.set_margins(WidgetMargins {
        left,
        right,
        top,
        bottom,
    });
}

fn label(text: &str, class: Option<&str>, xalign: f32) -> Label {
    let l = Label::new(text);
    let _ = l.set_xalign(xalign);
    if let Some(c) = class {
        add_class(l.widget(), c);
    }
    l
}

fn ellipsized_label(text: &str, class: Option<&str>, xalign: f32) -> Label {
    let l = label(text, class, xalign);
    let _ = l.set_ellipsize(TextEllipsizeMode::End);
    l
}

fn hbox(spacing: i16) -> WidgetBox {
    WidgetBox::new(BoxOrientation::Horizontal, spacing)
}

fn vbox(spacing: i16) -> WidgetBox {
    WidgetBox::new(BoxOrientation::Vertical, spacing)
}

fn spacer() -> WidgetBox {
    let b = hbox(0);
    set_hexpand(&b.widget(), true);
    b
}

fn css_container(class: &str) -> ButtonBox {
    let bb = ButtonBox::new(BoxOrientation::Vertical);
    let _ = bb.set_layout(ButtonBoxStyle::Expand);
    add_class(&bb.widget(), class);
    bb
}

fn card_box(spacing: i16) -> (ButtonBox, WidgetBox) {
    let outer = css_container("card");
    let inner = vbox(spacing);
    set_hexpand(&inner.widget(), true);
    set_vexpand(&inner.widget(), true);
    let _ = outer.add(OwnedWidget::new(inner.clone()));
    (outer, inner)
}

fn inner_card_hbox(spacing: i16) -> (ButtonBox, WidgetBox) {
    let outer = css_container("inner-card");
    let inner = hbox(spacing);
    set_hexpand(&inner.widget(), true);
    let _ = outer.add(OwnedWidget::new(inner.clone()));
    (outer, inner)
}

// Let the viewport set the minimum size, independently of the current
// contents. Headers and action bars stay outside the scrolling area.
fn content_view(min_h: i32, vertical: ScrolledWindowPolicy) -> ScrolledWindow {
    let sw = ScrolledWindow::new().expect("scrolled window");
    let _ = sw.set_policies(ScrolledWindowPolicies {
        horizontal: ScrolledWindowPolicy::Never,
        vertical,
    });
    let _ = sw.set_min_content_height(min_h);
    set_hexpand(&sw.widget(), true);
    set_vexpand(&sw.widget(), true);
    sw
}

fn scrolled_list() -> (ScrolledWindow, ListBox) {
    let sw = content_view(72, ScrolledWindowPolicy::Automatic);
    let lb = ListBox::new();
    let _ = lb.set_selection_mode(ListSelectionMode::None);
    let _ = lb.set_activate_on_single_click(false);
    let _ = sw.set_child(Some(OwnedWidget::new(lb.clone())));
    (sw, lb)
}

fn format_slider_value(index: usize, value: i32) -> String {
    if index == 2 {
        format!("{:.2}", value as f32 / 100.0)
    } else {
        format!("{value}%")
    }
}

fn format_reserve_gb(steps: i32) -> String {
    let half = steps * 5;
    if half % 10 == 0 {
        format!("{} GB", half / 10)
    } else {
        format!("{}.{} GB", half / 10, half % 10)
    }
}

fn short(text: &str, n: usize) -> String {
    if text.chars().count() <= n {
        text.into()
    } else {
        let mut s: String = text.chars().take(n.saturating_sub(1)).collect();
        s.push('…');
        s
    }
}

struct MainWidgets {
    subtitle: Label,
    project_btn: Button,
    theme_btn: Button,
    theme_img: Image,
    lang_flag: Image,
    lang_code: Label,
    lang_popover: Popover,
    lang_rows: Vec<(Button, Label)>,
    display_btn: Button,
    display_name: Label,
    display_detail: Label,
    preview_heading: Label,
    compare_btn: ToggleButton,
    preview_img: Image,
    preview_slot: ScrolledWindow,
    right_card: WidgetBox,
    split_row: WidgetBox,
    split_current_lbl: Label,
    split_scale: Scale,
    split_preview_lbl: Label,
    preset_lbl: Label,
    preset_btn: Button,
    preset_name_lbl: Label,
    save_btn: Button,
    icc_lbl: Label,
    icc_btn: Button,
    icc_name_lbl: Label,
    tone_heading: Label,
    color_heading: Label,
    slider_labels: Vec<Label>,
    slider_values: Vec<Label>,
    scales: Vec<Scale>,
    memory_btn: Button,
    power_btn: Button,
    status_lbl: Label,
    reset_btn: Button,
    apply_btn: Button,
}

struct PowerWidgets {
    telemetry_lbl: Label,
    dynamic_switch: Switch,
    plan_btns: Vec<ToggleButton>,
    cap_val_lbl: Label,
    cap_scale: Scale,
    status_lbl: Label,
    cancel_btn: Button,
    reset_btn: Button,
    apply_btn: Button,
}

struct MemoryWidgets {
    shared_switch: Switch,
    detail_lbl: Label,
    reserve_val_lbl: Label,
    reserve_scale: Scale,
    apps_btn: Button,
    status_lbl: Label,
    cancel_btn: Button,
    reset_btn: Button,
    apply_btn: Button,
}

const APP_ROW_GAP: i16 = 4;

// The scene has a 2:1 aspect ratio. Reserve 31 logical pixels for the
// calibration ramp and bound the work done per frame while dragging sliders.
fn preview_width(width: i32, height: i32) -> i32 {
    width.min((height - 31) * 2).clamp(96, 908) & !1
}

fn app_page_capacity(height: i32, row_height: i32) -> usize {
    let gap = i32::from(APP_ROW_GAP);
    ((height + gap) / (row_height.max(1) + gap)).clamp(1, 64) as usize
}

struct AppsWidgets {
    cpu_lbl: Label,
    filter_btns: Vec<ToggleButton>,
    search_entry: Entry,
    list_box: WidgetBox,
    list_view: ScrolledWindow,
    row_height: Cell<i32>,
    page_size: Cell<usize>,
    previous: Button,
    next: Button,
    range: Label,
    status_lbl: Label,
}

struct ConfirmWidgets {
    countdown_lbl: Label,
    progress: ProgressBar,
}

enum SubViewState {
    None,
    Power(PowerWidgets),
    Memory(MemoryWidgets),
    Apps(AppsWidgets),
    Confirm(ConfirmWidgets),
    Static,
}

struct Controller {
    app: RefCell<App>,
    scene: RefCell<Vec<u32>>,
    scene_width: Cell<i32>,
    css: CssProvider,
    last_light: Cell<bool>,
    syncing: Cell<bool>,
    preview_pending: Cell<bool>,
    color_dirty: Cell<bool>,
    last_color_edit: RefCell<Option<Instant>>,
    root: ButtonBox,
    main_root: WidgetBox,
    main: MainWidgets,
    sub_host: WidgetBox,
    sub_child: Cell<Option<WidgetBoxChildId>>,
    sub_state: RefCell<SubViewState>,
    standalone_exit: RefCell<Option<Box<dyn Fn()>>>,
}

impl Controller {
    fn new(
        app: App,
        css: CssProvider,
        standalone_exit: Option<Box<dyn Fn()>>,
    ) -> Rc<Self> {
        let scene = landscape::draw(454, 227);
        let root = css_container("slate-root");
        set_hexpand(&root.widget(), true);
        set_vexpand(&root.widget(), true);

        let root_inner = vbox(0);
        set_hexpand(&root_inner.widget(), true);
        set_vexpand(&root_inner.widget(), true);

        let (main_root, main) = build_main_view(&app);
        let _ = OwnedWidget::new(main_root.clone()).show_all();
        let _ = main_root.widget().set_no_show_all(true);

        let sub_host = vbox(0);
        set_hexpand(&sub_host.widget(), true);
        set_vexpand(&sub_host.widget(), true);
        let _ = sub_host.widget().set_no_show_all(true);

        let _ = root_inner.pack_start(OwnedWidget::new(main_root.clone()), true, true, 0);
        let _ = root_inner.pack_start(OwnedWidget::new(sub_host.clone()), true, true, 0);
        let _ = root.add(OwnedWidget::new(root_inner));

        let last_light = Cell::new(app.ui.light);
        let ctrl = Rc::new(Self {
            app: RefCell::new(app),
            scene: RefCell::new(scene),
            scene_width: Cell::new(454),
            css,
            last_light,
            syncing: Cell::new(false),
            preview_pending: Cell::new(false),
            color_dirty: Cell::new(false),
            last_color_edit: RefCell::new(None),
            root,
            main_root,
            main,
            sub_host,
            sub_child: Cell::new(None),
            sub_state: RefCell::new(SubViewState::None),
            standalone_exit: RefCell::new(standalone_exit),
        });

        wire_main_signals(&ctrl);
        ctrl.sync_all();
        ctrl
    }

    fn set_sub_content(&self, content: Option<OwnedWidget>) {
        if let Some(old) = self.sub_child.take() {
            let _ = self.sub_host.remove(old);
        }
        if let Some(child) = content {
            let _ = child.show_all();
            if let Ok(id) = self.sub_host.pack_start(child, true, true, 0) {
                self.sub_child.set(Some(id));
            }
        }
    }

    fn apply_theme_if_needed(&self) {
        let light = self.app.borrow().ui.light;
        if self.last_light.replace(light) != light {
            let _ = self.css.load_from_data(&theme_css(light), CSS_PRIORITY);
        }
    }

    fn mark_color_dirty(&self) {
        self.color_dirty.set(true);
        *self.last_color_edit.borrow_mut() = Some(Instant::now());
    }

    fn flush_colors_if_due(&self, force: bool) {
        if !self.color_dirty.get() {
            return;
        }
        let due = force
            || self
                .last_color_edit
                .borrow()
                .is_some_and(|t| t.elapsed().as_millis() >= 60);
        if due {
            self.color_dirty.set(false);
            self.app.borrow_mut().flush_colors();
            self.sync_status();
        }
    }

    fn sync_status(&self) {
        let app = self.app.borrow();
        let (text, is_warn) = status_text(&app);
        let _ = self.main.status_lbl.set_text(&text);
        set_class(self.main.status_lbl.widget(), "warning", is_warn);
        set_class(self.main.status_lbl.widget(), "note", !is_warn && !text.is_empty());
    }

    // Coalesce a burst of pointer events into one preview at the next frame.
    // The numeric feedback and slider itself still update on each change.
    fn queue_preview(self: &Rc<Self>) {
        if self.preview_pending.replace(true) {
            return;
        }
        let controller = Rc::downgrade(self);
        let result = self.main.preview_img.widget().add_tick_callback(move |_| {
            if let Some(ctrl) = controller.upgrade() {
                ctrl.preview_pending.set(false);
                if ctrl.app.borrow().dialog == Dialog::Main {
                    ctrl.sync_preview();
                }
            }
            false
        });
        if result.is_err() {
            self.preview_pending.set(false);
            self.sync_preview();
        }
    }

    fn resize_main(&self) {
        let compact = self.root.widget().allocation().height < 600;
        let spacing = if compact { 6 } else { 14 };
        if self.main_root.spacing() != spacing {
            let _ = self.main_root.set_spacing(spacing);
            let _ = self.main.right_card.set_spacing(if compact { 2 } else { 8 });
            for scale in &self.main.scales {
                set_class(&scale.widget(), "compact", compact);
            }
        }
        let slot = self.main.preview_slot.widget().allocation();
        if slot.width < 100 || slot.height < 80 {
            return;
        }
        let width = preview_width(slot.width, slot.height);
        if self.scene_width.replace(width) != width {
            *self.scene.borrow_mut() = landscape::draw(width, width / 2);
            self.sync_preview();
        }
    }

    fn sync_preview(&self) {
        let app = self.app.borrow();
        let surf = surfaces::preview_surface(&self.scene.borrow(), self.scene_width.get(), &app);
        let _ = self.main.preview_img.set_from_surface(surf, RgbProfile::Srgb);
    }

    fn sync_all(self: &Rc<Self>) {
        self.apply_theme_if_needed();
        let dialog = self.app.borrow().dialog;
        let standalone = self.app.borrow().standalone;

        if standalone && dialog == Dialog::Main {
            if let Some(exit) = self.standalone_exit.borrow().as_ref() {
                exit();
            }
            return;
        }

        if dialog == Dialog::Main {
            *self.sub_state.borrow_mut() = SubViewState::None;
            self.set_sub_content(None);
            let _ = self.sub_host.widget().set_visible(false);
            self.sync_main();
            let _ = self.main_root.widget().set_visible(true);
        } else {
            let _ = self.main_root.widget().set_visible(false);
            self.sync_sub(dialog);
            let _ = self.sub_host.widget().set_visible(true);
        }
        // Invalidate both the removed and newly exposed page, even if the
        // pointer stays on the button and no further input arrives.
        let _ = self.root.widget().queue_draw();
    }

    fn sync_main(&self) {
        self.syncing.set(true);
        let app = self.app.borrow();
        let c = app.ui.colors();
        let t = |s: &'static str| app.ui.tr(s);

        let _ = self.main.subtitle.set_text(t("Display color"));
        let _ = self.main.project_btn.set_label(t("Project"));
        let _ = self
            .main
            .theme_img
            .set_from_surface(surfaces::theme_icon(app.ui.light, c.text), RgbProfile::Srgb);
        let tip = if app.ui.light {
            t("Switch to dark theme")
        } else {
            t("Switch to light theme")
        };
        let _ = self.main.theme_btn.widget().set_tooltip_text(Some(tip));

        let lang_img = ui::flag_image(app.ui.lang);
        if let Some(px) = lang_img.pixels() {
            let _ = self.main.lang_flag.set_from_pixels(Some(px));
        }
        let _ = self.main.lang_code.set_text(LANGS[app.ui.lang].0);
        for (i, (btn, check)) in self.main.lang_rows.iter().enumerate() {
            let active = i == app.ui.lang;
            set_class(btn.widget(), "selected", active);
            let _ = check.set_text(if active { "✓" } else { "" });
        }

        let (dname, ddetail) = match app.display() {
            Some(d) => {
                let detail = if !d.reason.is_empty() {
                    app.ui.tr(&d.reason).to_string()
                } else if d.details.is_empty() {
                    t("Ready").to_string()
                } else {
                    d.details.clone()
                };
                (short(&d.name, 26), short(&detail, 32))
            }
            None => (
                t("No display").to_string(),
                t("Select to refresh").to_string(),
            ),
        };
        let _ = self.main.display_name.set_text(&dname);
        let _ = self.main.display_detail.set_text(&ddetail);

        let _ = self.main.preview_heading.set_text(t("Preview"));
        let _ = self.main.compare_btn.set_label(t("Compare"));
        let _ = self.main.compare_btn.set_active(app.compare);
        set_class(self.main.compare_btn.widget(), "selected", app.compare);
        let _ = self.main.split_row.widget().set_visible(app.compare);
        let _ = self.main.split_current_lbl.set_text(t("Current"));
        let _ = self.main.split_preview_lbl.set_text(t("Preview"));
        let _ = self.main.split_scale.set_value(app.split as f64);

        let _ = self.main.preset_lbl.set_text(t("Preset"));
        let _ = self
            .main
            .preset_name_lbl
            .set_text(&short(app.profile_label(), 22));
        let _ = self.main.save_btn.set_label(t("Save"));
        let _ = self.main.icc_lbl.set_text(t("Monitor ICC"));
        let icc_text = app
            .icc
            .get(app.icc_index)
            .map(|(_, title)| short(title, 30))
            .unwrap_or_else(|| t("None").to_string());
        let _ = self.main.icc_name_lbl.set_text(&icc_text);
        let _ = self.main.icc_btn.widget().set_sensitive(!app.icc.is_empty());

        let _ = self.main.tone_heading.set_text(t("Tone"));
        let _ = self.main.color_heading.set_text(t("Color balance"));
        let ready = app.display().is_some_and(|d| d.reason.is_empty());
        for i in 0..6 {
            let _ = self.main.slider_labels[i].set_text(t(LABELS[i]));
            let _ = self.main.slider_values[i].set_text(&format_slider_value(i, app.values[i]));
            let _ = self.main.scales[i].set_value(app.values[i] as f64);
            let _ = self.main.scales[i].widget().set_sensitive(ready);
        }

        let _ = self.main.memory_btn.set_label(t("Memory"));
        let _ = self.main.memory_btn.widget().set_tooltip_text(Some(&format!("{} (Ctrl+M)", t("Memory"))));
        let _ = self.main.power_btn.set_label(t("Power"));
        let _ = self.main.reset_btn.set_label(t("Reset to defaults"));
        let _ = self.main.apply_btn.set_label(t("Apply changes"));
        let _ = self.main.reset_btn.widget().set_sensitive(ready);
        let _ = self.main.apply_btn.widget().set_sensitive(ready);

        let (text, is_warn) = status_text(&app);
        let _ = self.main.status_lbl.set_text(&text);
        set_class(self.main.status_lbl.widget(), "warning", is_warn);
        set_class(self.main.status_lbl.widget(), "note", !is_warn && !text.is_empty());

        let surf = surfaces::preview_surface(&self.scene.borrow(), self.scene_width.get(), &app);
        let _ = self.main.preview_img.set_from_surface(surf, RgbProfile::Srgb);

        self.syncing.set(false);
    }

    fn sync_sub(self: &Rc<Self>, dialog: Dialog) {
        // Update persistent sub-views in-place when we are already showing them
        // so dragging a Scale or typing in Entry never loses focus!
        match dialog {
            Dialog::Power => {
                let already = matches!(*self.sub_state.borrow(), SubViewState::Power(_));
                if !already {
                    let (root, widgets) = build_power_view(self);
                    *self.sub_state.borrow_mut() = SubViewState::Power(widgets);
                    self.set_sub_content(Some(OwnedWidget::new(root)));
                }
                self.update_power_view();
            }
            Dialog::Memory => {
                let already = matches!(*self.sub_state.borrow(), SubViewState::Memory(_));
                if !already {
                    let (root, widgets) = build_memory_view(self);
                    *self.sub_state.borrow_mut() = SubViewState::Memory(widgets);
                    self.set_sub_content(Some(OwnedWidget::new(root)));
                }
                self.update_memory_view();
            }
            Dialog::Apps => {
                let already = matches!(*self.sub_state.borrow(), SubViewState::Apps(_));
                if !already {
                    let (root, widgets) = build_apps_view(self);
                    *self.sub_state.borrow_mut() = SubViewState::Apps(widgets);
                    self.set_sub_content(Some(OwnedWidget::new(root)));
                }
                self.update_apps_view();
            }
            Dialog::ProjectConfirm(_, _) | Dialog::MonitorConfirm(_, _) => {
                let already = matches!(*self.sub_state.borrow(), SubViewState::Confirm(_));
                if !already {
                    let (root, widgets) = build_confirm_view(self);
                    *self.sub_state.borrow_mut() = SubViewState::Confirm(widgets);
                    self.set_sub_content(Some(OwnedWidget::new(root)));
                }
                self.update_confirm_view();
            }
            _ => {
                let root = match dialog {
                    Dialog::Gpus(idx) => build_gpus_view(self, idx),
                    Dialog::Project => build_project_view(self),
                    Dialog::Displays => build_displays_view(self),
                    Dialog::Profiles => build_profiles_view(self),
                    Dialog::Icc => build_icc_view(self),
                    Dialog::Save => build_save_view(self),
                    Dialog::Delete(idx) => build_delete_view(self, idx),
                    Dialog::Languages => build_languages_view(self),
                    _ => vbox(0),
                };
                *self.sub_state.borrow_mut() = SubViewState::Static;
                self.set_sub_content(Some(OwnedWidget::new(root)));
            }
        }
    }

    fn update_power_view(&self) {
        self.syncing.set(true);
        if let SubViewState::Power(w) = &*self.sub_state.borrow() {
            let app = self.app.borrow();
            let pw = &app.power;
            let busy = pw.pending.is_some();
            let enabled = pw.supported && !busy;
            let telemetry = if pw.supported {
                format!("{} W   ·   {} °C   ·   {} RPM", pw.power_w, pw.temp_c, pw.fan_rpm)
            } else {
                app.ui.tr("Power controls unavailable").to_string()
            };
            let _ = w.telemetry_lbl.set_text(&telemetry);
            let _ = w.dynamic_switch.set_active(pw.dynamic);
            let _ = w.dynamic_switch.widget().set_sensitive(enabled);
            for (i, btn) in w.plan_btns.iter().enumerate() {
                let active = pw.plan == i;
                let _ = btn.set_active(active);
                set_class(btn.widget(), "selected", active);
                let _ = btn.widget().set_sensitive(enabled);
            }
            let _ = w.cap_val_lbl.set_text(&format!("{} W", pw.cap_w));
            let _ = w.cap_scale.set_value(pw.cap_w as f64);
            let _ = w.cap_scale.widget().set_sensitive(enabled);
            let (st, is_warn) = if busy {
                (app.ui.tr("Applying power settings…").to_string(), false)
            } else {
                status_text(&app)
            };
            let _ = w.status_lbl.set_text(&st);
            set_class(w.status_lbl.widget(), "warning", is_warn);
            set_class(w.status_lbl.widget(), "note", !is_warn && !st.is_empty());
            let _ = w.cancel_btn.widget().set_sensitive(!busy);
            let _ = w.reset_btn.widget().set_sensitive(enabled);
            let _ = w.apply_btn.widget().set_sensitive(enabled);
        }
        self.syncing.set(false);
    }

    fn update_memory_view(&self) {
        self.syncing.set(true);
        if let SubViewState::Memory(w) = &*self.sub_state.borrow() {
            let app = self.app.borrow();
            let m = &app.memory;
            let t = |s: &'static str| app.ui.tr(s);
            let busy = m.pending.is_some();
            let _ = w.shared_switch.set_active(m.shared);
            let _ = w.shared_switch.widget().set_sensitive(m.available && !busy);
            let detail = if m.loading() {
                "…".to_string()
            } else if !m.supported {
                t("Memory controls unavailable").to_string()
            } else if !m.available {
                t("Integrated GPU unavailable. Check the BIOS setting.").to_string()
            } else if m.shared {
                format!(
                    "{} ({})",
                    t("Coordinated with integrated GPU"),
                    if m.integrated_card.is_empty() {
                        "iGPU"
                    } else {
                        &m.integrated_card
                    }
                )
            } else {
                t("Reserved on external GPU only").to_string()
            };
            let _ = w.detail_lbl.set_text(&detail);
            let reserve = if m.supported { format_reserve_gb(m.steps) } else { "—".into() };
            let _ = w.reserve_val_lbl.set_text(&reserve);
            let _ = w.reserve_scale.set_value(m.steps as f64);
            let _ = w.reserve_scale.widget().set_sensitive(m.supported && !busy);
            let _ = w.apps_btn.widget().set_sensitive(!busy);
            let (st, is_warn) = if busy {
                (t("Applying memory settings…").to_string(), false)
            } else {
                status_text(&app)
            };
            let _ = w.status_lbl.set_text(&st);
            set_class(w.status_lbl.widget(), "warning", is_warn);
            set_class(w.status_lbl.widget(), "note", !is_warn && !st.is_empty());
            let _ = w.cancel_btn.widget().set_sensitive(!busy);
            let _ = w.reset_btn.widget().set_sensitive(m.supported && !busy);
            let _ = w.apply_btn.widget().set_sensitive(m.supported && !busy);
        }
        self.syncing.set(false);
    }

    fn apps_page_size(&self) -> usize {
        let state = self.sub_state.borrow();
        let SubViewState::Apps(w) = &*state else { return 1 };
        let height = w.list_view.widget().allocation().height;
        if height <= 1 {
            return w.page_size.get();
        }
        app_page_capacity(height, w.row_height.get())
    }

    fn turn_apps_page(self: &Rc<Self>, forward: bool) {
        let enabled = match &*self.sub_state.borrow() {
            SubViewState::Apps(w) => {
                let button = if forward { &w.next } else { &w.previous };
                button.widget().is_sensitive()
            }
            _ => false,
        };
        if enabled {
            self.app.borrow_mut().activate(if forward { Action::Next } else { Action::Previous });
            self.update_apps_view();
        }
    }

    fn update_apps_view(self: &Rc<Self>) {
        // A native row owns several widgets. Bound the work done on each search or filter.
        let per_page = self.apps_page_size();
        self.syncing.set(true);
        let list_box_opt = if let SubViewState::Apps(w) = &*self.sub_state.borrow() {
            let mut app = self.app.borrow_mut();
            let previous_size = w.page_size.replace(per_page);
            app.page = (app.page * previous_size) / per_page;
            let count = app.memory.rows(Dialog::Apps).len();
            app.page = app.page.min(count.saturating_sub(1) / per_page);
            let start = app.page * per_page;
            let end = (start + per_page).min(count);
            let _ = w.previous.widget().set_sensitive(start > 0);
            let _ = w.next.widget().set_sensitive(end < count);
            let range = if count == 0 {
                String::new()
            } else {
                format!("{}–{} / {}", start + 1, end, count)
            };
            let _ = w.range.set_text(&range);
            let filter = app.memory.filter;
            for (i, btn) in w.filter_btns.iter().enumerate() {
                let active = filter == i;
                let _ = btn.set_active(active);
                set_class(btn.widget(), "selected", active);
            }
            let current_text = app.memory.search.0.text();
            if w.search_entry.get_text().as_deref() != Ok(current_text.as_str()) {
                let _ = w.search_entry.set_text(&current_text);
            }
            let core_count = app.memory.core_count();
            let thread_count = app.memory.thread_count();
            let cpu_text = if core_count == 0 {
                String::new()
            } else if thread_count > core_count {
                app.ui
                    .tr("{} CPU cores detected ({} threads)")
                    .replacen("{}", &core_count.to_string(), 1)
                    .replacen("{}", &thread_count.to_string(), 1)
            } else {
                app.ui
                    .tr("{} CPU cores detected")
                    .replacen("{}", &core_count.to_string(), 1)
            };
            let _ = w.cpu_lbl.set_text(&cpu_text);
            let _ = w.cpu_lbl.widget().set_visible(!cpu_text.is_empty());
            let (st, is_warn) = status_text(&app);
            let _ = w.status_lbl.set_text(&st);
            set_class(w.status_lbl.widget(), "warning", is_warn);
            set_class(w.status_lbl.widget(), "note", !is_warn && !st.is_empty());
            Some((w.list_box.clone(), start))
        } else {
            None
        };
        self.syncing.set(false);

        if let Some((lb, start)) = list_box_opt {
            for row in lb.snapshot().children {
                let _ = lb.remove(row.id);
            }
            let row_data: Vec<(String, String, String, bool)> = {
                let app = self.app.borrow();
                let t = |s: &'static str| app.ui.tr(s);
                let gpus = app.memory.list["gpus"].as_array();
                app.memory
                    .rows(Dialog::Apps)
                    .into_iter()
                    .skip(start)
                    .take(per_page)
                    .map(|item| {
                        let name = memory::field(item, "name").to_string();
                        let id = memory::field(item, "id").to_string();
                        let gpu_id = memory::field(item, "gpu");
                        let power_id = memory::field(item, "power");
                        let cores = memory::cores_of(item);
                        let running = item["running"] == true;
                        let mut parts = Vec::new();
                        if !gpu_id.is_empty() {
                            let glabel = if gpu_id == "auto" {
                                t("Coordinated (Auto-offload)").to_string()
                            } else {
                                gpus.and_then(|arr| {
                                    arr.iter()
                                        .find(|g| memory::field(g, "id") == gpu_id)
                                        .map(|g| memory::field(g, "name").to_string())
                                })
                                .unwrap_or_else(|| gpu_id.to_string())
                            };
                            parts.push(glabel);
                        }
                        if !power_id.is_empty() {
                            let plabel = APP_POWER_PLANS
                                .iter()
                                .find(|(pid, _)| *pid == power_id)
                                .map(|(_, l)| t(l).to_string())
                                .unwrap_or_else(|| power_id.to_string());
                            parts.push(plabel);
                        }
                        if !cores.is_empty() {
                            let prefix = if cores.len() == 1 { t("Core") } else { t("Cores") };
                            parts.push(format!("{prefix} {}", memory::format_cores(&cores)));
                        }
                        let badge = if parts.is_empty() {
                            if running {
                                t("Running").to_string()
                            } else {
                                String::new()
                            }
                        } else {
                            parts.join("  ·  ")
                        };
                        let has_assignment =
                            !gpu_id.is_empty() || !power_id.is_empty() || !cores.is_empty();
                        (name, id, badge, has_assignment)
                    })
                    .collect()
            };

            let fill_page = per_page > 1 && row_data.len() == per_page;
            let row_data_empty = row_data.is_empty();
            if row_data_empty {
                let empty_msg = self.app.borrow().ui.tr("No applications found").to_string();
                let l = label(&empty_msg, Some("muted"), 0.5);
                set_margins(l.widget(), 12, 12, 24, 24);
                let _ = lb.add(OwnedWidget::new(l));
            } else {
                for (i, (name, id, badge, assigned)) in row_data.into_iter().enumerate() {
                    let i = start + i;
                    let row = hbox(8);
                    set_hexpand(&row.widget(), true);

                    let choose_btn = Button::new_empty();
                    add_class(choose_btn.widget(), "card-btn");
                    let _ = choose_btn.set_alignment(0.0, 0.5);
                    set_hexpand(choose_btn.widget(), true);
                    let inner = hbox(10);
                    set_hexpand(&inner.widget(), true);
                    let left = vbox(2);
                    set_hexpand(&left.widget(), true);
                    let title_lbl = ellipsized_label(&short(&name, 42), Some("section"), 0.0);
                    let id_lbl = ellipsized_label(&short(&id, 52), Some("muted"), 0.0);
                    let _ = left.add(OwnedWidget::new(title_lbl));
                    let _ = left.add(OwnedWidget::new(id_lbl));
                    set_align(&inner.widget(), WidgetAlignment::Fill, WidgetAlignment::Center);
                    let _ = inner.pack_start(OwnedWidget::new(left), true, true, 0);
                    if !badge.is_empty() {
                        let b_lbl = ellipsized_label(&badge, Some("badge"), 1.0);
                        set_align(b_lbl.widget(), WidgetAlignment::End, WidgetAlignment::Center);
                        let _ = inner.pack_end(OwnedWidget::new(b_lbl), false, false, 0);
                    }
                    let _ = choose_btn.set_child(Some(&OwnedWidget::new(inner)));
                    let ctrl = Rc::clone(self);
                    let _ = choose_btn.connect_clicked(move |_| {
                        ctrl.app.borrow_mut().activate(Action::Choose(i));
                        ctrl.sync_all();
                    });
                    let _ = row.pack_start(OwnedWidget::new(choose_btn), true, true, 0);

                    if assigned {
                        let rm_lbl = self.app.borrow().ui.tr("Clear").to_string();
                        let rm_btn = Button::new_with_label(&rm_lbl);
                        add_class(rm_btn.widget(), "destructive");
                        set_align(rm_btn.widget(), WidgetAlignment::End, WidgetAlignment::Center);
                        let ctrl = Rc::clone(self);
                        let _ = rm_btn.connect_clicked(move |_| {
                            ctrl.app.borrow_mut().activate(Action::Remove(i));
                            ctrl.sync_all();
                        });
                        let _ = row.pack_end(OwnedWidget::new(rm_btn), false, false, 0);
                    }

                    let _ = lb.pack_start(OwnedWidget::new(row), fill_page, true, 0);
                }
            }
            let _ = OwnedWidget::new(lb.clone()).show_all();
            if let SubViewState::Apps(w) = &*self.sub_state.borrow() {
                // Measure the styled row, independently of any distributed space.
                if let Some(size) = lb.snapshot().children.first()
                    .filter(|_| !row_data_empty)
                    .and_then(|row| row.widget.get_preferred_height().ok())
                    .filter(|size| size.natural > 1)
                {
                    w.row_height.set(size.natural);
                }
            }
        }
    }

    fn update_confirm_view(&self) {
        if let SubViewState::Confirm(w) = &*self.sub_state.borrow() {
            let app = self.app.borrow();
            let rem = app.remaining().unwrap_or(0);
            let msg = app
                .ui
                .tr("Reverting in {} s")
                .replace("{}", &rem.to_string());
            let _ = w.countdown_lbl.set_text(&msg);
            let frac = (rem as f64 / project::CONFIRM_SECONDS as f64).clamp(0.0, 1.0);
            let _ = w.progress.set_fraction(frac);
        }
    }

    fn handle_key(self: &Rc<Self>, keyval: u32, state: u32) -> bool {
        if matches!(keyval, 0xff55 | 0xff56) && self.app.borrow().dialog == Dialog::Apps {
            self.turn_apps_page(keyval == 0xff56);
            return true;
        }
        let ctrl_mod = (state & 4) != 0;
        if ctrl_mod && matches!(keyval, 0x6d | 0x4d) && self.app.borrow().dialog == Dialog::Main {
            self.app.borrow_mut().activate(Action::Memory);
            self.sync_all();
            return true;
        }
        if ctrl_mod && matches!(keyval, 0x71 | 0x51 | 0x77 | 0x57) {
            // Ctrl+Q / Ctrl+W
            self.app.borrow_mut().rollback_live();
            if let Some(exit) = self.standalone_exit.borrow().as_ref() {
                exit();
            }
            return true;
        }
        if keyval == 0xff1b {
            // Escape
            let dialog = self.app.borrow().dialog;
            if dialog == Dialog::Main {
                self.app.borrow_mut().rollback_live();
                self.app.borrow_mut().set_compare(false);
                self.sync_all();
            } else {
                self.app.borrow_mut().activate(Action::Cancel);
                self.sync_all();
            }
            return true;
        }
        false
    }
}

fn status_text(app: &App) -> (String, bool) {
    if !app.warning.is_empty() {
        (app.ui.tr(&app.warning).to_string(), true)
    } else if !app.note.is_empty() {
        (app.ui.tr(&app.note).to_string(), false)
    } else {
        (String::new(), false)
    }
}

fn build_main_view(app: &App) -> (WidgetBox, MainWidgets) {
    let root = vbox(14);
    set_margins(&root.widget(), 20, 20, 16, 16);
    set_hexpand(&root.widget(), true);
    set_vexpand(&root.widget(), true);

    // ── Header ───────────────────────────────────────────────────────────
    let header = hbox(10);
    set_hexpand(&header.widget(), true);

    let brand_img = Image::new_from_surface(surfaces::brand_icon(), RgbProfile::Srgb);
    let brand_lbl = label("Slate", Some("brand"), 0.0);
    let header_sep = Separator::new(BoxOrientation::Vertical);
    set_margins(&header_sep.widget(), 2, 2, 4, 4);
    let subtitle = label(app.ui.tr("Display color"), Some("subtitle"), 0.0);

    let project_btn = Button::new_with_label(app.ui.tr("Project"));
    add_class(project_btn.widget(), "header-btn");
    set_align(project_btn.widget(), WidgetAlignment::Center, WidgetAlignment::Center);

    let theme_btn = Button::new_empty();
    add_class(theme_btn.widget(), "icon-btn");
    set_align(theme_btn.widget(), WidgetAlignment::Center, WidgetAlignment::Center);
    let theme_img = Image::new_from_surface(
        surfaces::theme_icon(app.ui.light, app.ui.colors().text),
        RgbProfile::Srgb,
    );
    let _ = theme_btn.set_child(Some(&OwnedWidget::new(theme_img.clone())));

    // Native MenuButton + Popover for Language selection
    let lang_btn = MenuButton::new();
    add_class(&lang_btn.widget(), "header-btn");
    set_align(&lang_btn.widget(), WidgetAlignment::Center, WidgetAlignment::Center);
    let _ = lang_btn.set_direction(MenuButtonDirection::Down);
    let lang_inner = hbox(6);
    let lang_flag = ui::flag_image(app.ui.lang);
    let lang_code = label(LANGS[app.ui.lang].0, None, 0.0);
    let _ = lang_inner.add(OwnedWidget::new(lang_flag.clone()));
    let _ = lang_inner.add(OwnedWidget::new(lang_code.clone()));
    let _ = lang_btn.set_child(Some(&OwnedWidget::new(lang_inner)));

    let lang_popover = Popover::new(Some(&lang_btn.widget())).expect("lang popover");
    let _ = lang_popover.set_position(PopoverPosition::Bottom);
    let pop_box = vbox(4);
    let mut lang_rows = Vec::with_capacity(LANGS.len());
    for (i, (_, native_name)) in LANGS.iter().enumerate() {
        let b = Button::new_empty();
        add_class(b.widget(), "flat");
        let row = hbox(8);
        let fl = ui::flag_image(i);
        let nm = label(native_name, None, 0.0);
        set_hexpand(nm.widget(), true);
        let ck = label(if i == app.ui.lang { "✓" } else { "" }, Some("badge"), 1.0);
        let _ = row.add(OwnedWidget::new(fl));
        let _ = row.pack_start(OwnedWidget::new(nm), true, true, 0);
        let _ = row.pack_end(OwnedWidget::new(ck.clone()), false, false, 0);
        let _ = b.set_child(Some(&OwnedWidget::new(row)));
        let _ = pop_box.add(OwnedWidget::new(b.clone()));
        lang_rows.push((b, ck));
    }
    let _ = lang_popover.set_child(Some(&OwnedWidget::new(pop_box)));
    let _ = lang_btn.set_popover(Some(&lang_popover));

    // Active display selector button
    let display_btn = Button::new_empty();
    add_class(display_btn.widget(), "display-btn");
    let _ = display_btn.set_alignment(0.0, 0.5);
    set_hexpand(display_btn.widget(), false);
    set_align(display_btn.widget(), WidgetAlignment::End, WidgetAlignment::Center);
    let disp_inner = hbox(8);
    let disp_text = vbox(0);
    let display_name = ellipsized_label("Display", Some("section"), 0.0);
    let display_detail = ellipsized_label("", Some("muted"), 0.0);
    let _ = disp_text.add(OwnedWidget::new(display_name.clone()));
    let _ = disp_text.add(OwnedWidget::new(display_detail.clone()));
    let disp_chev = label("▾", Some("muted"), 1.0);
    let _ = disp_inner.add(OwnedWidget::new(disp_text));
    let _ = disp_inner.add(OwnedWidget::new(disp_chev));
    let _ = display_btn.set_child(Some(&OwnedWidget::new(disp_inner)));

    let _ = header.add(OwnedWidget::new(brand_img));
    let _ = header.add(OwnedWidget::new(brand_lbl));
    let _ = header.add(OwnedWidget::new(header_sep));
    let _ = header.add(OwnedWidget::new(subtitle.clone()));
    let _ = header.pack_start(OwnedWidget::new(spacer()), true, true, 0);
    let _ = header.pack_end(OwnedWidget::new(display_btn.clone()), false, false, 0);
    let _ = header.pack_end(OwnedWidget::new(lang_btn.clone()), false, false, 0);
    let _ = header.pack_end(OwnedWidget::new(theme_btn.clone()), false, false, 0);
    let _ = header.pack_end(OwnedWidget::new(project_btn.clone()), false, false, 0);

    let top_sep = Separator::new(BoxOrientation::Horizontal);

    // ── Body (2-column) ──────────────────────────────────────────────────
    let body = hbox(16);
    set_hexpand(&body.widget(), true);
    set_vexpand(&body.widget(), true);

    // Left column: Preview card + Preset/ICC card
    let left_col = vbox(14);
    set_vexpand(&left_col.widget(), true);

    let (preview_frame, preview_card) = card_box(10);
    let preview_top = hbox(8);
    let preview_heading = label(app.ui.tr("Preview"), Some("section"), 0.0);
    let compare_btn = ToggleButton::new_with_label(app.ui.tr("Compare"));
    add_class(compare_btn.widget(), "pill");
    let _ = preview_top.pack_start(OwnedWidget::new(preview_heading.clone()), true, true, 0);
    let _ = preview_top.pack_end(OwnedWidget::new(compare_btn.clone()), false, false, 0);

    let preview_img = Image::new();
    let preview_slot = content_view(96, ScrolledWindowPolicy::External);
    let _ = preview_slot.set_policies(ScrolledWindowPolicies {
        horizontal: ScrolledWindowPolicy::External,
        vertical: ScrolledWindowPolicy::External,
    });
    let _ = preview_slot.set_min_content_width(330);
    let _ = preview_slot.set_child(Some(OwnedWidget::new(preview_img.clone())));
    set_align(&preview_img.widget(), WidgetAlignment::Center, WidgetAlignment::Center);

    let split_row = hbox(8);
    let split_current_lbl = label(app.ui.tr("Current"), Some("muted"), 0.0);
    let split_scale = Scale::horizontal_with_range(30.0, 424.0, 1.0).expect("split scale");
    let _ = split_scale.set_draw_value(false);
    let _ = split_scale.set_digits(0);
    set_hexpand(&split_scale.widget(), true);
    let split_preview_lbl = label(app.ui.tr("Preview"), Some("muted"), 1.0);
    let _ = split_row.add(OwnedWidget::new(split_current_lbl.clone()));
    let _ = split_row.pack_start(OwnedWidget::new(split_scale.clone()), true, true, 0);
    let _ = split_row.add(OwnedWidget::new(split_preview_lbl.clone()));
    let _ = OwnedWidget::new(split_row.clone()).show_all();
    let _ = split_row.widget().set_no_show_all(true);
    let _ = split_row.widget().set_visible(app.compare);

    let _ = preview_card.add(OwnedWidget::new(preview_top));
    let _ = preview_card.pack_start(OwnedWidget::new(preview_slot.clone()), true, true, 0);
    let _ = preview_card.add(OwnedWidget::new(split_row.clone()));

    // Preset & ICC card (aligned 3-column Grid so Preset and ICC dropdowns share exact width & centerline)
    let (preset_frame, preset_card) = card_box(8);
    let preset_grid = Grid::new();
    let _ = preset_grid.set_row_spacing(8);
    let _ = preset_grid.set_column_spacing(10);
    set_hexpand(&preset_grid.widget(), true);

    let preset_lbl = label(app.ui.tr("Preset"), Some("section"), 0.0);
    set_align(preset_lbl.widget(), WidgetAlignment::Start, WidgetAlignment::Center);

    let preset_btn = Button::new_empty();
    set_hexpand(preset_btn.widget(), true);
    let preset_inner = hbox(8);
    let dots_img = Image::new_from_surface(surfaces::preset_dots(), RgbProfile::Srgb);
    let preset_name_lbl = ellipsized_label(app.profile_label(), None, 0.5);
    let preset_chev = label("▾", Some("muted"), 0.5);
    let _ = preset_inner.add(OwnedWidget::new(dots_img));
    let _ = preset_inner.add(OwnedWidget::new(preset_name_lbl.clone()));
    let _ = preset_inner.add(OwnedWidget::new(preset_chev));
    let _ = preset_btn.set_child(Some(&OwnedWidget::new(preset_inner)));

    let save_btn = Button::new_with_label(app.ui.tr("Save"));

    let icc_lbl = label(app.ui.tr("Monitor ICC"), Some("section"), 0.0);
    set_align(icc_lbl.widget(), WidgetAlignment::Start, WidgetAlignment::Center);

    let icc_btn = Button::new_empty();
    set_hexpand(icc_btn.widget(), true);
    let icc_inner = hbox(8);
    let icc_name_lbl = ellipsized_label("None", None, 0.5);
    let icc_chev = label("▾", Some("muted"), 0.5);
    let _ = icc_inner.add(OwnedWidget::new(icc_name_lbl.clone()));
    let _ = icc_inner.add(OwnedWidget::new(icc_chev));
    let _ = icc_btn.set_child(Some(&OwnedWidget::new(icc_inner)));

    let _ = preset_grid.attach_object(
        OwnedWidget::new(preset_lbl.clone()),
        GridAttachment::new(0, 0, 1, 1).expect("grid"),
    );
    let _ = preset_grid.attach_object(
        OwnedWidget::new(preset_btn.clone()),
        GridAttachment::new(1, 0, 1, 1).expect("grid"),
    );
    let _ = preset_grid.attach_object(
        OwnedWidget::new(save_btn.clone()),
        GridAttachment::new(2, 0, 1, 1).expect("grid"),
    );
    let _ = preset_grid.attach_object(
        OwnedWidget::new(icc_lbl.clone()),
        GridAttachment::new(0, 1, 1, 1).expect("grid"),
    );
    let _ = preset_grid.attach_object(
        OwnedWidget::new(icc_btn.clone()),
        GridAttachment::new(1, 1, 1, 1).expect("grid"),
    );

    let _ = preset_card.add(OwnedWidget::new(preset_grid));

    let _ = left_col.pack_start(OwnedWidget::new(preview_frame), true, true, 0);
    set_vexpand(&preset_frame.widget(), false);
    let _ = left_col.add(OwnedWidget::new(preset_frame));

    // Right column: Tone & Color Balance card with 6 native Scales
    let (right_frame, right_card) = card_box(8);
    set_hexpand(&right_frame.widget(), true);
    set_vexpand(&right_frame.widget(), true);

    let tone_heading = label(app.ui.tr("Tone"), Some("section"), 0.0);
    let color_heading = label(app.ui.tr("Color balance"), Some("section"), 0.0);
    let _ = right_card.add(OwnedWidget::new(tone_heading.clone()));

    let mut slider_labels = Vec::with_capacity(6);
    let mut slider_values = Vec::with_capacity(6);
    let mut scales = Vec::with_capacity(6);
    let chan_classes = [None, None, None, Some("chan-r"), Some("chan-g"), Some("chan-b")];

    for i in 0..6 {
        if i == 3 {
            let mid_sep = Separator::new(BoxOrientation::Horizontal);
            set_margins(&mid_sep.widget(), 0, 0, 6, 6);
            let _ = right_card.add(OwnedWidget::new(mid_sep));
            let _ = right_card.add(OwnedWidget::new(color_heading.clone()));
        }
        let row = vbox(2);
        let top = hbox(8);
        let name_lbl = label(app.ui.tr(LABELS[i]), None, 0.0);
        let val_lbl = label(&format_slider_value(i, app.values[i]), Some("value"), 1.0);
        let _ = top.pack_start(OwnedWidget::new(name_lbl.clone()), true, true, 0);
        let _ = top.pack_end(OwnedWidget::new(val_lbl.clone()), false, false, 0);

        let [lo, hi] = LIMITS[i];
        let scale = Scale::horizontal_with_range(lo as f64, hi as f64, 1.0).expect("color scale");
        let _ = scale.set_draw_value(false);
        let _ = scale.set_digits(0);
        let _ = scale.set_increments(1.0, 10.0);
        let _ = scale.set_value(app.values[i] as f64);
        set_hexpand(&scale.widget(), true);
        if let Some(cls) = chan_classes[i] {
            add_class(&scale.widget(), cls);
        }

        let _ = row.add(OwnedWidget::new(top));
        let _ = row.add(OwnedWidget::new(scale.clone()));
        let _ = right_card.pack_start(OwnedWidget::new(row), true, false, 0);

        slider_labels.push(name_lbl);
        slider_values.push(val_lbl);
        scales.push(scale);
    }

    let _ = body.pack_start(OwnedWidget::new(left_col), true, true, 0);
    let _ = body.pack_start(OwnedWidget::new(right_frame), true, true, 0);

    // ── Footer ───────────────────────────────────────────────────────────
    let footer = hbox(10);
    set_hexpand(&footer.widget(), true);
    let memory_btn = Button::new_with_label(app.ui.tr("Memory"));
    let power_btn = Button::new_with_label(app.ui.tr("Power"));
    let status_lbl = ellipsized_label("", Some("note"), 0.5);
    set_hexpand(status_lbl.widget(), true);
    let reset_btn = Button::new_with_label(app.ui.tr("Reset to defaults"));
    let apply_btn = Button::new_with_label(app.ui.tr("Apply changes"));
    add_class(apply_btn.widget(), "primary");

    let _ = footer.add(OwnedWidget::new(memory_btn.clone()));
    let _ = footer.add(OwnedWidget::new(power_btn.clone()));
    let _ = footer.pack_start(OwnedWidget::new(status_lbl.clone()), true, true, 0);
    let _ = footer.add(OwnedWidget::new(reset_btn.clone()));
    let _ = footer.add(OwnedWidget::new(apply_btn.clone()));

    let _ = root.add(OwnedWidget::new(header));
    let _ = root.add(OwnedWidget::new(top_sep));
    let body_view = content_view(170, ScrolledWindowPolicy::Automatic);
    let _ = body_view.set_overlay_scrolling(false);
    let _ = body_view.set_child(Some(OwnedWidget::new(body)));
    let _ = root.pack_start(OwnedWidget::new(body_view), true, true, 0);
    let _ = root.add(OwnedWidget::new(footer));

    let widgets = MainWidgets {
        subtitle,
        project_btn,
        theme_btn,
        theme_img,
        lang_flag,
        lang_code,
        lang_popover,
        lang_rows,
        display_btn,
        display_name,
        display_detail,
        preview_heading,
        compare_btn,
        preview_img,
        preview_slot,
        right_card,
        split_row,
        split_current_lbl,
        split_scale,
        split_preview_lbl,
        preset_lbl,
        preset_btn,
        preset_name_lbl,
        save_btn,
        icc_lbl,
        icc_btn,
        icc_name_lbl,
        tone_heading,
        color_heading,
        slider_labels,
        slider_values,
        scales,
        memory_btn,
        power_btn,
        status_lbl,
        reset_btn,
        apply_btn,
    };
    (root, widgets)
}

fn wire_main_signals(ctrl: &Rc<Controller>) {
    {
        let c = Rc::clone(ctrl);
        let _ = ctrl.main.project_btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Project);
            c.sync_all();
        });
    }
    {
        let c = Rc::clone(ctrl);
        let _ = ctrl.main.theme_btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Theme);
            c.sync_all();
        });
    }
    for (i, (btn, _)) in ctrl.main.lang_rows.iter().enumerate() {
        let c = Rc::clone(ctrl);
        let pop = ctrl.main.lang_popover.clone();
        let _ = btn.connect_clicked(move |_| {
            let _ = pop.popdown();
            c.app.borrow_mut().select_language(i);
            c.sync_all();
        });
    }
    {
        let c = Rc::clone(ctrl);
        let _ = ctrl.main.display_btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Display);
            c.sync_all();
        });
    }
    {
        let c = Rc::clone(ctrl);
        let _ = ctrl.main.compare_btn.connect_toggled(move |active| {
            if c.syncing.get() {
                return;
            }
            let on = active.current;
            c.app.borrow_mut().set_compare(on);
            set_class(c.main.compare_btn.widget(), "selected", on);
            let _ = c.main.split_row.widget().set_visible(on);
            c.sync_preview();
        });
    }
    {
        let c = Rc::clone(ctrl);
        let _ = ctrl.main.split_scale.connect_value_changed(move |val| {
            if c.syncing.get() {
                return;
            }
            c.app.borrow_mut().set_split(val.round() as i32);
            c.queue_preview();
        });
    }
    {
        let c = Rc::clone(ctrl);
        let _ = ctrl.main.preset_btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Profiles);
            c.sync_all();
        });
    }
    {
        let c = Rc::clone(ctrl);
        let _ = ctrl.main.save_btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Save);
            c.sync_all();
        });
    }
    {
        let c = Rc::clone(ctrl);
        let _ = ctrl.main.icc_btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Icc);
            c.sync_all();
        });
    }
    for i in 0..6 {
        let c = Rc::clone(ctrl);
        let _ = ctrl.main.scales[i].connect_value_changed(move |val| {
            if c.syncing.get() {
                return;
            }
            let v = val.round() as i32;
            {
                let mut app = c.app.borrow_mut();
                if app.values[i] == v {
                    return;
                }
                app.set_slider(i, v);
                let _ = c.main.slider_values[i].set_text(&format_slider_value(i, app.values[i]));
                let _ = c
                    .main
                    .preset_name_lbl
                    .set_text(&short(app.profile_label(), 22));
            }
            c.queue_preview();
            c.mark_color_dirty();
        });
    }
    {
        let c = Rc::clone(ctrl);
        let _ = ctrl.main.memory_btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Memory);
            c.sync_all();
        });
    }
    {
        let c = Rc::clone(ctrl);
        let _ = ctrl.main.power_btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Power);
            c.sync_all();
        });
    }
    {
        let c = Rc::clone(ctrl);
        let _ = ctrl.main.reset_btn.connect_clicked(move |_| {
            c.color_dirty.set(false);
            c.app.borrow_mut().activate(Action::Reset);
            c.sync_all();
        });
    }
    {
        let c = Rc::clone(ctrl);
        let _ = ctrl.main.apply_btn.connect_clicked(move |_| {
            c.color_dirty.set(false);
            c.app.borrow_mut().activate(Action::Apply);
            c.sync_all();
        });
    }
}

// All settings pages share the resizable toplevel. Keep the controls at
// their natural heights and give spare space to the list or footer gap.
fn page_shell() -> (WidgetBox, WidgetBox) {
    let outer = vbox(0);
    set_hexpand(&outer.widget(), true);
    set_vexpand(&outer.widget(), true);
    set_margins(&outer.widget(), 16, 16, 16, 16);
    let (frame, card) = card_box(14);
    set_hexpand(&frame.widget(), true);
    set_vexpand(&frame.widget(), true);
    let _ = outer.pack_start(OwnedWidget::new(frame), true, true, 0);
    (outer, card)
}

fn build_power_view(ctrl: &Rc<Controller>) -> (WidgetBox, PowerWidgets) {
    let app = ctrl.app.borrow();
    let pw = &app.power;
    let t = |s: &'static str| app.ui.tr(s);

    let (outer, card) = page_shell();

    let head = hbox(10);
    let title = label(t("Power & Cooling"), Some("title"), 0.0);
    let telemetry_lbl = label("", Some("value"), 1.0);
    let _ = head.pack_start(OwnedWidget::new(title), true, true, 0);
    let _ = head.pack_end(OwnedWidget::new(telemetry_lbl.clone()), false, false, 0);
    let _ = card.add(OwnedWidget::new(head));

    // Dynamic power save switch row
    let (dyn_frame, dyn_box) = inner_card_hbox(12);
    let dyn_text = vbox(2);
    let dyn_title = label(t("Dynamic power save"), Some("section"), 0.0);
    let dyn_sub = label(
        t("Scale clocks, voltage and Zero-RPM fans automatically to reduce fan noise."),
        Some("muted"),
        0.0,
    );
    let _ = dyn_sub.set_line_wrap(true);
    let _ = dyn_text.add(OwnedWidget::new(dyn_title));
    let _ = dyn_text.add(OwnedWidget::new(dyn_sub));
    let dynamic_switch = Switch::new();
    set_align(&dynamic_switch.widget(), WidgetAlignment::End, WidgetAlignment::Center);
    let _ = dyn_box.pack_start(OwnedWidget::new(dyn_text), true, true, 0);
    let _ = dyn_box.pack_end(OwnedWidget::new(dynamic_switch.clone()), false, false, 0);
    let _ = card.add(OwnedWidget::new(dyn_frame));

    {
        let c = Rc::clone(ctrl);
        let _ = dynamic_switch.connect_property_notify(move |n| {
            if n.name != "active" || c.syncing.get() {
                return;
            }
            c.app.borrow_mut().set_dynamic_power(n.value);
            c.update_power_view();
        });
    }

    // 2×2 Grid of native ToggleButton power plan cards
    let plan_heading = label(t("Power plan"), Some("section"), 0.0);
    let _ = card.add(OwnedWidget::new(plan_heading));

    let grid = Grid::new();
    let _ = grid.set_row_spacing(10);
    let _ = grid.set_column_spacing(10);
    grid.set_column_homogeneous(true);
    grid.set_row_homogeneous(true);
    set_hexpand(&grid.widget(), true);

    let mut plan_btns = Vec::with_capacity(PLANS.len());
    for (i, (_, name, summary)) in PLANS.iter().enumerate() {
        let btn = ToggleButton::new_empty();
        add_class(btn.widget(), "card-btn");
        let _ = btn.button().set_alignment(0.0, 0.5);
        set_hexpand(btn.widget(), true);
        let content = vbox(3);
        set_hexpand(&content.widget(), true);
        set_align(&content.widget(), WidgetAlignment::Fill, WidgetAlignment::Center);
        let nl = label(t(name), Some("section"), 0.0);
        let sl = label(t(summary), Some("muted"), 0.0);
        let _ = sl.set_line_wrap(true);
        let _ = content.add(OwnedWidget::new(nl));
        let _ = content.add(OwnedWidget::new(sl));
        let _ = btn.button().set_child(Some(&OwnedWidget::new(content)));

        let c = Rc::clone(ctrl);
        let _ = btn.connect_toggled(move |active| {
            if c.syncing.get() {
                return;
            }
            if active.current {
                c.app.borrow_mut().activate(Action::Choose(i));
            }
            c.update_power_view();
        });

        let col = (i % 2) as i32;
        let row = (i / 2) as i32;
        let att = GridAttachment::new(col, row, 1, 1).expect("grid att");
        let _ = grid.attach_object(OwnedWidget::new(btn.clone()), att);
        plan_btns.push(btn);
    }
    let _ = card.pack_start(OwnedWidget::new(grid), true, true, 0);

    // Power limit native Scale
    let cap_box = vbox(4);
    let cap_top = hbox(8);
    let cap_lbl = label(t("Power limit"), Some("section"), 0.0);
    let cap_val_lbl = label(&format!("{} W", pw.cap_w), Some("value"), 1.0);
    let _ = cap_top.pack_start(OwnedWidget::new(cap_lbl), true, true, 0);
    let _ = cap_top.pack_end(OwnedWidget::new(cap_val_lbl.clone()), false, false, 0);
    let lo = pw.cap_min_w as f64;
    let hi = (pw.cap_max_w.max(pw.cap_min_w + 1)) as f64;
    let cap_scale = Scale::horizontal_with_range(lo, hi, 1.0).expect("cap scale");
    let _ = cap_scale.set_draw_value(false);
    let _ = cap_scale.set_digits(0);
    let _ = cap_scale.set_increments(1.0, 10.0);
    set_hexpand(&cap_scale.widget(), true);
    let _ = cap_box.add(OwnedWidget::new(cap_top));
    let _ = cap_box.add(OwnedWidget::new(cap_scale.clone()));
    let _ = card.add(OwnedWidget::new(cap_box));

    {
        let c = Rc::clone(ctrl);
        let _ = cap_scale.connect_value_changed(move |val| {
            if c.syncing.get() {
                return;
            }
            c.app.borrow_mut().set_power_cap(val.round() as i32);
            c.update_power_view();
        });
    }

    let status_lbl = label("", Some("muted"), 0.0);
    let _ = card.add(OwnedWidget::new(status_lbl.clone()));

    let footer = hbox(10);
    let cancel_btn = Button::new_with_label(t("Cancel"));
    let reset_btn = Button::new_with_label(t("Reset to defaults"));
    let apply_btn = Button::new_with_label(t("Apply changes"));
    add_class(apply_btn.widget(), "primary");
    let _ = footer.add(OwnedWidget::new(cancel_btn.clone()));
    let _ = footer.pack_start(OwnedWidget::new(spacer()), true, true, 0);
    let _ = footer.add(OwnedWidget::new(reset_btn.clone()));
    let _ = footer.add(OwnedWidget::new(apply_btn.clone()));
    let _ = card.pack_end(OwnedWidget::new(footer), false, false, 0);

    {
        let c = Rc::clone(ctrl);
        let _ = cancel_btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Cancel);
            c.sync_all();
        });
    }
    {
        let c = Rc::clone(ctrl);
        let _ = reset_btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Reset);
            c.update_power_view();
        });
    }
    {
        let c = Rc::clone(ctrl);
        let _ = apply_btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Commit);
            c.sync_all();
        });
    }

    let widgets = PowerWidgets {
        telemetry_lbl,
        dynamic_switch,
        plan_btns,
        cap_val_lbl,
        cap_scale,
        status_lbl,
        cancel_btn,
        reset_btn,
        apply_btn,
    };
    (outer, widgets)
}

fn build_memory_view(ctrl: &Rc<Controller>) -> (WidgetBox, MemoryWidgets) {
    let app = ctrl.app.borrow();
    let t = |s: &'static str| app.ui.tr(s);

    let (outer, card) = page_shell();

    let title = label(t("Memory"), Some("title"), 0.0);
    let desc = label(t(memory::DESCRIPTION), Some("muted"), 0.0);
    let _ = desc.set_line_wrap(true);
    let _ = card.add(OwnedWidget::new(title));
    let _ = card.add(OwnedWidget::new(desc));

    let (coord_frame, coord_box) = inner_card_hbox(12);
    add_class(&coord_frame.widget(), "memory-row");
    let coord_text = vbox(2);
    let coord_title = label(t("Shared system memory"), Some("section"), 0.0);
    let detail_lbl = label("", Some("muted"), 0.0);
    let _ = detail_lbl.set_line_wrap(true);
    let _ = coord_text.add(OwnedWidget::new(coord_title));
    let _ = coord_text.add(OwnedWidget::new(detail_lbl.clone()));
    let shared_switch = Switch::new();
    set_align(&shared_switch.widget(), WidgetAlignment::End, WidgetAlignment::Center);
    let _ = coord_box.pack_start(OwnedWidget::new(coord_text), true, true, 0);
    let _ = coord_box.pack_end(OwnedWidget::new(shared_switch.clone()), false, false, 0);
    let _ = card.add(OwnedWidget::new(coord_frame));

    {
        let c = Rc::clone(ctrl);
        let _ = shared_switch.connect_property_notify(move |n| {
            if n.name != "active" || c.syncing.get() {
                return;
            }
            c.app.borrow_mut().set_shared_memory(n.value);
            c.update_memory_view();
        });
    }

    let res_box = vbox(4);
    let res_top = hbox(8);
    let res_lbl = label(t("Reserved GUI memory"), Some("section"), 0.0);
    let reserve_val_lbl = label(&format_reserve_gb(app.memory.steps), Some("value"), 1.0);
    let _ = res_top.pack_start(OwnedWidget::new(res_lbl), true, true, 0);
    let _ = res_top.pack_end(OwnedWidget::new(reserve_val_lbl.clone()), false, false, 0);
    let reserve_scale = Scale::horizontal_with_range(1.0, 16.0, 1.0).expect("reserve scale");
    let _ = reserve_scale.set_draw_value(false);
    let _ = reserve_scale.set_digits(0);
    let _ = reserve_scale.set_increments(1.0, 2.0);
    set_hexpand(&reserve_scale.widget(), true);
    let _ = res_box.add(OwnedWidget::new(res_top));
    let _ = res_box.add(OwnedWidget::new(reserve_scale.clone()));
    let _ = card.add(OwnedWidget::new(res_box));

    {
        let c = Rc::clone(ctrl);
        let _ = reserve_scale.connect_value_changed(move |val| {
            if c.syncing.get() {
                return;
            }
            c.app.borrow_mut().set_reserve_steps(val.round() as i32);
            c.update_memory_view();
        });
    }

    let apps_btn = Button::new_empty();
    add_class(apps_btn.widget(), "card-btn");
    add_class(apps_btn.widget(), "memory-row");
    let apps_inner = hbox(8);
    set_hexpand(&apps_inner.widget(), true);
    set_align(&apps_inner.widget(), WidgetAlignment::Fill, WidgetAlignment::Center);
    let apps_text = vbox(2);
    set_hexpand(&apps_text.widget(), true);
    let apps_t = label(t("Application GPU assignments"), Some("section"), 0.0);
    let apps_s = ellipsized_label(
        t("Pin applications to the external or integrated GPU, or leave automatic."),
        Some("muted"),
        0.0,
    );
    let _ = apps_text.add(OwnedWidget::new(apps_t));
    let _ = apps_text.add(OwnedWidget::new(apps_s));
    let apps_arr = label("›", Some("title"), 1.0);
    let _ = apps_inner.pack_start(OwnedWidget::new(apps_text), true, true, 0);
    let _ = apps_inner.pack_end(OwnedWidget::new(apps_arr), false, false, 0);
    let _ = apps_btn.set_child(Some(&OwnedWidget::new(apps_inner)));
    let _ = card.add(OwnedWidget::new(apps_btn.clone()));

    {
        let c = Rc::clone(ctrl);
        let _ = apps_btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Apps);
            c.sync_all();
        });
    }

    let status_lbl = label("", Some("muted"), 0.0);
    let _ = card.add(OwnedWidget::new(status_lbl.clone()));

    let footer = hbox(10);
    let cancel_btn = Button::new_with_label(t("Cancel"));
    let reset_btn = Button::new_with_label(t("Reset to defaults"));
    let apply_btn = Button::new_with_label(t("Apply changes"));
    add_class(apply_btn.widget(), "primary");
    let _ = footer.add(OwnedWidget::new(cancel_btn.clone()));
    let _ = footer.pack_start(OwnedWidget::new(spacer()), true, true, 0);
    let _ = footer.add(OwnedWidget::new(reset_btn.clone()));
    let _ = footer.add(OwnedWidget::new(apply_btn.clone()));
    let _ = card.pack_end(OwnedWidget::new(footer), false, false, 0);

    {
        let c = Rc::clone(ctrl);
        let _ = cancel_btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Cancel);
            c.sync_all();
        });
    }
    {
        let c = Rc::clone(ctrl);
        let _ = reset_btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Reset);
            c.update_memory_view();
        });
    }
    {
        let c = Rc::clone(ctrl);
        let _ = apply_btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Commit);
            c.sync_all();
        });
    }

    let widgets = MemoryWidgets {
        shared_switch,
        detail_lbl,
        reserve_val_lbl,
        reserve_scale,
        apps_btn,
        status_lbl,
        cancel_btn,
        reset_btn,
        apply_btn,
    };
    (outer, widgets)
}

fn build_apps_view(ctrl: &Rc<Controller>) -> (WidgetBox, AppsWidgets) {
    let app = ctrl.app.borrow();
    let t = |s: &'static str| app.ui.tr(s);

    let (outer, card) = page_shell();

    let head = hbox(10);
    let head_left = vbox(2);
    set_hexpand(&head_left.widget(), true);
    let title = label(t("Application GPU assignments"), Some("title"), 0.0);
    let cpu_lbl = label("", Some("muted"), 0.0);
    let _ = head_left.add(OwnedWidget::new(title));
    let _ = head_left.add(OwnedWidget::new(cpu_lbl.clone()));
    let from_file_btn = Button::new_with_label(t("From file…"));
    set_align(from_file_btn.widget(), WidgetAlignment::End, WidgetAlignment::Center);
    let _ = head.pack_start(OwnedWidget::new(head_left), true, true, 0);
    let _ = head.pack_end(OwnedWidget::new(from_file_btn.clone()), false, false, 0);
    let _ = card.add(OwnedWidget::new(head));

    {
        let c = Rc::clone(ctrl);
        let _ = from_file_btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::FromFile);
            c.sync_all();
        });
    }

    // Filter tabs + native Search Entry
    let controls = hbox(10);
    let tab_labels = ["All applications", "Running", "Assigned"];
    let mut filter_btns = Vec::with_capacity(3);
    for (i, lbl) in tab_labels.iter().enumerate() {
        let btn = ToggleButton::new_with_label(t(lbl));
        add_class(btn.widget(), "pill");
        let c = Rc::clone(ctrl);
        let _ = btn.connect_toggled(move |active| {
            if c.syncing.get() || !active.current {
                return;
            }
            c.app.borrow_mut().activate(Action::Filter(i));
            c.update_apps_view();
        });
        let _ = controls.add(OwnedWidget::new(btn.clone()));
        filter_btns.push(btn);
    }

    let search_entry = Entry::new(&app.memory.search.0.text()).expect("search entry");
    let _ = search_entry.set_placeholder_text(Some(t("Search applications")));
    let _ = search_entry.set_max_length(100);
    set_hexpand(&search_entry.widget(), true);
    {
        let c = Rc::clone(ctrl);
        search_entry.editable().connect_text_changed(move |edit| {
            if c.syncing.get() {
                return;
            }
            c.app.borrow_mut().set_search_text(&edit.text);
            c.update_apps_view();
        });
    }
    let _ = controls.pack_start(OwnedWidget::new(search_entry.clone()), true, true, 0);
    let _ = card.add(OwnedWidget::new(controls));

    let list_box = vbox(APP_ROW_GAP);
    // Keep the populated rows out of the toplevel minimum size. Otherwise
    // adding rows on expansion prevents the window from shrinking again.
    let list_view = content_view(60, ScrolledWindowPolicy::External);
    let _ = list_view.set_child(Some(OwnedWidget::new(list_box.clone())));
    let _ = card.pack_start(OwnedWidget::new(list_view.clone()), true, true, 0);
    let flags = hex_toolkit::ControllerScrollFlags::VERTICAL.union(hex_toolkit::ControllerScrollFlags::DISCRETE);
    if let Ok(scroll) = hex_toolkit::EventControllerScroll::new(&card.widget(), flags) {
        let _ = scroll.controller().set_propagation_phase(hex_toolkit::PropagationPhase::Capture);
        let c = Rc::clone(ctrl);
        scroll.connect_scroll(move |delta| c.turn_apps_page(delta.y > 0.0));
    }

    let footer = hbox(10);
    let back_btn = Button::new_with_label(t("Back"));
    let status_lbl = ellipsized_label("", Some("note"), 1.0);
    set_hexpand(status_lbl.widget(), true);
    let _ = footer.add(OwnedWidget::new(back_btn.clone()));
    let _ = footer.pack_start(OwnedWidget::new(status_lbl.clone()), true, true, 0);
    let previous = Button::new_with_label("‹");
    let next = Button::new_with_label("›");
    let range = label("", Some("muted"), 0.5);
    for (button, forward) in [(&previous, false), (&next, true)] {
        let c = Rc::clone(ctrl);
        let _ = button.connect_clicked(move |_| c.turn_apps_page(forward));
    }
    let _ = footer.add(OwnedWidget::new(previous.clone()));
    let _ = footer.add(OwnedWidget::new(range.clone()));
    let _ = footer.add(OwnedWidget::new(next.clone()));
    let _ = card.pack_end(OwnedWidget::new(footer), false, false, 0);

    {
        let c = Rc::clone(ctrl);
        let _ = back_btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Cancel);
            c.sync_all();
        });
    }

    let widgets = AppsWidgets {
        cpu_lbl,
        filter_btns,
        search_entry,
        list_box,
        list_view,
        row_height: Cell::new(59),
        page_size: Cell::new(1),
        previous,
        next,
        range,
        status_lbl,
    };
    (outer, widgets)
}

fn build_gpus_view(ctrl: &Rc<Controller>, app_index: usize) -> WidgetBox {
    let (outer, card) = page_shell();
    let (
        app_name,
        app_id,
        current_gpu,
        current_power,
        current_cores,
        core_count,
        thread_count,
        max_cores,
        gpu_rows,
        title_gpu,
        title_pwr,
        title_cpu,
        auto_lbl,
        core_lbl,
        cpu_summary,
        note_txt,
        is_warn,
    ) = {
        let app = ctrl.app.borrow();
        let t = |s: &'static str| app.ui.tr(s);
        let item = &app.memory.list["apps"][app_index];
        let name = memory::field(item, "name").to_string();
        let id = memory::field(item, "id").to_string();
        let cur_gpu = app.memory.draft_gpu.clone();
        let cur_pwr = app.memory.draft_power.clone();
        let cur_cores = app.memory.draft_cores.clone();
        let total_cores = app.memory.core_count();
        let total_threads = app.memory.thread_count();
        let max_sel = app.memory.max_dedicated_cores();
        let summary = if total_cores <= 1 {
            t("At least two CPU cores are required.").to_string()
        } else if cur_cores.is_empty() {
            if total_threads > total_cores {
                t("{} CPU cores detected ({} threads)")
                    .replacen("{}", &total_cores.to_string(), 1)
                    .replacen("{}", &total_threads.to_string(), 1)
            } else {
                t("{} CPU cores detected").replacen("{}", &total_cores.to_string(), 1)
            }
        } else {
            t("{} / {} cores selected (max {})")
                .replacen("{}", &cur_cores.len().to_string(), 1)
                .replacen("{}", &total_cores.to_string(), 1)
                .replacen("{}", &max_sel.to_string(), 1)
        };
        let rows: Vec<(String, String, String)> = app
            .memory
            .rows(Dialog::Gpus(app_index))
            .into_iter()
            .map(|r| {
                if matches!(r, crate::json::Value::Null) {
                    (
                        String::new(),
                        t("System default").to_string(),
                        t("Follow global coordination and driver defaults").to_string(),
                    )
                } else {
                    let gid = memory::field(r, "id").to_string();
                    let gname = if gid == "auto" {
                        t("Coordinated (Auto-offload)").to_string()
                    } else {
                        memory::field(r, "name").to_string()
                    };
                    let gdet = if gid == "auto" {
                        t("Use the primary GPU when the app fits in VRAM, otherwise use the integrated GPU.")
                            .to_string()
                    } else {
                        memory::field(r, "bus").to_string()
                    };
                    (gid, gname, gdet)
                }
            })
            .collect();
        let (st, warn) = status_text(&app);
        (
            name,
            id,
            cur_gpu,
            cur_pwr,
            cur_cores,
            total_cores,
            total_threads,
            max_sel,
            rows,
            t("Graphics processor").to_string(),
            t("Power profile").to_string(),
            t("Dedicated CPU cores").to_string(),
            t("Automatic").to_string(),
            t("Core").to_string(),
            summary,
            st,
            warn,
        )
    };
    let _ = thread_count;

    let title = label(&short(&app_name, 46), Some("title"), 0.0);
    let sub = label(&short(&app_id, 64), Some("muted"), 0.0);
    let _ = card.add(OwnedWidget::new(title));
    let _ = card.add(OwnedWidget::new(sub));

    let body = vbox(10);
    set_hexpand(&body.widget(), true);

    let _ = body.add(OwnedWidget::new(label(&title_gpu, Some("section"), 0.0)));
    let choices = vbox(6);
    for (i, (gid, gname, gdet)) in gpu_rows.into_iter().enumerate() {
        let active = current_gpu == gid || (current_gpu == "?" && gid.is_empty());
        let btn = Button::new_empty();
        add_class(btn.widget(), "card-btn");
        let _ = btn.set_alignment(0.0, 0.5);
        set_class(btn.widget(), "selected", active);
        set_hexpand(btn.widget(), true);
        let row = vbox(2);
        set_hexpand(&row.widget(), true);
        set_align(&row.widget(), WidgetAlignment::Fill, WidgetAlignment::Center);
        let _ = row.add(OwnedWidget::new(label(&gname, Some("section"), 0.0)));
        if !gdet.is_empty() {
            let detail = label(&gdet, Some("muted"), 0.0);
            let _ = detail.set_line_wrap(true);
            let _ = row.add(OwnedWidget::new(detail));
        }
        let _ = btn.set_child(Some(&OwnedWidget::new(row)));
        let c = Rc::clone(ctrl);
        let _ = btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Choose(i));
            c.sync_all();
        });
        let _ = choices.pack_start(OwnedWidget::new(btn), false, false, 0);
    }
    let _ = body.add(OwnedWidget::new(choices));

    let _ = body.add(OwnedWidget::new(Separator::new(BoxOrientation::Horizontal)));
    let _ = body.add(OwnedWidget::new(label(&title_pwr, Some("section"), 0.0)));

    let pwr_row = hbox(8);
    for (i, (pid, plabel)) in APP_POWER_PLANS.iter().enumerate() {
        let text = ctrl.app.borrow().ui.tr(plabel).to_string();
        let btn = Button::new_with_label(&text);
        add_class(btn.widget(), "pill");
        let active = current_power == *pid;
        set_class(btn.widget(), "selected", active);
        let c = Rc::clone(ctrl);
        let _ = btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::AppPower(i));
            c.sync_all();
        });
        let _ = pwr_row.pack_start(OwnedWidget::new(btn), true, true, 0);
    }
    let _ = body.add(OwnedWidget::new(pwr_row));

    let _ = body.add(OwnedWidget::new(Separator::new(BoxOrientation::Horizontal)));
    let cpu_head = hbox(8);
    let _ = cpu_head.add(OwnedWidget::new(label(&title_cpu, Some("section"), 0.0)));
    if core_count > 1 {
        let auto_btn = Button::new_with_label(&auto_lbl);
        add_class(auto_btn.widget(), "pill");
        set_class(auto_btn.widget(), "selected", current_cores.is_empty());
        let c = Rc::clone(ctrl);
        let _ = auto_btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::ClearCores);
            c.sync_all();
        });
        let _ = cpu_head.add(OwnedWidget::new(auto_btn));
    }
    let cpu_sum_lbl = ellipsized_label(
        &cpu_summary,
        Some(if current_cores.is_empty() { "muted" } else { "value" }),
        1.0,
    );
    set_hexpand(cpu_sum_lbl.widget(), true);
    let _ = cpu_head.pack_end(OwnedWidget::new(cpu_sum_lbl), true, true, 0);
    let _ = body.add(OwnedWidget::new(cpu_head));

    if core_count > 1 {
        let cols = 8usize;
        let grid = vbox(6);
        let at_limit = current_cores.len() >= max_cores;
        for chunk_start in (0..core_count).step_by(cols) {
            let chunk_end = (chunk_start + cols).min(core_count);
            let row = hbox(6);
            for core in chunk_start..chunk_end {
                let text = if core_count <= 16 {
                    format!("{core_lbl} {core}")
                } else {
                    core.to_string()
                };
                let btn = Button::new_with_label(&text);
                add_class(btn.widget(), "pill");
                let selected = current_cores.contains(&core);
                set_class(btn.widget(), "selected", selected);
                let _ = btn.widget().set_sensitive(selected || !at_limit);
                let c = Rc::clone(ctrl);
                let _ = btn.connect_clicked(move |_| {
                    c.app.borrow_mut().activate(Action::AppCore(core));
                    c.sync_all();
                });
                let _ = row.pack_start(OwnedWidget::new(btn), true, true, 0);
            }
            let _ = grid.add(OwnedWidget::new(row));
        }
        let _ = body.add(OwnedWidget::new(grid));
    }

    let body_view = content_view(120, ScrolledWindowPolicy::Automatic);
    let _ = body_view.set_overlay_scrolling(false);
    let _ = body_view.set_child(Some(OwnedWidget::new(body)));
    let _ = card.pack_start(OwnedWidget::new(body_view), true, true, 0);

    let footer = hbox(10);
    let st_lbl = ellipsized_label(&note_txt, Some(if is_warn { "warning" } else { "note" }), 0.0);
    set_hexpand(st_lbl.widget(), true);
    let ui = ctrl.app.borrow().ui;
    let cancel = Button::new_with_label(ui.tr("Cancel"));
    let reset = Button::new_with_label(ui.tr("Reset to defaults"));
    let apply = Button::new_with_label(ui.tr("Apply changes"));
    add_class(apply.widget(), "primary");
    for (button, action) in [(&cancel, Action::Cancel), (&reset, Action::Reset), (&apply, Action::Apply)] {
        let c = Rc::clone(ctrl);
        let _ = button.connect_clicked(move |_| {
            c.app.borrow_mut().activate(action);
            c.sync_all();
        });
    }
    let _ = footer.add(OwnedWidget::new(cancel));
    let _ = footer.pack_start(OwnedWidget::new(st_lbl), true, true, 0);
    let _ = footer.add(OwnedWidget::new(reset));
    let _ = footer.add(OwnedWidget::new(apply));
    let _ = card.pack_end(OwnedWidget::new(footer), false, false, 0);

    outer
}

fn build_project_view(ctrl: &Rc<Controller>) -> WidgetBox {
    let (outer, card) = page_shell();

    let (title_s, detect_s, cancel_s, status_s, is_warn, c_colors, items) = {
        let app = ctrl.app.borrow();
        let t = |s: &'static str| app.ui.tr(s);
        let colors = app.ui.colors();
        let choices: Vec<(String, String, bool, bool, hex_toolkit::CpuSurface)> = app
            .layout
            .choices
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let avail = app.layout.available(i);
                let active = app.layout.current == Some(i);
                let ink = if active {
                    colors.accent
                } else if avail {
                    colors.text
                } else {
                    colors.muted
                };
                let icon = surfaces::monitor_icon(m, ink, colors.panel);
                (
                    m.title(&app),
                    m.description(&app).to_string(),
                    avail,
                    active,
                    icon,
                )
            })
            .collect();
        let (st, warn) = status_text(&app);
        (
            t("Project").to_string(),
            t("Detect").to_string(),
            t("Cancel").to_string(),
            st,
            warn,
            colors,
            choices,
        )
    };
    let _ = c_colors;

    let _ = card.add(OwnedWidget::new(label(&title_s, Some("title"), 0.0)));

    let (sw, lb) = scrolled_list();
    for (i, (title, desc, avail, active, icon)) in items.into_iter().enumerate() {
        let btn = Button::new_empty();
        add_class(btn.widget(), "card-btn");
        let _ = btn.set_alignment(0.0, 0.5);
        if active {
            add_class(btn.widget(), "selected");
        }
        let _ = btn.widget().set_sensitive(avail);
        set_hexpand(btn.widget(), true);

        let row = hbox(12);
        let img = Image::new_from_surface(icon, RgbProfile::Srgb);
        let txt = vbox(2);
        set_hexpand(&txt.widget(), true);
        let _ = txt.add(OwnedWidget::new(label(&title, Some("section"), 0.0)));
        if !desc.is_empty() {
            let _ = txt.add(OwnedWidget::new(ellipsized_label(&desc, Some("muted"), 0.0)));
        }
        let _ = row.add(OwnedWidget::new(img));
        let _ = row.pack_start(OwnedWidget::new(txt), true, true, 0);
        if active {
            let ck = label("✓", Some("badge"), 1.0);
            let _ = row.pack_end(OwnedWidget::new(ck), false, false, 0);
        }
        let _ = btn.set_child(Some(&OwnedWidget::new(row)));

        let c = Rc::clone(ctrl);
        let _ = btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Choose(i));
            c.sync_all();
        });
        let _ = lb.insert(OwnedWidget::new(btn), -1);
    }
    let _ = card.pack_start(OwnedWidget::new(sw), true, true, 0);

    if !status_s.is_empty() {
        let st = label(&status_s, Some(if is_warn { "warning" } else { "note" }), 0.0);
        let _ = card.add(OwnedWidget::new(st));
    }

    let footer = hbox(10);
    let detect_btn = Button::new_with_label(&detect_s);
    let cancel_btn = Button::new_with_label(&cancel_s);
    {
        let c = Rc::clone(ctrl);
        let _ = detect_btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Detect);
            c.sync_all();
        });
    }
    {
        let c = Rc::clone(ctrl);
        let _ = cancel_btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Cancel);
            c.sync_all();
        });
    }
    let _ = footer.pack_start(OwnedWidget::new(spacer()), true, true, 0);
    let _ = footer.add(OwnedWidget::new(detect_btn));
    let _ = footer.add(OwnedWidget::new(cancel_btn));
    let _ = card.pack_end(OwnedWidget::new(footer), false, false, 0);

    outer
}

fn build_confirm_view(ctrl: &Rc<Controller>) -> (WidgetBox, ConfirmWidgets) {
    let (outer, card) = page_shell();
    let (title_s, body_s, revert_s, keep_s) = {
        let app = ctrl.app.borrow();
        let t = |s: &'static str| app.ui.tr(s);
        let title = match app.dialog {
            Dialog::ProjectConfirm(_, _) => t("Keep this display layout?"),
            _ => t("Are these display settings correct?"),
        };
        let body = t("Keep changes to confirm. Otherwise the previous settings will return.");
        (
            title.to_string(),
            body.to_string(),
            t("Revert").to_string(),
            t("Keep changes").to_string(),
        )
    };

    let _ = card.add(OwnedWidget::new(label(&title_s, Some("title"), 0.0)));
    let desc = label(&body_s, Some("muted"), 0.0);
    let _ = desc.set_line_wrap(true);
    let _ = card.add(OwnedWidget::new(desc));

    let countdown_lbl = label("", Some("value"), 0.0);
    let progress = ProgressBar::new();
    let _ = progress.set_fraction(1.0);
    set_hexpand(&progress.widget(), true);
    let _ = card.add(OwnedWidget::new(countdown_lbl.clone()));
    let _ = card.add(OwnedWidget::new(progress.clone()));

    let footer = hbox(10);
    let revert_btn = Button::new_with_label(&revert_s);
    let keep_btn = Button::new_with_label(&keep_s);
    add_class(keep_btn.widget(), "primary");
    {
        let c = Rc::clone(ctrl);
        let _ = revert_btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Cancel);
            c.sync_all();
        });
    }
    {
        let c = Rc::clone(ctrl);
        let _ = keep_btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Commit);
            c.sync_all();
        });
    }
    let _ = footer.pack_start(OwnedWidget::new(spacer()), true, true, 0);
    let _ = footer.add(OwnedWidget::new(revert_btn));
    let _ = footer.add(OwnedWidget::new(keep_btn));
    let _ = card.pack_end(OwnedWidget::new(footer), false, false, 0);

    (
        outer,
        ConfirmWidgets {
            countdown_lbl,
            progress,
        },
    )
}

fn build_displays_view(ctrl: &Rc<Controller>) -> WidgetBox {
    let (outer, card) = page_shell();
    let (title_s, detect_s, cancel_s, items) = {
        let app = ctrl.app.borrow();
        let t = |s: &'static str| app.ui.tr(s);
        let list: Vec<(String, String, bool)> = app
            .displays
            .iter()
            .enumerate()
            .map(|(i, d)| {
                let det = if !d.reason.is_empty() {
                    app.ui.tr(&d.reason).to_string()
                } else {
                    d.details.clone()
                };
                (d.name.clone(), det, i == app.selected)
            })
            .collect();
        (
            t("Choose a display").to_string(),
            t("Detect").to_string(),
            t("Cancel").to_string(),
            list,
        )
    };

    let _ = card.add(OwnedWidget::new(label(&title_s, Some("title"), 0.0)));
    let (sw, lb) = scrolled_list();
    for (i, (name, det, active)) in items.into_iter().enumerate() {
        let btn = Button::new_empty();
        add_class(btn.widget(), "card-btn");
        let _ = btn.set_alignment(0.0, 0.5);
        if active {
            add_class(btn.widget(), "selected");
        }
        set_hexpand(btn.widget(), true);
        let row = hbox(10);
        let txt = vbox(2);
        set_hexpand(&txt.widget(), true);
        let _ = txt.add(OwnedWidget::new(label(&name, Some("section"), 0.0)));
        if !det.is_empty() {
            let _ = txt.add(OwnedWidget::new(label(&det, Some("muted"), 0.0)));
        }
        let _ = row.pack_start(OwnedWidget::new(txt), true, true, 0);
        if active {
            let _ = row.pack_end(OwnedWidget::new(label("✓", Some("badge"), 1.0)), false, false, 0);
        }
        let _ = btn.set_child(Some(&OwnedWidget::new(row)));
        let c = Rc::clone(ctrl);
        let _ = btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Choose(i));
            c.sync_all();
        });
        let _ = lb.insert(OwnedWidget::new(btn), -1);
    }
    let _ = card.pack_start(OwnedWidget::new(sw), true, true, 0);

    let footer = hbox(10);
    let detect_btn = Button::new_with_label(&detect_s);
    let cancel_btn = Button::new_with_label(&cancel_s);
    {
        let c = Rc::clone(ctrl);
        let _ = detect_btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Detect);
            c.sync_all();
        });
    }
    {
        let c = Rc::clone(ctrl);
        let _ = cancel_btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Cancel);
            c.sync_all();
        });
    }
    let _ = footer.pack_start(OwnedWidget::new(spacer()), true, true, 0);
    let _ = footer.add(OwnedWidget::new(detect_btn));
    let _ = footer.add(OwnedWidget::new(cancel_btn));
    let _ = card.pack_end(OwnedWidget::new(footer), false, false, 0);
    outer
}

fn build_profiles_view(ctrl: &Rc<Controller>) -> WidgetBox {
    let (outer, card) = page_shell();
    let (title_s, cancel_s, delete_s, items) = {
        let app = ctrl.app.borrow();
        let active_name = app.profile_name().to_string();
        let list: Vec<(String, bool, bool)> = app
            .profiles
            .iter()
            .enumerate()
            .map(|(i, (name, _))| {
                let custom = i >= PRESETS.len();
                let shown = if custom {
                    name.clone()
                } else {
                    app.ui.tr(name).to_string()
                };
                (shown, *name == active_name, custom)
            })
            .collect();
        (
            app.ui.tr("Preset").to_string(),
            app.ui.tr("Cancel").to_string(),
            app.ui.tr("Delete").to_string(),
            list,
        )
    };

    let _ = card.add(OwnedWidget::new(label(&title_s, Some("title"), 0.0)));
    let (sw, lb) = scrolled_list();
    for (i, (name, active, custom)) in items.into_iter().enumerate() {
        let row = hbox(8);
        set_hexpand(&row.widget(), true);
        let btn = Button::new_empty();
        add_class(btn.widget(), "card-btn");
        let _ = btn.set_alignment(0.0, 0.5);
        if active {
            add_class(btn.widget(), "selected");
        }
        set_hexpand(btn.widget(), true);
        let inner = hbox(8);
        let _ = inner.pack_start(OwnedWidget::new(label(&name, Some("section"), 0.0)), true, true, 0);
        if active {
            let _ = inner.pack_end(OwnedWidget::new(label("✓", Some("badge"), 1.0)), false, false, 0);
        }
        let _ = btn.set_child(Some(&OwnedWidget::new(inner)));
        let c = Rc::clone(ctrl);
        let _ = btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Choose(i));
            c.mark_color_dirty();
            c.flush_colors_if_due(true);
            c.sync_all();
        });
        let _ = row.pack_start(OwnedWidget::new(btn), true, true, 0);

        if custom {
            let del_btn = Button::new_with_label(&delete_s);
            add_class(del_btn.widget(), "destructive");
            let c = Rc::clone(ctrl);
            let _ = del_btn.connect_clicked(move |_| {
                c.app.borrow_mut().activate(Action::Remove(i));
                c.sync_all();
            });
            let _ = row.pack_end(OwnedWidget::new(del_btn), false, false, 0);
        }
        let _ = lb.insert(OwnedWidget::new(row), -1);
    }
    let _ = card.pack_start(OwnedWidget::new(sw), true, true, 0);

    let footer = hbox(10);
    let cancel_btn = Button::new_with_label(&cancel_s);
    let c = Rc::clone(ctrl);
    let _ = cancel_btn.connect_clicked(move |_| {
        c.app.borrow_mut().activate(Action::Cancel);
        c.sync_all();
    });
    let _ = footer.pack_start(OwnedWidget::new(spacer()), true, true, 0);
    let _ = footer.add(OwnedWidget::new(cancel_btn));
    let _ = card.pack_end(OwnedWidget::new(footer), false, false, 0);
    outer
}

fn build_icc_view(ctrl: &Rc<Controller>) -> WidgetBox {
    let (outer, card) = page_shell();
    let (title_s, cancel_s, items) = {
        let app = ctrl.app.borrow();
        let t = |s: &'static str| app.ui.tr(s);
        let list: Vec<(String, bool)> = app
            .icc
            .iter()
            .enumerate()
            .map(|(i, (_, title))| (title.clone(), i == app.icc_index))
            .collect();
        (t("Monitor ICC").to_string(), t("Cancel").to_string(), list)
    };

    let _ = card.add(OwnedWidget::new(label(&title_s, Some("title"), 0.0)));
    let (sw, lb) = scrolled_list();
    for (i, (title, active)) in items.into_iter().enumerate() {
        let btn = Button::new_empty();
        add_class(btn.widget(), "card-btn");
        let _ = btn.set_alignment(0.0, 0.5);
        if active {
            add_class(btn.widget(), "selected");
        }
        set_hexpand(btn.widget(), true);
        let inner = hbox(8);
        let _ = inner.pack_start(
            OwnedWidget::new(ellipsized_label(&title, Some("section"), 0.0)),
            true,
            true,
            0,
        );
        if active {
            let _ = inner.pack_end(OwnedWidget::new(label("✓", Some("badge"), 1.0)), false, false, 0);
        }
        let _ = btn.set_child(Some(&OwnedWidget::new(inner)));
        let c = Rc::clone(ctrl);
        let _ = btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Choose(i));
            c.mark_color_dirty();
            c.flush_colors_if_due(true);
            c.sync_all();
        });
        let _ = lb.insert(OwnedWidget::new(btn), -1);
    }
    let _ = card.pack_start(OwnedWidget::new(sw), true, true, 0);

    let footer = hbox(10);
    let cancel_btn = Button::new_with_label(&cancel_s);
    let c = Rc::clone(ctrl);
    let _ = cancel_btn.connect_clicked(move |_| {
        c.app.borrow_mut().activate(Action::Cancel);
        c.sync_all();
    });
    let _ = footer.pack_start(OwnedWidget::new(spacer()), true, true, 0);
    let _ = footer.add(OwnedWidget::new(cancel_btn));
    let _ = card.pack_end(OwnedWidget::new(footer), false, false, 0);
    outer
}

fn build_save_view(ctrl: &Rc<Controller>) -> WidgetBox {
    let (outer, card) = page_shell();
    let (title_s, hint_s, cancel_s, save_s, initial, warn_s) = {
        let app = ctrl.app.borrow();
        let t = |s: &'static str| app.ui.tr(s);
        let warn = if app.warning.is_empty() {
            String::new()
        } else {
            app.ui.tr(&app.warning).to_string()
        };
        (
            t("Save preset").to_string(),
            t("Preset name").to_string(),
            t("Cancel").to_string(),
            t("Save").to_string(),
            app.name.clone(),
            warn,
        )
    };

    let _ = card.add(OwnedWidget::new(label(&title_s, Some("title"), 0.0)));
    let entry = Entry::new(&initial).expect("preset entry");
    let _ = entry.set_placeholder_text(Some(&hint_s));
    let _ = entry.set_max_length(20);
    set_hexpand(&entry.widget(), true);
    {
        let c = Rc::clone(ctrl);
        entry.editable().connect_text_changed(move |edit| {
            c.app.borrow_mut().set_preset_name(&edit.text);
        });
    }
    {
        let c = Rc::clone(ctrl);
        let _ = entry.connect_activate(move |_| {
            c.app.borrow_mut().activate(Action::Commit);
            c.sync_all();
        });
    }
    let _ = card.add(OwnedWidget::new(entry));

    if !warn_s.is_empty() {
        let _ = card.add(OwnedWidget::new(label(&warn_s, Some("warning"), 0.0)));
    }

    let footer = hbox(10);
    let cancel_btn = Button::new_with_label(&cancel_s);
    let save_btn = Button::new_with_label(&save_s);
    add_class(save_btn.widget(), "primary");
    {
        let c = Rc::clone(ctrl);
        let _ = cancel_btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Cancel);
            c.sync_all();
        });
    }
    {
        let c = Rc::clone(ctrl);
        let _ = save_btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Commit);
            c.sync_all();
        });
    }
    let _ = footer.pack_start(OwnedWidget::new(spacer()), true, true, 0);
    let _ = footer.add(OwnedWidget::new(cancel_btn));
    let _ = footer.add(OwnedWidget::new(save_btn));
    let _ = card.pack_end(OwnedWidget::new(footer), false, false, 0);
    outer
}

fn build_delete_view(ctrl: &Rc<Controller>, index: usize) -> WidgetBox {
    let (outer, card) = page_shell();
    let (title_s, body_s, cancel_s, del_s) = {
        let app = ctrl.app.borrow();
        let t = |s: &'static str| app.ui.tr(s);
        let name = app
            .profiles
            .get(index)
            .map(|(n, _)| n.as_str())
            .unwrap_or("");
        (
            t("Delete preset?").to_string(),
            format!("{} \"{}\"", t("Delete preset?"), name),
            t("Cancel").to_string(),
            t("Delete").to_string(),
        )
    };

    let _ = card.add(OwnedWidget::new(label(&title_s, Some("title"), 0.0)));
    let _ = card.add(OwnedWidget::new(label(&body_s, Some("muted"), 0.0)));

    let footer = hbox(10);
    let cancel_btn = Button::new_with_label(&cancel_s);
    let del_btn = Button::new_with_label(&del_s);
    add_class(del_btn.widget(), "destructive");
    {
        let c = Rc::clone(ctrl);
        let _ = cancel_btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Cancel);
            c.sync_all();
        });
    }
    {
        let c = Rc::clone(ctrl);
        let _ = del_btn.connect_clicked(move |_| {
            c.app.borrow_mut().activate(Action::Commit);
            c.sync_all();
        });
    }
    let _ = footer.pack_start(OwnedWidget::new(spacer()), true, true, 0);
    let _ = footer.add(OwnedWidget::new(cancel_btn));
    let _ = footer.add(OwnedWidget::new(del_btn));
    let _ = card.pack_end(OwnedWidget::new(footer), false, false, 0);
    outer
}

fn build_languages_view(ctrl: &Rc<Controller>) -> WidgetBox {
    let (outer, card) = page_shell();
    let (title_s, cancel_s, active_lang) = {
        let app = ctrl.app.borrow();
        (
            app.ui.tr("Language").to_string(),
            app.ui.tr("Cancel").to_string(),
            app.ui.lang,
        )
    };
    let _ = card.add(OwnedWidget::new(label(&title_s, Some("title"), 0.0)));
    for (i, (_, native_name)) in LANGS.iter().enumerate() {
        let btn = Button::new_empty();
        add_class(btn.widget(), "card-btn");
        if i == active_lang {
            add_class(btn.widget(), "selected");
        }
        let row = hbox(10);
        let _ = row.add(OwnedWidget::new(ui::flag_image(i)));
        let _ = row.pack_start(OwnedWidget::new(label(native_name, Some("section"), 0.0)), true, true, 0);
        if i == active_lang {
            let _ = row.pack_end(OwnedWidget::new(label("✓", Some("badge"), 1.0)), false, false, 0);
        }
        let _ = btn.set_child(Some(&OwnedWidget::new(row)));
        let c = Rc::clone(ctrl);
        let _ = btn.connect_clicked(move |_| {
            c.app.borrow_mut().select_language(i);
            c.sync_all();
        });
        let _ = card.add(OwnedWidget::new(btn));
    }
    let footer = hbox(10);
    let cancel_btn = Button::new_with_label(&cancel_s);
    let c = Rc::clone(ctrl);
    let _ = cancel_btn.connect_clicked(move |_| {
        c.app.borrow_mut().activate(Action::Cancel);
        c.sync_all();
    });
    let _ = footer.pack_start(OwnedWidget::new(spacer()), true, true, 0);
    let _ = footer.add(OwnedWidget::new(cancel_btn));
    let _ = card.pack_end(OwnedWidget::new(footer), false, false, 0);
    outer
}

fn bind_project_socket(standalone: bool) -> Result<Option<std::os::unix::net::UnixDatagram>, Failure> {
    if !standalone {
        return Ok(None);
    }
    use std::io::ErrorKind;
    use std::os::{
        linux::net::SocketAddrExt,
        unix::net::{SocketAddr, UnixDatagram},
    };
    let session = std::env::var("XDG_RUNTIME_DIR").unwrap_or_default();
    let display = std::env::var("WAYLAND_DISPLAY")
        .or_else(|_| std::env::var("DISPLAY"))
        .unwrap_or_default();
    let addr =
        SocketAddr::from_abstract_name(format!("slate-project-{session}-{display}").as_bytes())?;
    match UnixDatagram::bind_addr(&addr) {
        Ok(listener) => {
            listener.set_nonblocking(true)?;
            Ok(Some(listener))
        }
        Err(err) if err.kind() == ErrorKind::AddrInUse => {
            UnixDatagram::unbound()?.send_to_addr(&[1], &addr)?;
            Ok(None)
        }
        Err(err) => Err(err.into()),
    }
}

fn attach_css(env: &WindowEnvironment, window: &Window, css: &CssProvider) {
    let screen = window
        .get_screen()
        .map(|s| s.identity())
        .or_else(|| {
            window
                .widget()
                .get_style_context()
                .ok()
                .and_then(|c| c.get_screen())
        });
    if let Some(screen) = screen {
        env.style_environment()
            .add_css_provider_for_screen(&screen, css, CSS_PRIORITY);
    }
}

/// Runs Slate Display using native HexTk 0.6 Application + Window + widgets.
pub fn run(app_model: App) -> Result<(), Failure> {
    let standalone = app_model.standalone;
    let project_socket = if standalone {
        match bind_project_socket(true)? {
            Some(sock) => Some(Rc::new(sock)),
            None => return Ok(()), // Another --project instance handled the Super+P cycle
        }
    } else {
        None
    };

    let manager = GdkNativeDisplayManager::new();
    let runtime = ApplicationRuntime::with_display_manager(&manager);
    let application = Application::new(Some(APP_ID), &runtime)?;
    application.set_flags(ApplicationFlags::NON_UNIQUE)?;

    let app_cell = Rc::new(RefCell::new(Some(app_model)));
    let app_for_activate = Rc::clone(&app_cell);
    let runtime_for_activate = runtime.clone();
    let application_for_activate = application.clone();
    let socket_for_activate = project_socket.clone();

    application.connect_activate(move |_| {
        let Some(mut model) = app_for_activate.borrow_mut().take() else {
            return;
        };
        let env = runtime_for_activate.window_environment();
        if let Some(name) = model.desktop_icon_theme() {
            let _ = env.icon_theme().set_custom_theme(Some(&name));
        }
        let Ok(window) = Window::with_environment(&env) else {
            return;
        };
        // HexTk forwards the class to Wayland as the desktop file ID.
        let _ = window.set_wmclass(Some("slate-display"), Some(APP_ID));
        if let Err(error) = set_window_icon(&window, &runtime_for_activate) {
            eprintln!("Unable to load the Slate Display icon: {error}");
        }
        // Use the window manager frame, or HexTk's standard title bar on client-decorated desktops.
        let _ = window.request_decorated(true);
        window.set_rounded_corners(true);
        let _ = window.set_title(Some("Slate Display"));
        let [w, h] = if model.standalone {
            project::SIZE
        } else {
            [WIDTH, HEIGHT]
        };
        let _ = window.set_default_size(w, h);
        window.set_resizable(true);
        let _ = application_for_activate.add_window(&window);

        let css = CssProvider::new();
        let _ = css.load_from_data(&theme_css(model.ui.light), CSS_PRIORITY);
        attach_css(&env, &window, &css);

        let app_quit = application_for_activate.clone();
        let win_close = window.clone();
        let exit_cb: Box<dyn Fn()> = Box::new(move || {
            win_close.widget().destroy();
            app_quit.quit();
        });

        let ctrl = Controller::new(model, css, Some(exit_cb));
        let _ = window.set_child(Some(&OwnedWidget::new(ctrl.root.clone())));

        if let Ok(key_ctl) = EventControllerKey::new(&window.widget()) {
            let c = Rc::clone(&ctrl);
            key_ctl.connect_key_pressed(move |ev| c.handle_key(ev.keyval, ev.state));
        }

        // Rollback uncommitted live color preview and quit cleanly on window close
        {
            let c = Rc::clone(&ctrl);
            let app_quit = application_for_activate.clone();
            let _ = window.widget().connect_changed(move |change| {
                if matches!(change, WidgetChange::Destroyed) {
                    c.app.borrow_mut().rollback_live();
                    app_quit.quit();
                }
            });
        }

        // Fast 100ms tick: debounced live colors, async pkexec/zenity polling, 30s confirm countdown, Super+P repeats
        let main_loop = runtime_for_activate.main_loop();
        {
            let c = Rc::clone(&ctrl);
            let sock = socket_for_activate.clone();
            let _ = main_loop.timeout_add(100, move || {
                c.flush_colors_if_due(false);
                let mut needs_sync = c.app.borrow_mut().poll_memory();

                if let Some(rem) = c.app.borrow().remaining() {
                    if rem == 0 {
                        c.app.borrow_mut().activate(Action::Cancel);
                        needs_sync = true;
                    } else {
                        c.update_confirm_view();
                    }
                }

                if let Some(ref listener) = sock {
                    let mut buf = [0u8; 8];
                    while listener.recv(&mut buf).is_ok() {
                        if c.app.borrow().dialog == Dialog::Project {
                            let next = {
                                let app = c.app.borrow();
                                let cur = match app.focus {
                                    Some(Action::Choose(i)) => Some(i),
                                    _ => app.layout.current,
                                };
                                app.layout.step(cur, false)
                            };
                            if let Some(i) = next {
                                c.app.borrow_mut().focus = Some(Action::Choose(i));
                                needs_sync = true;
                            }
                        }
                    }
                }

                if c.app.borrow().dialog == Dialog::Main {
                    c.resize_main();
                }
                let resized = matches!(&*c.sub_state.borrow(), SubViewState::Apps(w)
                    if w.page_size.get() != c.apps_page_size());
                if needs_sync || resized {
                    c.sync_all();
                }
                true
            });
        }

        // Slow 2s tick: display hotplug & live GPU telemetry (W / °C / RPM)
        {
            let c = Rc::clone(&ctrl);
            let _ = main_loop.timeout_add(2000, move || {
                let dialog = c.app.borrow().dialog;
                if dialog == Dialog::Power {
                    if c.app.borrow_mut().power.refresh_telemetry() {
                        c.update_power_view();
                    }
                } else if matches!(dialog, Dialog::Main | Dialog::Project | Dialog::Displays) {
                    if c.app.borrow_mut().refresh_monitors() {
                        c.sync_all();
                    }
                }
                true
            });
        }

        let _ = OwnedWidget::new(window).show_all();
    });

    let argv: Vec<String> = vec!["slate-display".into()];
    application.run(&argv)?;
    Ok(())
}

fn bind_tree_screen(
    node: &OwnedWidget,
    screen: &hex_toolkit::gdk_desktop::GdkScreen,
    styles: &hex_toolkit::style_context::StyleEnvironment,
) {
    if let Ok(ctx) = node.widget_state().get_style_context() {
        ctx.set_screen(Some(screen), Some(styles));
    }
    if let Ok(children) = node.all_children() {
        for child in children {
            bind_tree_screen(&child, screen, styles);
        }
    }
}

/// Renders the exact same native HexTk 0.6 widget tree offscreen for `--screenshot` & tests.
pub fn render_offscreen(app_model: App, scale: u32) -> Result<hex_toolkit::CpuSurface, Failure> {
    let env = WindowEnvironment::new();
    let offscreen = OffscreenWindow::with_environment(&env)?;
    let [w, h] = if app_model.standalone {
        project::SIZE
    } else {
        [WIDTH, HEIGHT]
    };
    let _ = offscreen.window().set_default_size(w, h);
    let _ = offscreen.window().widget().set_size_request(w, h);

    let css = CssProvider::new();
    let _ = css.load_from_data(&theme_css(app_model.ui.light), CSS_PRIORITY);

    let display = hex_toolkit::gdk_desktop::GdkDisplay::new("slate-offscreen")?;
    let screen = hex_toolkit::gdk_desktop::GdkScreen::new(&display, 0, "slate-offscreen")?;
    env.style_environment()
        .add_css_provider_for_screen(&screen, &css, CSS_PRIORITY);

    let ctrl = Controller::new(app_model, css, None);
    let _ = offscreen.set_child(Some(&OwnedWidget::new(ctrl.root.clone())));
    let root = OwnedWidget::new(offscreen.clone());
    let _ = root.show_all();
    bind_tree_screen(&root, &screen, &env.style_environment());
    ctrl.sync_all();
    bind_tree_screen(&root, &screen, &env.style_environment());

    let sf = ScaleFactor::new(scale.max(1), 1)?;
    offscreen.render_at_scale(sf)?;
    let _ = offscreen.render_at_size(PixelDimensions::new(w as u32, h as u32)?);

    let pixbuf = offscreen
        .get_pixbuf()?
        .ok_or("OffscreenWindow produced no pixbuf")?;
    Ok(pixbuf.surface().clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_fits_both_axes_and_its_calibration_ramp() {
        assert_eq!(preview_width(612, 258), 454);
        assert_eq!(preview_width(351, 250), 350);
        assert_eq!(preview_width(800, 446), 800);
    }

    #[test]
    fn applications_reflow_on_growth_and_shrink() {
        assert_eq!(app_page_capacity(437, 59), 7);
        assert_eq!(app_page_capacity(436, 59), 6);
        assert_eq!(app_page_capacity(630, 59), 10);
        assert_eq!(app_page_capacity(298, 59), 4);
        assert_eq!(app_page_capacity(298, 72), 3);
    }

    #[test]
    fn window_uses_launcher_icon_at_native_sizes() {
        let runtime = ApplicationRuntime::with_display_manager(&GdkNativeDisplayManager::new());
        let window = Window::with_environment(&runtime.window_environment()).unwrap();
        set_window_icon(&window, &runtime).unwrap();
        let icons = window.get_icon_list();
        for (icon, size) in icons.iter().zip([20, 16, 32, 48]) {
            assert_eq!(icon.dimensions(), PixelDimensions::new(size, size).unwrap());
            assert!(icon.surface().pixels().iter().any(|p| p.alpha > 0));
        }
        assert_eq!(icons.len(), 4);
        // Each native icon has a width and height followed by one word per pixel.
        let bytes: usize = icons.iter().map(|i| (2 + i.surface().pixels().len()) * 4).sum();
        assert!(bytes <= hex_toolkit::x11::MAX_X11_PROPERTY_BYTES);
    }

    #[test]
    fn theme_css_parses_in_dark_and_light_modes() {
        for light in [false, true] {
            let provider = CssProvider::new();
            provider
                .load_from_data(&theme_css(light), CSS_PRIORITY)
                .expect("valid HexTk CSS");
        }
    }

    #[test]
    fn native_hextk_widgets_render_offscreen() {
        let env = WindowEnvironment::new();
        let offscreen = OffscreenWindow::with_environment(&env).unwrap();
        let _ = offscreen.window().set_default_size(400, 200);
        let css = CssProvider::new();
        css.load_from_data(&theme_css(false), CSS_PRIORITY).unwrap();
        let display = hex_toolkit::gdk_desktop::GdkDisplay::new("slate-test").unwrap();
        let screen = hex_toolkit::gdk_desktop::GdkScreen::new(&display, 0, "slate-test").unwrap();
        env.style_environment()
            .add_css_provider_for_screen(&screen, &css, CSS_PRIORITY);

        let (frame, root) = card_box(8);
        let _ = root.add(OwnedWidget::new(label("Slate Display", Some("title"), 0.0)));
        let _ = root.add(OwnedWidget::new(Switch::new()));
        let _ = root.add(OwnedWidget::new(
            Scale::horizontal_with_range(0.0, 100.0, 1.0).unwrap(),
        ));
        let _ = root.add(OwnedWidget::new(Button::new_with_label("Apply changes")));
        offscreen.set_child(Some(&OwnedWidget::new(frame))).unwrap();
        let owned = OwnedWidget::new(offscreen.clone());
        owned.show_all().unwrap();
        bind_tree_screen(&owned, &screen, &env.style_environment());
        offscreen
            .render_at_size(PixelDimensions::new(400, 200).unwrap())
            .unwrap();
        let pixbuf = offscreen.get_pixbuf().unwrap().expect("rendered pixbuf");
        assert_eq!(pixbuf.dimensions().width(), 400);
        assert_eq!(pixbuf.dimensions().height(), 200);
    }
}
