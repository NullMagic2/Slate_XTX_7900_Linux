use crate::{Action, App, Dialog, Failure, HEIGHT, Hit, WIDTH};
use hex_toolkit::{
    CpuSurface, PixelDimensions, RgbaPixel, toolkit_init::xauthority_cookie, x11::*,
};
use std::time::{Duration, Instant};

// GNOME on Xwayland may report 96 DPI in the screen descriptor even on
// a 2x monitor. Read the same Xft setting that X11 desktop clients use.
fn xft_dpi(resources: &[u8]) -> Option<f32> {
    resources.split(|b| *b == b'\n').find_map(|line| {
        let line = std::str::from_utf8(line).ok()?;
        let (key, value) = line.split_once(':')?;
        if !key.trim().eq_ignore_ascii_case("Xft.dpi") {
            return None;
        }
        value
            .trim()
            .parse::<f32>()
            .ok()
            .filter(|dpi| dpi.is_finite() && *dpi > 0.)
    })
}
fn density(conn: &mut X11Connection) -> i32 {
    let xft = (|| {
        let root = conn.peer_window(conn.screen().root).ok()?;
        let name = X11AtomName::new(b"RESOURCE_MANAGER".to_vec()).ok()?;
        let property = conn.intern_atom(&name, true).ok()??;
        let bytes = conn
            .get_property(
                root,
                property,
                None,
                0,
                (MAX_X11_PROPERTY_BYTES / 4) as u32,
                false,
            )
            .ok()?
            .data?;
        xft_dpi(bytes.encoded())
    })();
    if let Some(dpi) = xft {
        return (dpi / 96.).round().clamp(1., 3.) as i32;
    }
    conn.desktop_settings(0).effective_scale().map_or(1, |s| {
        (s.numerator() as f32 / s.denominator() as f32)
            .round()
            .clamp(1., 3.) as i32
    })
}

struct View {
    w: i32,
    h: i32,
    ox: i32,
    oy: i32,
    allocation: [i32; 2],
    logical: [i32; 2],
}
impl View {
    fn new(w: i32, h: i32, logical: [i32; 2]) -> Self {
        let [lw, lh] = logical;
        let scale = (w as f32 / lw as f32).min(h as f32 / lh as f32).min(3.);
        let width = (lw as f32 * scale).round().max(1.) as i32;
        let height = (lh as f32 * scale).round().max(1.) as i32;
        Self {
            w: width,
            h: height,
            ox: (w - width) / 2,
            oy: (h - height) / 2,
            allocation: [w, h],
            logical,
        }
    }
    fn point(&self, input: &X11InputEvent) -> (i32, i32) {
        (
            (input.x as i32 - self.ox) * self.logical[0] / self.w,
            (input.y as i32 - self.oy) * self.logical[1] / self.h,
        )
    }
    fn density(&self) -> i32 {
        ((self.w + self.logical[0] - 1) / self.logical[0]).clamp(1, 3)
    }
    // Clear exposed margins after window resize. Avoid a second full-screen
    // upload on every slider event when the window aspect ratio is different.
    fn margins(
        &self,
        conn: &mut X11Connection,
        window: X11Window,
        gc: X11GraphicsContext,
        bg: RgbaPixel,
    ) -> Result<(), Failure> {
        let [w, h] = self.allocation;
        let right = self.ox + self.w;
        let bottom = self.oy + self.h;
        for (x, y, width, height) in [
            (0, 0, w, self.oy),
            (0, bottom, w, h - bottom),
            (0, self.oy, self.ox, self.h),
            (right, self.oy, w - right, self.h),
        ] {
            if width <= 0 || height <= 0 || width > 16384 || height > 16384 {
                continue;
            }
            let bar = CpuSurface::new(PixelDimensions::new(width as u32, height as u32)?, bg)?;
            conn.upload_surface(
                window,
                gc,
                &bar,
                X11ImagePosition {
                    x: x as i16,
                    y: y as i16,
                },
            )?;
        }
        Ok(())
    }
    fn resize(&self, image: CpuSurface) -> Result<CpuSurface, Failure> {
        let w = image.dimensions().width() as i32;
        let h = image.dimensions().height() as i32;
        if self.w == w && self.h == h {
            return Ok(image);
        }
        let mut out = CpuSurface::new(
            PixelDimensions::new(self.w as u32, self.h as u32)?,
            RgbaPixel::BLACK,
        )?;
        for y in 0..self.h {
            for x in 0..self.w {
                let sx =
                    ((x as f32 + 0.5) * w as f32 / self.w as f32 - 0.5).clamp(0., (w - 1) as f32);
                let sy =
                    ((y as f32 + 0.5) * h as f32 / self.h as f32 - 0.5).clamp(0., (h - 1) as f32);
                let color = |dx: u32, dy: u32| {
                    let v = image
                        .pixel(
                            (sx as u32 + dx).min(w as u32 - 1),
                            (sy as u32 + dy).min(h as u32 - 1),
                        )
                        .unwrap();
                    (v.red as u32) << 16 | (v.green as u32) << 8 | v.blue as u32
                };
                let row = |dy| crate::mix(color(0, dy), color(1, dy), sx.fract());
                out.set_pixel(
                    x as u32,
                    y as u32,
                    crate::rgb(crate::mix(row(0), row(1), sy.fract())),
                )?;
            }
        }
        Ok(out)
    }
}
pub fn run(
    mut app: App,
    mut draw: impl FnMut(&App, i32) -> (CpuSurface, Vec<Hit>),
) -> Result<(), Failure> {
    let name = std::env::var("DISPLAY").map_err(|_| "Set DISPLAY for HexTk (X11 or Xwayland).")?;
    // A repeated Super+P advances the open picker instead of stacking windows.
    // Only selection changes here. Applying a layout always needs an explicit action.
    let repeats = if app.standalone {
        use std::io::ErrorKind;
        use std::os::{
            linux::net::SocketAddrExt,
            unix::net::{SocketAddr, UnixDatagram},
        };
        let session = std::env::var("XDG_RUNTIME_DIR").unwrap_or_default();
        let addr =
            SocketAddr::from_abstract_name(format!("slate-project-{session}-{name}").as_bytes())?;
        match UnixDatagram::bind_addr(&addr) {
            Ok(listener) => {
                listener.set_nonblocking(true)?;
                Some(listener)
            }
            Err(err) if err.kind() == ErrorKind::AddrInUse => {
                UnixDatagram::unbound()?.send_to_addr(&[1], &addr)?;
                return Ok(());
            }
            Err(err) => return Err(err.into()),
        }
    } else {
        None
    };
    let mut conn = X11Connection::connect(
        X11Display::parse(&name)?,
        xauthority_cookie(&name).as_ref(),
        Duration::from_secs(4),
    )?;
    let screen = conn.screen();
    let factor = density(&mut conn);
    let logical = if app.standalone {
        crate::project::SIZE
    } else {
        [WIDTH, HEIGHT]
    };
    let mut view = View::new(
        (logical[0] * factor).min(screen.width as i32 - 32).max(1),
        (logical[1] * factor).min(screen.height as i32 - 80).max(1),
        logical,
    );
    view = View::new(view.w, view.h, logical);
    let (window, _) = conn.create_window(
        X11WindowGeometry {
            x: ((screen.width as i32 - view.w) / 2) as i16,
            y: ((screen.height as i32 - view.h) / 2) as i16,
            width: view.w as u16,
            height: view.h as u16,
        },
        X11EventMask::DEFAULT,
    )?;
    conn.set_window_class(
        window,
        &X11WindowClass::new("slate-display", "SlateDisplay")?,
    )?;
    conn.set_title(window, &X11WindowTitle::new("Slate Display".to_owned())?)?;
    conn.configure_normal_size_hints(
        window,
        X11NormalSizeHints::new(
            Some(if app.standalone {
                PixelDimensions::new(369, 355)?
            } else {
                PixelDimensions::new(650, 438)?
            }),
            None,
        )?,
    )?;
    conn.register_delete_window(window)?;
    let (gc, _) = conn.create_graphics_context(window)?;
    let mut map = conn.keyboard_mapping()?;
    conn.map_window(window)?;
    let mut next_refresh = Instant::now() + Duration::from_secs(2);
    let mut dirty = true;
    let mut margins = None;
    let mut last = app.remaining();
    let mut hits = Vec::<Hit>::new();
    'main: loop {
        if app.standalone && app.dialog == Dialog::Main {
            break;
        }
        if let Some(listener) = &repeats {
            for _ in 0..8 {
                if listener.recv(&mut [0]).is_err() {
                    break;
                }
                if app.dialog == Dialog::Project {
                    app.key(0xff54, false, false, &[]);
                    dirty = true;
                }
            }
        }
        dirty |= app.poll_memory();
        if dirty {
            app.flush_colors();
            let (image, targets) = draw(&app, view.density());
            hits = targets;
            let bg = image.pixels()[0];
            if margins != Some(bg) {
                view.margins(&mut conn, window, gc, bg)?;
                margins = Some(bg)
            }
            let output = view.resize(image)?;
            conn.upload_surface(
                window,
                gc,
                &output,
                X11ImagePosition {
                    x: view.ox as i16,
                    y: view.oy as i16,
                },
            )?;
            dirty = false;
        }
        let delay = if app.standalone
            || app.remaining().is_some()
            || app.power.pending.is_some()
            || app.memory.pending.is_some()
        {
            Duration::from_millis(100)
        } else {
            Duration::from_secs(1)
        };
        for n in 0..64 {
            let Some(msg) = conn.poll_message(if n == 0 { delay } else { Duration::ZERO })? else {
                break;
            };
            let X11ServerMessage::Event(e) = msg else {
                continue;
            };
            match e.kind {
                X11EventKind::Destroy { .. } | X11EventKind::CloseRequested { .. } => break 'main,
                X11EventKind::MappingChanged(_) => map = conn.keyboard_mapping()?,
                X11EventKind::Expose { .. } => {
                    dirty = true;
                    margins = None
                }
                X11EventKind::Configure { geometry: g, .. } => {
                    if view.allocation != [g.width as i32, g.height as i32] {
                        view = View::new(g.width as i32, g.height as i32, logical);
                        dirty = true;
                        margins = None
                    }
                }
                X11EventKind::Focus { focused: false, .. } if app.dialog == Dialog::Languages => {
                    app.activate(Action::Cancel);
                    dirty = true;
                }
                X11EventKind::Crossing(e) if !e.entered => dirty |= app.hover.take().is_some(),
                X11EventKind::Input(ev) => {
                    let (x, y) = view.point(&ev);
                    let hit = hits.iter().find(|h| h.contains(x, y)).map(|h| h.0);
                    match ev.kind {
                        X11InputKind::ButtonPress => {
                            app.focus = None;
                            if let Some(action) = hit {
                                match ev.detail {
                                    1 => match action {
                                        Action::Reserve | Action::PowerCap | Action::Split | Action::Slider(_) => {
                                            app.drag = Some(action);
                                            app.motion(x)
                                        }
                                        _ => app.activate(action),
                                    },
                                    4 => app.step(action, 1),
                                    5 => app.step(action, -1),
                                    _ => (),
                                }
                            } else if ev.detail == 1 {
                                let outside = match app.dialog {
                                    Dialog::Languages => true,
                                    Dialog::Project if !app.standalone => {
                                        (x - WIDTH / 2).abs() >= crate::project::SIZE[0] / 2
                                            || (y - HEIGHT / 2).abs() >= crate::project::SIZE[1] / 2
                                    }
                                    Dialog::Displays | Dialog::Profiles | Dialog::Icc => {
                                        !(246..744).contains(&x) || !(86..HEIGHT - 86).contains(&y)
                                    }
                                    Dialog::Save | Dialog::Delete(_) => {
                                        !(246..744).contains(&x)
                                            || !(204..HEIGHT - 204).contains(&y)
                                    }
                                    _ => false,
                                };
                                if outside {
                                    app.activate(Action::Cancel)
                                }
                            }
                            dirty = true;
                            break;
                        }
                        X11InputKind::Motion => {
                            if app.drag.is_some() {
                                app.motion(x);
                                dirty = true
                            }
                            if app.hover != hit {
                                app.hover = hit;
                                dirty = true
                            }
                        }
                        X11InputKind::ButtonRelease => {
                            if app.drag.is_some() {
                                app.motion(x);
                                app.drag = None;
                                dirty = true
                            }
                        }
                        X11InputKind::KeyPress => {
                            let shift = ev.state & 1 != 0;
                            let ctrl = ev.state & 4 != 0;
                            if let Some(sym) = map
                                .lookup_column(ev.detail, u8::from(shift))
                                .ok()
                                .flatten()
                                .or_else(|| map.lookup_column(ev.detail, 0).ok().flatten())
                            {
                                if ctrl && [0x71, 0x77].contains(&sym) {
                                    break 'main;
                                }
                                let actions = hits.iter().map(|h| h.0).collect::<Vec<_>>();
                                app.key(sym, shift, ctrl, &actions);
                                dirty = true;
                                break;
                            }
                        }
                        _ => (),
                    }
                }
                _ => (),
            }
        }
        if Instant::now() >= next_refresh && app.remaining().is_none() {
            dirty |= app.refresh_monitors();
            if app.dialog == Dialog::Power {
                dirty |= app.power.refresh_telemetry();
            }
            next_refresh = Instant::now() + Duration::from_secs(2);
        }
        let remaining = app.remaining();
        if remaining == Some(0) {
            app.activate(Action::Cancel);
            dirty = true
        }
        if last != remaining {
            dirty = true;
            last = remaining
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn xft_scale() {
        assert_eq!(xft_dpi(b"Xft.hinting: 1\nXft.dpi:\t192\n"), Some(192.));
        assert_eq!(xft_dpi(b"Xft.dpi: NaN"), None);
    }
    #[test]
    fn viewport_uses_device_pixels() {
        for d in 1..=3 {
            let view = View::new(WIDTH * d, HEIGHT * d, [WIDTH, HEIGHT]);
            assert_eq!(view.density(), d);
            assert_eq!(view.ox + view.oy, 0);
        }
    }
}
