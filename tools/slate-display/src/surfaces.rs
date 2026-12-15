use crate::{
    App,
    model::{adjust, preview_lut},
    project::Mode,
};
use hex_toolkit::{CpuSurface, PixelDimensions, RgbaPixel as Pixel};

pub type Color = u32;

pub fn rgb(c: Color) -> Pixel {
    Pixel::new((c >> 16) as u8, (c >> 8) as u8, c as u8, 255)
}

pub fn rgba(c: Color, a: u8) -> Pixel {
    Pixel::new((c >> 16) as u8, (c >> 8) as u8, c as u8, a)
}

pub fn mix(a: Color, b: Color, t: f32) -> Color {
    let t = t.clamp(0., 1.);
    let channel = |s: u32| {
        let v = ((a >> s) & 255) as f32;
        ((v + (((b >> s) & 255) as f32 - v) * t + 0.5) as Color) << s
    };
    channel(16) | channel(8) | channel(0)
}

fn put(surface: &mut CpuSurface, x: i32, y: i32, pixel: Pixel) {
    let d = surface.dimensions();
    if x >= 0 && y >= 0 && (x as u32) < d.width() && (y as u32) < d.height() {
        let _ = surface.set_pixel(x as u32, y as u32, pixel);
    }
}

fn fill_rect(surface: &mut CpuSurface, x: i32, y: i32, w: i32, h: i32, pixel: Pixel) {
    for py in y..y + h {
        for px in x..x + w {
            put(surface, px, py, pixel);
        }
    }
}

fn fill_round(surface: &mut CpuSurface, x: i32, y: i32, w: i32, h: i32, r: i32, color: Color) {
    let rf = r as f32;
    for py in 0..h {
        let dy = if py < r {
            rf - (py as f32 + 0.5)
        } else if py >= h - r {
            (py as f32 + 0.5) - (h - r) as f32
        } else {
            0.0
        };
        for px in 0..w {
            let dx = if px < r {
                rf - (px as f32 + 0.5)
            } else if px >= w - r {
                (px as f32 + 0.5) - (w - r) as f32
            } else {
                0.0
            };
            let dist = (dx * dx + dy * dy).sqrt();
            if dist <= rf + 0.5 {
                let cov = (rf + 0.5 - dist).clamp(0.0, 1.0);
                if cov > 0.01 {
                    let p = rgba(color, (cov * 255.0).round() as u8);
                    let gx = (x + px) as u32;
                    let gy = (y + py) as u32;
                    if let Some(dst) = surface.pixel(gx, gy) {
                        let _ = surface.set_pixel(gx, gy, p.source_over(dst));
                    }
                }
            }
        }
    }
}

fn fill_circle(surface: &mut CpuSurface, cx: f32, cy: f32, r: f32, color: Color) {
    let x0 = (cx - r - 1.0).floor() as i32;
    let x1 = (cx + r + 1.0).ceil() as i32;
    let y0 = (cy - r - 1.0).floor() as i32;
    let y1 = (cy + r + 1.0).ceil() as i32;
    for py in y0..=y1 {
        for px in x0..=x1 {
            let dx = px as f32 + 0.5 - cx;
            let dy = py as f32 + 0.5 - cy;
            let dist = (dx * dx + dy * dy).sqrt();
            let cov = (r + 0.5 - dist).clamp(0.0, 1.0);
            if cov > 0.01 {
                let p = rgba(color, (cov * 255.0).round() as u8);
                if px >= 0 && py >= 0 {
                    if let Some(dst) = surface.pixel(px as u32, py as u32) {
                        let _ = surface.set_pixel(px as u32, py as u32, p.source_over(dst));
                    }
                }
            }
        }
    }
}

/// 26×26 Slate brand emblem (3 slanted gradient bars).
pub fn brand_icon() -> CpuSurface {
    let mut s = CpuSurface::new(PixelDimensions::new(26, 26).unwrap(), Pixel::new(0, 0, 0, 0))
        .unwrap();
    for (row, col) in [(0, 0x56f0c8), (1, 0x52c4ff), (2, 0x7d8aff)] {
        let y0 = 2 + row * 8;
        for py in 0..6 {
            let slant = (2 - row) * 1 + (5 - py) / 3;
            for px in slant..(slant + 21) {
                put(&mut s, px, y0 + py, rgb(col));
            }
        }
    }
    s
}

/// 24×12 three overlapping RGB dots for the Preset selector.
pub fn preset_dots() -> CpuSurface {
    let mut s = CpuSurface::new(PixelDimensions::new(24, 12).unwrap(), Pixel::new(0, 0, 0, 0))
        .unwrap();
    fill_circle(&mut s, 6.0, 6.0, 4.2, 0xf06970);
    fill_circle(&mut s, 12.0, 6.0, 4.2, 0x24b878);
    fill_circle(&mut s, 18.0, 6.0, 4.2, 0x628eff);
    s
}

/// 18×18 sun (in dark mode, switches to light) or moon (in light mode, switches to dark).
pub fn theme_icon(light: bool, ink: Color) -> CpuSurface {
    let mut s = CpuSurface::new(PixelDimensions::new(18, 18).unwrap(), Pixel::new(0, 0, 0, 0))
        .unwrap();
    if light {
        // Crescent moon
        for py in 0..18 {
            for px in 0..18 {
                let x = px as f32 + 0.5;
                let y = py as f32 + 0.5;
                let d1 = ((x - 9.0).powi(2) + (y - 9.0).powi(2)).sqrt();
                let d2 = ((x - 12.2).powi(2) + (y - 6.8).powi(2)).sqrt();
                let cov = (6.4 - d1).clamp(0.0, 1.0) * (d2 - 4.7).clamp(0.0, 1.0);
                if cov > 0.02 {
                    put(&mut s, px, py, rgba(ink, (cov * 255.0).round() as u8));
                }
            }
        }
    } else {
        // Sun with 8 crisp rays
        fill_circle(&mut s, 9.0, 9.0, 3.6, ink);
        for k in 0..8 {
            let a = (k as f32) * std::f32::consts::FRAC_PI_4;
            for step in 55..=80 {
                let r = step as f32 / 10.0;
                let rx = (9.0 + a.cos() * r).round() as i32;
                let ry = (9.0 + a.sin() * r).round() as i32;
                put(&mut s, rx, ry, rgb(ink));
            }
        }
    }
    s
}

/// Calibrated 2:1 landscape preview and a 16-step grayscale ramp.
pub fn preview_surface(scene: &[u32], w: i32, app: &App) -> CpuSurface {
    let c = app.ui.colors();
    let img_h = w / 2;
    let total_h = img_h + 31;
    // Keep the comparison position as a fraction of the original slider range.
    let split = (app.split * w / 454).clamp(1, w - 2);
    let mut s = CpuSurface::new(
        PixelDimensions::new(w as u32, total_h as u32).unwrap(),
        Pixel::new(0, 0, 0, 0),
    )
    .unwrap();
    let lut = preview_lut(app.values, app.current);
    let r = 10.0f32;
    for py in 0..img_h {
        let dy = if (py as f32) < r {
            r - (py as f32 + 0.5)
        } else if py >= img_h - r as i32 {
            (py as f32 + 0.5) - (img_h as f32 - r)
        } else {
            0.0
        };
        for px in 0..w {
            let dx = if (px as f32) < r {
                r - (px as f32 + 0.5)
            } else if px >= w - r as i32 {
                (px as f32 + 0.5) - (w as f32 - r)
            } else {
                0.0
            };
            let dist = (dx * dx + dy * dy).sqrt();
            if dist > r + 0.5 {
                continue;
            }
            let cov = (r + 0.5 - dist).clamp(0.0, 1.0);
            let mut col = scene[(py * w + px) as usize];
            if !app.compare || px >= split {
                col = adjust(&lut, col);
            }
            put(&mut s, px, py, rgba(col, (cov * 255.0).round() as u8));
        }
    }
    if app.compare {
        let sx = split;
        for py in 2..img_h - 2 {
            put(&mut s, sx - 1, py, rgba(0x000000, 120));
            put(&mut s, sx, py, rgb(0xffffff));
            put(&mut s, sx + 1, py, rgba(0x000000, 120));
        }
        fill_circle(&mut s, sx as f32, (img_h / 2) as f32, 9.0, 0xffffff);
        fill_circle(&mut s, sx as f32, (img_h / 2) as f32, 6.0, c.accent);
    }

    // 16-step grayscale calibration ramp below the landscape
    let bar_y = img_h + 9;
    let bar_h = 20;
    let border_px = rgb(c.border);
    fill_rect(&mut s, 0, bar_y - 1, w, bar_h + 2, border_px);
    for i in 0..16 {
        let x0 = 1 + i * (w - 2) / 16;
        let x1 = 1 + (i + 1) * (w - 2) / 16;
        let g = (i * 255 / 15) as u32;
        let base = g << 16 | g << 8 | g;
        for py in bar_y..bar_y + bar_h {
            for px in x0..x1 {
                let col = if app.compare && px < split {
                    base
                } else {
                    adjust(&lut, base)
                };
                put(&mut s, px, py, rgb(col));
            }
        }
        if i > 0 {
            for py in bar_y..bar_y + bar_h {
                put(&mut s, x0, py, border_px);
            }
        }
    }
    s
}

/// 54×34 monitor layout illustration for the Project view.
pub fn monitor_icon(mode: &Mode, ink: Color, bg: Color) -> CpuSurface {
    let mut s = CpuSurface::new(PixelDimensions::new(54, 34).unwrap(), Pixel::new(0, 0, 0, 0))
        .unwrap();
    let monitor = |s: &mut CpuSurface, x: i32, y: i32, w: i32, h: i32| {
        fill_round(s, x, y, w, h, 3, ink);
        fill_round(s, x + 2, y + 2, w - 4, h - 4, 2, bg);
        fill_rect(s, x + w / 2 - 1, y + h, 2, 4, rgb(ink));
        fill_rect(s, x + w / 2 - 6, y + h + 4, 12, 2, rgb(ink));
    };
    match mode {
        Mode::Single { .. } => monitor(&mut s, 8, 2, 38, 25),
        Mode::Mirror => {
            monitor(&mut s, 4, 0, 33, 21);
            monitor(&mut s, 16, 7, 33, 21);
        }
        Mode::Extend => {
            monitor(&mut s, 0, 5, 25, 19);
            monitor(&mut s, 29, 5, 25, 19);
        }
    }
    s
}
