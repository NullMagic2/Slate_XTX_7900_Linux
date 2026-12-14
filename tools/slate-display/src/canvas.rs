// HexTk software graphics and cached, shaped system text. No GPU is needed to recover a bad setting.
use hex_toolkit::{
    CpuSurface, PixelDimensions, PixelRect, ProfiledColor, Renderer, RgbProfile,
    RgbaPixel as Pixel,
    text_attributes::TextFontDescription,
    text_layout::{ItemizedTextLine, ItemizedTextLineOptions},
    text_run::{MissingGlyphPolicy, TextShapingConfig},
    vector_path::PathPoint,
    vector_render::{VectorCoverage, VectorScene},
};
use std::collections::HashMap;

pub type Color = u32;
pub fn rgb(c: Color) -> Pixel {
    Pixel::new((c >> 16) as u8, (c >> 8) as u8, c as u8, 255)
}
pub fn mix(a: Color, b: Color, t: f32) -> Color {
    let t = t.clamp(0., 1.);
    let channel = |s: u32| {
        let v = ((a >> s) & 255) as f32;
        ((v + (((b >> s) & 255) as f32 - v) * t + 0.5) as Color) << s
    };
    channel(16) | channel(8) | channel(0)
}

pub struct Fonts {
    map: hex_toolkit::font_chooser::FontMap,
    renderer: Renderer,
    cache: HashMap<(String, i32, bool, Color), CpuSurface>,
}

impl Fonts {
    pub fn new() -> Self {
        Self {
            map: hex_toolkit::system_fonts::default_font_map(),
            renderer: Renderer::software(),
            cache: HashMap::new(),
        }
    }
    fn raster(&mut self, text: &str, size: i32, bold: bool, c: Color) -> &CpuSurface {
        if self.cache.len() > 480 {
            self.cache.clear()
        }
        self.cache
            .entry((text.into(), size, bold, c))
            .or_insert_with(|| {
                let desc = TextFontDescription {
                    family: Some("Sans".into()),
                    weight: if bold { 700 } else { 400 },
                    ..Default::default()
                };
                // Render at twice the physical resolution and resolve only glyph coverage.
                // The result is cached by device pixel size, preserving sharp 1x and 2x text.
                let mut options = ItemizedTextLineOptions::new(
                    PathPoint::new(2., 2.).unwrap(),
                    (size * 2) as f64,
                );
                options.missing_glyphs = MissingGlyphPolicy::Notdef;
                let line = ItemizedTextLine::from_text(
                    &self.map,
                    &desc,
                    text,
                    options,
                    &TextShapingConfig::new(*b"Latn"),
                )
                .unwrap();
                let fills = line
                    .vector_fills(
                        Default::default(),
                        ProfiledColor::from_pixel(rgb(c), RgbProfile::Srgb),
                    )
                    .unwrap();
                let w = (line.width() / 2.).ceil() as u32 + 3;
                let h = (line.height() / 2.).ceil() as u32 + 3;
                let dims = PixelDimensions::new(w * 2, h * 2).unwrap();
                let coverage = self
                    .renderer
                    .render_vector(
                        &VectorScene::prepare(
                            dims,
                            Pixel::TRANSPARENT,
                            RgbProfile::Srgb,
                            VectorCoverage::FourSamples,
                            &fills,
                        )
                        .unwrap(),
                    )
                    .unwrap()
                    .surface;
                let mut raster =
                    CpuSurface::new(PixelDimensions::new(w, h).unwrap(), Pixel::TRANSPARENT)
                        .unwrap();
                let pixels = coverage.pixels();
                for y in 0..h {
                    for x in 0..w {
                        let top = (y * 2 * w * 2 + x * 2) as usize;
                        let bottom = top + (w * 2) as usize;
                        let sum = u16::from(pixels[top].alpha)
                            + u16::from(pixels[top + 1].alpha)
                            + u16::from(pixels[bottom].alpha)
                            + u16::from(pixels[bottom + 1].alpha);
                        if sum > 0 {
                            let mut ink = rgb(c);
                            ink.alpha = ((sum + 2) / 4) as u8;
                            raster.set_pixel(x, y, ink).unwrap();
                        }
                    }
                }
                raster
            })
    }
}

pub struct Canvas<'a> {
    pub surface: CpuSurface,
    pub fonts: &'a mut Fonts,
    pub density: i32,
}
impl Canvas<'_> {
    fn fill(&mut self, x: i32, y: i32, w: i32, h: i32, c: Color) {
        if w > 0 && h > 0 {
            self.surface.fill_rect(
                PixelRect::new(x.into(), y.into(), w as u32, h as u32).unwrap(),
                rgb(c),
            );
        }
    }
    pub fn rect(&mut self, x: i32, y: i32, w: i32, h: i32, c: Color) {
        let d = self.density;
        self.fill(x * d, y * d, w * d, h * d, c);
    }
    pub fn tint(&mut self, x: i32, y: i32, w: i32, h: i32, c: Pixel) {
        let d = self.density;
        if w > 0 && h > 0 {
            self.surface.composite_rect(
                PixelRect::new(
                    (x * d).into(),
                    (y * d).into(),
                    (w * d) as u32,
                    (h * d) as u32,
                )
                .unwrap(),
                c,
            );
        }
    }
    pub fn tint_round(&mut self, x: i32, y: i32, w: i32, h: i32, r: i32, c: Pixel) {
        let d = self.density;
        self.tint_round_physical(x * d, y * d, w * d, h * d, r * d, c);
    }
    fn tint_round_physical(&mut self, x: i32, y: i32, w: i32, h: i32, r: i32, c: Pixel) {
        if w <= 0 || h <= 0 || c.alpha == 0 {
            return;
        }
        let r = r.max(0).min(w / 2).min(h / 2);
        if h > 2 * r {
            self.surface.composite_rect(
                PixelRect::new(x.into(), (y + r).into(), w as u32, (h - 2 * r) as u32).unwrap(),
                c,
            );
        }
        for row in 0..r {
            let a = r as f32 - ((r * r) as f32 - (r as f32 - row as f32 - 0.5).powi(2)).sqrt();
            let offset = a.ceil() as i32;
            let span = w - 2 * offset;
            let edge_alpha = ((c.alpha as f32) * (offset as f32 - a)).round() as u8;
            for yy in [y + row, y + h - 1 - row] {
                if span > 0 {
                    self.surface.composite_rect(
                        PixelRect::new((x + offset).into(), yy.into(), span as u32, 1).unwrap(),
                        c,
                    );
                }
                if edge_alpha > 0 {
                    let mut edge = c;
                    edge.alpha = edge_alpha;
                    for xx in [x + offset - 1, x + w - offset] {
                        if xx >= 0 && yy >= 0 {
                            if let Some(bg) = self.surface.pixel(xx as u32, yy as u32) {
                                let _ = self.surface.set_pixel(xx as u32, yy as u32, edge.source_over(bg));
                            }
                        }
                    }
                }
            }
        }
    }
    pub fn round(&mut self, x: i32, y: i32, w: i32, h: i32, r: i32, c: Color) {
        let d = self.density;
        self.round_physical(x * d, y * d, w * d, h * d, r * d, c)
    }
    fn round_physical(&mut self, x: i32, y: i32, w: i32, h: i32, r: i32, c: Color) {
        let r = r.min(w / 2).min(h / 2);
        self.fill(x, y + r, w, h - 2 * r, c);
        for row in 0..r {
            let a = r as f32 - ((r * r) as f32 - (r as f32 - row as f32 - 0.5).powi(2)).sqrt();
            let offset = a.ceil() as i32;
            for yy in [y + row, y + h - 1 - row] {
                self.fill(x + offset, yy, w - 2 * offset, 1, c);
                for xx in [x + offset - 1, x + w - offset] {
                    if let Some(bg) = self.surface.pixel(xx as u32, yy as u32) {
                        let mut fg = rgb(c);
                        fg.alpha = ((offset as f32 - a) * 255.) as u8;
                        let _ = self
                            .surface
                            .set_pixel(xx as u32, yy as u32, fg.source_over(bg));
                    }
                }
            }
        }
    }
    pub fn dot(&mut self, x: i32, y: i32, r: i32, c: Color) {
        self.round(x - r, y - r, r * 2, r * 2, r, c)
    }
    pub fn line(&mut self, x: i32, y: i32, xx: i32, yy: i32, c: Color) {
        let d = self.density;
        let steps = ((xx - x).abs().max((yy - y).abs()) * d).max(1);
        for i in 0..=steps {
            self.round_physical(
                (x - 1) * d + (xx - x) * i * d / steps,
                (y - 1) * d + (yy - y) * i * d / steps,
                2 * d,
                2 * d,
                d,
                c,
            )
        }
    }
    pub fn text_width(&mut self, s: &str, size: i32, color: Color) -> i32 {
        if s.is_empty() { return 0; }
        let w = self.fonts.raster(s, size * self.density, false, color).dimensions().width();
        (w as i32 - 3) / self.density
    }
    // Text coordinates refer to the optical middle of the line.
    pub fn text(&mut self, x: i32, y: i32, s: &str, size: i32, bold: bool, c: Color, align: i32) {
        if s.is_empty() {
            return;
        }
        let d = self.density;
        let raster = self.fonts.raster(s, size * d, bold, c);
        let dims = raster.dimensions();
        let _ = self.surface.blit(
            raster,
            dims.bounds(),
            (x * d - align * dims.width() as i32 / 2) as i64,
            (y * d - dims.height() as i32 / 2) as i64,
        );
    }

    /// Keep full text wherever possible. Reduce by at most two logical pixels,
    /// then shorten by measured glyph advances instead of assuming ASCII widths.
    #[allow(clippy::too_many_arguments)]
    pub fn text_fit(
        &mut self,
        x: i32,
        y: i32,
        s: &str,
        size: i32,
        bold: bool,
        c: Color,
        align: i32,
        max_width: i32,
    ) {
        if s.is_empty() || max_width <= 0 {
            return;
        }
        let d = self.density;
        let limit = (max_width * d) as u32;
        let mut font_size = size;
        let min_size = (size - 2).max(10);
        let label: String = s.chars().take(160).collect();
        loop {
            if self
                .fonts
                .raster(&label, font_size * d, bold, c)
                .dimensions()
                .width()
                <= limit
            {
                self.text(x, y, &label, font_size, bold, c, align);
                return;
            }
            if font_size <= min_size {
                break;
            }
            font_size -= 1;
        }
        let original = label;
        let mut lo = 0;
        let mut hi = original.chars().count();
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            let candidate = format!("{}…", original.chars().take(mid).collect::<String>());
            if self
                .fonts
                .raster(&candidate, font_size * d, bold, c)
                .dimensions()
                .width()
                <= limit
            {
                lo = mid
            } else {
                hi = mid - 1
            }
        }
        let clipped = format!("{}…", original.chars().take(lo).collect::<String>());
        self.text(x, y, &clipped, font_size, bold, c, align);
    }
}
