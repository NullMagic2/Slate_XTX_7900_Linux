// Stable language tags in the preferences file. The menu always uses native names.
use crate::{Failure, canvas::Canvas, json::{self as serde_json, Value}};
use std::sync::OnceLock;
use std::{env, fs};

pub const LANGS: [(&str, &str); 5] = [
    ("en", "English"),
    ("el", "Ελληνικά"),
    ("es", "Español"),
    ("pt-BR", "Português (Brasil)"),
    ("pt-PT", "Português (Portugal)"),
];

#[derive(Clone, Copy, Default)]
pub struct Preferences {
    pub lang: usize,
    pub light: bool,
}

impl Preferences {
    pub fn load() -> Self {
        let settings: Value = crate::model::profile_path()
            .ok()
            .and_then(|p| fs::read(p.with_file_name("appearance.json")).ok())
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or_default();
        let locale = ["LC_ALL", "LC_MESSAGES", "LANG"]
            .into_iter()
            .filter_map(|k| env::var(k).ok())
            .find(|v| !v.is_empty())
            .unwrap_or_default();
        let language = settings["language"]
            .as_str()
            .unwrap_or(&locale)
            .split('.')
            .next()
            .unwrap_or("")
            .replace('_', "-")
            .to_lowercase();
        let lang = match language.split('-').next().unwrap_or("") {
            "el" => 1,
            "es" => 2,
            "pt" if language == "pt-br" => 3,
            "pt" => 4,
            _ => 0,
        };
        Self {
            lang,
            light: settings["light"].as_bool().unwrap_or(false),
        }
    }
    pub fn save(self) -> Result<(), Failure> {
        let path = crate::model::profile_path()?.with_file_name("appearance.json");
        fs::create_dir_all(path.parent().unwrap())?;
        let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
        fs::write(
            &tmp,
            serde_json::to_vec_pretty(&json!({"language":LANGS[self.lang].0,"light":self.light}))?,
        )?;
        fs::rename(tmp, path)?;
        Ok(())
    }
    pub fn tr(self, s: &str) -> &str {
        if self.lang == 0 {
            return s;
        }
        translations().get(s).map_or(s, |line| line[self.lang - 1])
    }
    pub fn colors(self) -> Colors {
        if self.light { LIGHT } else { DARK }
    }
}
fn translations() -> &'static std::collections::HashMap<&'static str, [&'static str; 4]> {
    static TABLE: OnceLock<std::collections::HashMap<&str, [&str; 4]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        include_str!("languages.txt")
            .lines()
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(|l| {
                let mut parts = l.split('|');
                (
                    parts.next().unwrap(),
                    std::array::from_fn(|_| parts.next().expect("Missing translation")),
                )
            })
            .collect()
    })
}

#[derive(Clone, Copy)]
pub struct Colors {
    pub bg: u32,
    pub panel: u32,
    pub border: u32,
    pub text: u32,
    pub muted: u32,
    pub accent: u32,
    pub button: u32,
    pub selected: u32,
    pub warning: u32,
    pub track: u32,
    pub channels: [u32; 3],
    pub on_accent: u32,
}
const DARK: Colors = Colors {
    bg: 0x12161e,
    panel: 0x1a202b,
    border: 0x323c4d,
    text: 0xf5f7fd,
    muted: 0xb1bfd1,
    accent: 0x73ebce,
    button: 0x283242,
    selected: 0x27544f,
    warning: 0xffa397,
    track: 0x414e62,
    channels: [0xff8188, 0x68e5a0, 0x83b1ff],
    on_accent: 0x101721,
};
const LIGHT: Colors = Colors {
    bg: 0xeff3f8,
    panel: 0xffffff,
    border: 0xd0dae5,
    text: 0x15243b,
    muted: 0x495c73,
    accent: 0x007560,
    button: 0xe7edf5,
    selected: 0xd2f4e9,
    warning: 0xad252d,
    track: 0xd4dfeb,
    channels: [0xc5334b, 0x107544, 0x255dc7],
    on_accent: 0xffffff,
};

macro_rules! sizes {
    ($name:literal) => {
        [
            include_bytes!(concat!("../assets/flags/", $name, "24.png")).as_slice(),
            include_bytes!(concat!("../assets/flags/", $name, "48.png")).as_slice(),
            include_bytes!(concat!("../assets/flags/", $name, "72.png")).as_slice(),
        ]
    };
}
const FLAGS: [[&[u8]; 3]; 5] = [
    sizes!("gb"),
    sizes!("gr"),
    sizes!("es"),
    sizes!("br"),
    sizes!("pt"),
];
pub fn flag(p: &mut Canvas, index: usize, x: i32, y: i32) {
    static ICONS: OnceLock<Vec<Vec<hex_toolkit::png::DecodedPng>>> = OnceLock::new();
    let icons = ICONS.get_or_init(|| {
        FLAGS
            .iter()
            .map(|row| {
                row.iter()
                    .map(|png| {
                        hex_toolkit::png::decode_png_rgba(
                            png,
                            hex_toolkit::png::PngDecodeOptions::pixbuf(),
                        )
                        .expect("Bundled flag")
                    })
                    .collect()
            })
            .collect()
    });
    let scale = p.density;
    let image = &icons[index][scale as usize - 1];
    let width = image.dimensions().width() as i32;
    for (n, &pixel) in image.pixels().iter().enumerate() {
        let px = (x * scale + n as i32 % width) as u32;
        let py = (y * scale + n as i32 / width) as u32;
        if let Some(bg) = p.surface.pixel(px, py) {
            let _ = p.surface.set_pixel(px, py, pixel.source_over(bg));
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_languages_are_complete() {
        let mut keys = std::collections::HashSet::new();
        for line in include_str!("languages.txt")
            .lines()
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
        {
            let parts: Vec<_> = line.split('|').collect();
            assert_eq!(parts.len(), 5, "{line}");
            assert!(parts.iter().all(|x| !x.is_empty()));
            assert!(keys.insert(parts[0]));
            for (lang, label) in parts.iter().enumerate() {
                assert_eq!(Preferences { lang, light: false }.tr(parts[0]), *label);
            }
        }
    }
    #[test]
    fn flag_icons_decode_at_each_scale() {
        for sizes in FLAGS {
            for (i, png) in sizes.iter().enumerate() {
                let d = hex_toolkit::png::decode_png_rgba(
                    png,
                    hex_toolkit::png::PngDecodeOptions::pixbuf(),
                )
                .unwrap()
                .dimensions();
                assert_eq!(
                    (d.width(), d.height()),
                    (24 * (i + 1) as u32, 18 * (i + 1) as u32)
                );
            }
        }
    }
}
