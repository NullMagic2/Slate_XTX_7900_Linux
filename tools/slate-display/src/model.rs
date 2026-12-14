use super::{DEFAULTS, Failure, LIMITS, Settings};
use crate::json::{self as serde_json, Value};
use std::{
    env, fs,
    io::{BufRead, BufReader, Write},
    path::PathBuf,
    process::{Child, ChildStdout, Command, Stdio},
};

const KEYS: [&str; 6] = ["brightness", "contrast", "gamma", "red", "green", "blue"];
pub const PRESETS: [(&str, Settings); 4] = [
    ("Natural", DEFAULTS),
    ("Warm evening", [84, 98, 103, 100, 89, 74]),
    ("Cool daylight", [100, 103, 100, 91, 97, 105]),
    ("Cinema", [96, 112, 96, 104, 99, 95]),
];

pub fn settings_json(values: Settings) -> Value {
    let mut object = json!({});
    for (i, key) in KEYS.iter().enumerate() {
        object[*key] = if i == 2 {
            json!(values[i] as f64 / 100.)
        } else {
            json!(values[i])
        };
    }
    object
}
fn parse_settings(object: &Value) -> Option<Settings> {
    let mut values = DEFAULTS;
    for (i, key) in KEYS.iter().enumerate() {
        let value = object[*key].as_f64()? * if i == 2 { 100. } else { 1. };
        let [lo, hi] = LIMITS[i];
        if !(lo as f64..=hi as f64).contains(&value) {
            return None;
        }
        values[i] = value.round() as i32;
    }
    Some(values)
}

pub struct Device {
    pub id: String,
    pub name: String,
    pub details: String,
    pub reason: String,
}
pub struct Bridge {
    child: Child,
    reader: BufReader<ChildStdout>,
}
impl Bridge {
    pub fn open() -> Result<Self, Failure> {
        let installed = env::current_exe()?.with_file_name("backend.py");
        let path = env::var_os("SLATE_DISPLAY_BACKEND")
            .map(PathBuf::from)
            .or_else(|| installed.is_file().then_some(installed))
            // cargo run supplies the source directory at runtime.
            .or_else(|| {
                env::var_os("CARGO_MANIFEST_DIR").map(|dir| PathBuf::from(dir).join("backend.py"))
            })
            .ok_or("Slate Display backend.py is missing. Please reinstall the package.")?;
        let mut child = Command::new("/usr/bin/python3")
            .arg(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let reader = BufReader::new(child.stdout.take().unwrap());
        Ok(Self { child, reader })
    }
    pub fn request(&mut self, req: Value) -> Result<Value, Failure> {
        writeln!(
            self.child.stdin.as_mut().ok_or("Backend unavailable")?,
            "{req}"
        )?;
        let mut line = String::new();
        if self.reader.read_line(&mut line)? == 0 {
            return Err("Cannot reach the desktop color service.".into());
        }
        let reply: Value = serde_json::from_str(&line)?;
        if let Some(msg) = reply["error"].as_str() {
            return Err(msg.into());
        }
        Ok(reply
            .get("result")
            .ok_or("Invalid display response")?
            .clone())
    }
    pub fn devices(&mut self) -> Result<Vec<Device>, Failure> {
        let list = self.request(json!({"op":"list"}))?;
        let mut items = vec![];
        for item in list.as_array().ok_or("Invalid monitor list")? {
            let Some(id) = item["id"].as_str() else {
                continue;
            };
            let reason = if item["available"] == true {
                ""
            } else {
                item["reason"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .unwrap_or("Color adjustment unavailable")
            };
            items.push(Device {
                id: id.to_owned(),
                name: item["name"].as_str().unwrap_or("Display").into(),
                details: item["description"].as_str().unwrap_or("").into(),
                reason: reason.into(),
            });
        }
        Ok(items)
    }
    pub fn current(&mut self, id: &str) -> Result<Settings, Failure> {
        parse_settings(&self.request(json!({"op":"current","id":id}))?)
            .ok_or_else(|| "Invalid color settings".into())
    }
}
impl Drop for Bridge {
    fn drop(&mut self) {
        // EOF triggers rollback in the helper, including during window-manager shutdown.
        self.child.stdin.take();
        let _ = self.child.wait();
    }
}

pub fn profile_path() -> Result<PathBuf, Failure> {
    let base = env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| env::var_os("HOME").map(|p| PathBuf::from(p).join(".config")))
        .ok_or("No user configuration directory")?;
    Ok(base.join("slate-display/profiles.json"))
}
pub type Profiles = Vec<(String, Settings)>;
pub fn load_profiles() -> Result<Profiles, Failure> {
    let mut names = PRESETS
        .iter()
        .map(|(s, v)| (s.to_string(), *v))
        .collect::<Vec<_>>();
    let bytes = match fs::read(profile_path()?) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(names),
        Err(e) => return Err(e.into()),
    };
    let object: Value = serde_json::from_slice(&bytes)?;
    for (name, value) in object.as_object().ok_or("Invalid saved profiles")? {
        names.push((
            name.clone(),
            parse_settings(value).ok_or("Invalid saved profile values")?,
        ))
    }
    Ok(names)
}
pub fn store_profiles(names: &Profiles) -> Result<(), Failure> {
    let mut saved = json!({});
    for (name, v) in names.iter().skip(PRESETS.len()) {
        saved[name] = settings_json(*v)
    }
    let path = profile_path()?;
    fs::create_dir_all(path.parent().unwrap())?;
    let temp = path.with_extension(format!("{}.tmp", std::process::id()));
    let mut f = fs::File::create_new(&temp)?;
    f.write_all(&serde_json::to_vec_pretty(&saved)?)?;
    f.sync_all()?;
    fs::rename(temp, path)?;
    Ok(())
}

/// Approximate the requested curves within the preview, cancelling the already
/// applied correction as far as possible when the monitor has clipped colors.
pub fn preview_lut(values: Settings, current: Settings) -> [[u8; 256]; 3] {
    fn transform(v: f64, s: Settings, ch: usize) -> f64 {
        (((v - 0.5) * s[1] as f64 / 100. + 0.5)
            .clamp(0., 1.)
            .powf(100. / s[2] as f64)
            * s[0] as f64
            * s[ch + 3] as f64
            / 10000.)
            .clamp(0., 1.)
    }
    std::array::from_fn(|ch| {
        let actual: [f64; 256] = std::array::from_fn(|i| transform(i as f64 / 255., current, ch));
        std::array::from_fn(|i| {
            if current == values {
                return i as u8;
            }
            let v = transform(i as f64 / 255., values, ch);
            let k = actual.partition_point(|x| *x < v).min(255);
            if k > 0 && (v - actual[k - 1]).abs() < (actual[k] - v).abs() {
                (k - 1) as u8
            } else {
                k as u8
            }
        })
    })
}
pub fn adjust(lut: &[[u8; 256]; 3], c: u32) -> u32 {
    let index = |s: u32| ((c >> s) & 255) as usize;
    (lut[0][index(16)] as u32) << 16 | (lut[1][index(8)] as u32) << 8 | lut[2][index(0)] as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn profile_round_trip() {
        for (_, v) in PRESETS {
            assert_eq!(parse_settings(&settings_json(v)), Some(v));
        }
    }
    #[test]
    fn calibration_is_not_doubled() {
        for (_, v) in PRESETS {
            let lut = preview_lut(v, v);
            assert_eq!(adjust(&lut, 0x7b25ff), 0x7b25ff);
        }
    }
    #[test]
    fn brightness_and_gains() {
        let lut = preview_lut([80, 100, 100, 50, 100, 0], DEFAULTS);
        assert_eq!(adjust(&lut, 0xffffff), 0x66cc00);
    }
}
