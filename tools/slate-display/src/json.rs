use std::collections::BTreeMap;
use std::fmt;
use std::ops::{Index, IndexMut};

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Array(Vec<Value>),
    Object(BTreeMap<String, Value>),
}

impl Default for Value {
    fn default() -> Self {
        Self::Null
    }
}

#[derive(Debug, Clone)]
pub struct JsonError(String);

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for JsonError {}

static NULL: Value = Value::Null;

impl Value {
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Self::Object(map) => map.get(key),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int(n) => Some(*n as f64),
            Self::Float(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(n) => Some(*n),
            Self::Float(n) if n.fract() == 0.0 && *n >= i64::MIN as f64 && *n <= i64::MAX as f64 => {
                Some(*n as i64)
            }
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        self.as_i64().and_then(|n| u64::try_from(n).ok())
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&BTreeMap<String, Value>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    pub fn is_object(&self) -> bool {
        matches!(self, Self::Object(_))
    }
}

impl Index<&str> for Value {
    type Output = Value;

    fn index(&self, key: &str) -> &Self::Output {
        self.get(key).unwrap_or(&NULL)
    }
}

impl Index<&String> for Value {
    type Output = Value;

    fn index(&self, key: &String) -> &Self::Output {
        self.get(key.as_str()).unwrap_or(&NULL)
    }
}

impl IndexMut<&String> for Value {
    fn index_mut(&mut self, key: &String) -> &mut Self::Output {
        &mut self[key.as_str()]
    }
}

impl Index<usize> for Value {
    type Output = Value;

    fn index(&self, index: usize) -> &Self::Output {
        self.as_array().and_then(|items| items.get(index)).unwrap_or(&NULL)
    }
}

impl IndexMut<&str> for Value {
    fn index_mut(&mut self, key: &str) -> &mut Self::Output {
        if !matches!(self, Self::Object(_)) {
            *self = Self::Object(BTreeMap::new());
        }
        match self {
            Self::Object(map) => map.entry(key.to_owned()).or_insert(Self::Null),
            _ => unreachable!(),
        }
    }
}

impl PartialEq<bool> for Value {
    fn eq(&self, other: &bool) -> bool {
        self.as_bool() == Some(*other)
    }
}

impl PartialEq<str> for Value {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == Some(other)
    }
}

impl PartialEq<&str> for Value {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == Some(*other)
    }
}

impl PartialEq<String> for Value {
    fn eq(&self, other: &String) -> bool {
        self.as_str() == Some(other.as_str())
    }
}

impl From<bool> for Value {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}

impl From<i32> for Value {
    fn from(v: i32) -> Self {
        Self::Int(i64::from(v))
    }
}

impl From<i64> for Value {
    fn from(v: i64) -> Self {
        Self::Int(v)
    }
}

impl From<u64> for Value {
    fn from(v: u64) -> Self {
        match i64::try_from(v) {
            Ok(n) => Self::Int(n),
            Err(_) => Self::Float(v as f64),
        }
    }
}

impl From<usize> for Value {
    fn from(v: usize) -> Self {
        Self::from(v as u64)
    }
}

impl From<f64> for Value {
    fn from(v: f64) -> Self {
        if v.is_finite() { Self::Float(v) } else { Self::Null }
    }
}

impl From<&str> for Value {
    fn from(v: &str) -> Self {
        Self::String(v.to_owned())
    }
}

impl From<String> for Value {
    fn from(v: String) -> Self {
        Self::String(v)
    }
}

impl From<&String> for Value {
    fn from(v: &String) -> Self {
        Self::String(v.clone())
    }
}

impl<T: Into<Value>> From<Option<T>> for Value {
    fn from(v: Option<T>) -> Self {
        match v {
            Some(inner) => inner.into(),
            None => Self::Null,
        }
    }
}

impl<T: Clone + Into<Value>> From<&Option<T>> for Value {
    fn from(v: &Option<T>) -> Self {
        match v {
            Some(inner) => inner.clone().into(),
            None => Self::Null,
        }
    }
}

fn write_escaped(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn format_value(value: &Value, out: &mut String, pretty: bool, depth: usize) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Int(n) => out.push_str(&n.to_string()),
        Value::Float(n) => {
            if !n.is_finite() {
                out.push_str("null");
            } else {
                let s = n.to_string();
                out.push_str(&s);
                if !s.contains('.') && !s.contains('e') && !s.contains('E') {
                    out.push_str(".0");
                }
            }
        }
        Value::String(s) => write_escaped(out, s),
        Value::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                if pretty {
                    out.push('\n');
                    for _ in 0..=depth {
                        out.push_str("  ");
                    }
                }
                format_value(item, out, pretty, depth + 1);
            }
            if pretty {
                out.push('\n');
                for _ in 0..depth {
                    out.push_str("  ");
                }
            }
            out.push(']');
        }
        Value::Object(map) => {
            if map.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push('{');
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                if pretty {
                    out.push('\n');
                    for _ in 0..=depth {
                        out.push_str("  ");
                    }
                }
                write_escaped(out, k);
                out.push(':');
                if pretty {
                    out.push(' ');
                }
                format_value(v, out, pretty, depth + 1);
            }
            if pretty {
                out.push('\n');
                for _ in 0..depth {
                    out.push_str("  ");
                }
            }
            out.push('}');
        }
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = String::new();
        format_value(self, &mut s, false, 0);
        f.write_str(&s)
    }
}

pub fn to_vec_pretty(value: &Value) -> Result<Vec<u8>, JsonError> {
    let mut s = String::new();
    format_value(value, &mut s, true, 0);
    Ok(s.into_bytes())
}

pub fn from_slice(bytes: &[u8]) -> Result<Value, JsonError> {
    let s = std::str::from_utf8(bytes).map_err(|e| JsonError(e.to_string()))?;
    from_str(s)
}

pub fn from_str(input: &str) -> Result<Value, JsonError> {
    let mut parser = Parser { bytes: input.as_bytes(), pos: 0 };
    let value = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(JsonError("trailing characters in JSON".into()));
    }
    Ok(value)
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next_byte(&mut self) -> Result<u8, JsonError> {
        let b = self.peek().ok_or_else(|| JsonError("unexpected end of JSON".into()))?;
        self.pos += 1;
        Ok(b)
    }

    fn parse_value(&mut self) -> Result<Value, JsonError> {
        self.skip_ws();
        match self.peek().ok_or_else(|| JsonError("unexpected end of JSON".into()))? {
            b'n' => self.expect_kw(b"null", Value::Null),
            b't' => self.expect_kw(b"true", Value::Bool(true)),
            b'f' => self.expect_kw(b"false", Value::Bool(false)),
            b'"' => self.parse_string().map(Value::String),
            b'[' => self.parse_array(),
            b'{' => self.parse_object(),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(JsonError("invalid JSON token".into())),
        }
    }

    fn expect_kw(&mut self, kw: &[u8], val: Value) -> Result<Value, JsonError> {
        if self.bytes.get(self.pos..self.pos + kw.len()) == Some(kw) {
            self.pos += kw.len();
            Ok(val)
        } else {
            Err(JsonError("invalid JSON literal".into()))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, JsonError> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| JsonError("truncated unicode escape".into()))?;
        let s = std::str::from_utf8(slice).map_err(|_| JsonError("invalid unicode escape".into()))?;
        let code = u16::from_str_radix(s, 16).map_err(|_| JsonError("invalid unicode escape".into()))?;
        self.pos += 4;
        Ok(code)
    }

    fn parse_string(&mut self) -> Result<String, JsonError> {
        if self.next_byte()? != b'"' {
            return Err(JsonError("expected string".into()));
        }
        let mut out = String::new();
        loop {
            let start = self.pos;
            while let Some(&b) = self.bytes.get(self.pos) {
                if b == b'"' || b == b'\\' || b < 0x20 {
                    break;
                }
                self.pos += 1;
            }
            if self.pos > start {
                let chunk = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|e| JsonError(e.to_string()))?;
                out.push_str(chunk);
            }
            match self.next_byte()? {
                b'"' => return Ok(out),
                b'\\' => match self.next_byte()? {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        let scalar = if (0xD800..=0xDBFF).contains(&code) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err(JsonError("unpaired surrogate".into()));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(JsonError("invalid low surrogate".into()));
                            }
                            0x10000 + (((u32::from(code) - 0xD800) << 10) | (u32::from(low) - 0xDC00))
                        } else {
                            u32::from(code)
                        };
                        let ch = char::from_u32(scalar).ok_or_else(|| JsonError("invalid scalar".into()))?;
                        out.push(ch);
                    }
                    _ => return Err(JsonError("invalid string escape".into())),
                },
                _ => return Err(JsonError("control character in string".into())),
            }
        }
    }

    fn parse_array(&mut self) -> Result<Value, JsonError> {
        self.pos += 1;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Value::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.next_byte()? {
                b',' => continue,
                b']' => return Ok(Value::Array(items)),
                _ => return Err(JsonError("expected ',' or ']'".into())),
            }
        }
    }

    fn parse_object(&mut self) -> Result<Value, JsonError> {
        self.pos += 1;
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Value::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.next_byte()? != b':' {
                return Err(JsonError("expected ':'".into()));
            }
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.next_byte()? {
                b',' => continue,
                b'}' => return Ok(Value::Object(map)),
                _ => return Err(JsonError("expected ',' or '}'".into())),
            }
        }
    }

    fn parse_number(&mut self) -> Result<Value, JsonError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(JsonError("invalid number".into())),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(JsonError("invalid decimal".into()));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(JsonError("invalid exponent".into()));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| JsonError("invalid number".into()))?;
        if !is_float {
            if let Ok(n) = raw.parse::<i64>() {
                return Ok(Value::Int(n));
            }
        }
        let f = raw.parse::<f64>().map_err(|_| JsonError("invalid float".into()))?;
        if !f.is_finite() {
            return Err(JsonError("non-finite float".into()));
        }
        Ok(Value::Float(f))
    }
}

pub trait ToJson {
    fn to_json(&self) -> Value;
}

impl ToJson for Value {
    fn to_json(&self) -> Value {
        self.clone()
    }
}

impl ToJson for bool {
    fn to_json(&self) -> Value {
        Value::Bool(*self)
    }
}

impl ToJson for i32 {
    fn to_json(&self) -> Value {
        Value::Int(i64::from(*self))
    }
}

impl ToJson for i64 {
    fn to_json(&self) -> Value {
        Value::Int(*self)
    }
}

impl ToJson for u64 {
    fn to_json(&self) -> Value {
        Value::from(*self)
    }
}

impl ToJson for usize {
    fn to_json(&self) -> Value {
        Value::from(*self)
    }
}

impl ToJson for f64 {
    fn to_json(&self) -> Value {
        Value::from(*self)
    }
}

impl ToJson for str {
    fn to_json(&self) -> Value {
        Value::String(self.to_owned())
    }
}

impl ToJson for String {
    fn to_json(&self) -> Value {
        Value::String(self.clone())
    }
}

impl<T: ToJson + ?Sized> ToJson for &T {
    fn to_json(&self) -> Value {
        (*self).to_json()
    }
}

impl<T: ToJson> ToJson for Option<T> {
    fn to_json(&self) -> Value {
        match self {
            Some(inner) => inner.to_json(),
            None => Value::Null,
        }
    }
}

#[macro_export]
macro_rules! json {
    (null) => {
        $crate::json::Value::Null
    };
    (true) => {
        $crate::json::Value::Bool(true)
    };
    (false) => {
        $crate::json::Value::Bool(false)
    };
    ([]) => {
        $crate::json::Value::Array(::std::vec::Vec::new())
    };
    ([ $($elem:tt),+ $(,)? ]) => {
        $crate::json::Value::Array(::std::vec![ $( $crate::json!($elem) ),+ ])
    };
    ({}) => {
        $crate::json::Value::Object(::std::collections::BTreeMap::new())
    };
    ({ $($tt:tt)+ }) => {{
        let mut map = ::std::collections::BTreeMap::new();
        $crate::json_object!(map () $($tt)+);
        $crate::json::Value::Object(map)
    }};
    ($other:expr) => {
        $crate::json::ToJson::to_json(&($other))
    };
}

#[macro_export]
macro_rules! json_object {
    ($map:ident () ) => {};
    ($map:ident ($key:expr) : null $(, $($rest:tt)*)?) => {
        $map.insert(($key).into(), $crate::json::Value::Null);
        $( $crate::json_object!($map () $($rest)*); )?
    };
    ($map:ident ($key:expr) : true $(, $($rest:tt)*)?) => {
        $map.insert(($key).into(), $crate::json::Value::Bool(true));
        $( $crate::json_object!($map () $($rest)*); )?
    };
    ($map:ident ($key:expr) : false $(, $($rest:tt)*)?) => {
        $map.insert(($key).into(), $crate::json::Value::Bool(false));
        $( $crate::json_object!($map () $($rest)*); )?
    };
    ($map:ident ($key:expr) : [ $($arr:tt)* ] $(, $($rest:tt)*)?) => {
        $map.insert(($key).into(), $crate::json!([ $($arr)* ]));
        $( $crate::json_object!($map () $($rest)*); )?
    };
    ($map:ident ($key:expr) : { $($obj:tt)* } $(, $($rest:tt)*)?) => {
        $map.insert(($key).into(), $crate::json!({ $($obj)* }));
        $( $crate::json_object!($map () $($rest)*); )?
    };
    ($map:ident ($key:expr) : $val:expr $(, $($rest:tt)*)?) => {
        $map.insert(($key).into(), $crate::json::ToJson::to_json(&($val)));
        $( $crate::json_object!($map () $($rest)*); )?
    };
    ($map:ident () $key:tt : $($rest:tt)+) => {
        $crate::json_object!($map ($key) : $($rest)+);
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_macro_semantics() {
        let opt_some: Option<String> = Some("abc".into());
        let opt_none: Option<String> = None;
        let v = json!({
            "op": "route",
            "running": true,
            "steps": 8,
            "gamma": 1.03,
            "some": opt_some,
            "none": opt_none,
            "nested": [{"name": "App \"One\"\n", "ok": false}],
        });
        assert_eq!(v["op"], "route");
        assert_eq!(v["running"], true);
        assert_eq!(v["steps"].as_i64(), Some(8));
        assert_eq!(v["gamma"].as_f64(), Some(1.03));
        assert_eq!(v["some"], "abc");
        assert_eq!(v["none"], Value::Null);
        assert_eq!(v["missing"], Value::Null);

        let pretty = to_vec_pretty(&v).unwrap();
        let parsed = from_slice(&pretty).unwrap();
        assert_eq!(parsed, v);
        assert_eq!(from_str(&v.to_string()).unwrap(), v);
        assert_eq!(
            from_str("\"\\u03b3 \\ud83d\\ude80\"").unwrap().as_str(),
            Some("γ 🚀")
        );
    }
}
