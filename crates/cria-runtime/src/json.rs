//! JSON as Python's `json.dumps` writes it. Models saw their tools in this form during training.

use serde::Serialize;
use serde_json::Value;
use serde_json::ser::{Formatter, Serializer};
use std::io::{Result, Write};

struct Python;

impl Formatter for Python {
    fn begin_array_value<W: ?Sized + Write>(&mut self, w: &mut W, first: bool) -> Result<()> {
        w.write_all(if first { b"" } else { b", " })
    }

    fn begin_object_key<W: ?Sized + Write>(&mut self, w: &mut W, first: bool) -> Result<()> {
        w.write_all(if first { b"" } else { b", " })
    }

    fn begin_object_value<W: ?Sized + Write>(&mut self, w: &mut W) -> Result<()> {
        w.write_all(b": ")
    }

    fn write_f64<W: ?Sized + Write>(&mut self, w: &mut W, value: f64) -> Result<()> {
        let size = value.abs();
        if size == 0.0 || (1e-4..1e16).contains(&size) {
            return write!(w, "{value:?}");
        }
        let text = format!("{value:e}");
        let (digits, exponent) = text.split_once('e').expect("scientific notation");
        let exponent: i32 = exponent.parse().expect("a number");
        write!(w, "{digits}e{exponent:+03}")
    }
}

/// `json.dumps(value, ensure_ascii=False)`
pub(crate) fn python_json(value: &Value) -> String {
    let mut out = Vec::new();
    let mut serializer = Serializer::with_formatter(&mut out, Python);
    value.serialize(&mut serializer).expect("plain data");
    String::from_utf8(out).expect("JSON is UTF-8")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Expected strings come from Python 3.13.
    #[test]
    fn matches_python() {
        let same = [
            "1.0",
            "100000.0",
            "1e+16",
            "1.5e+20",
            "0.0001",
            "1e-05",
            "1e-07",
            "1e+100",
            "123456789.125",
            "-0.0",
            "12345678901234567890",
            "0.1",
            "{\"b\": \"é\u{2028}\u{7f}\\u0001\\\"\\\\/\\n\\t\\b\\f\", \"a\": [1, {\"c\": null}], \"d\": {}, \"e\": []}",
        ];
        for text in same {
            assert_eq!(python_json(&serde_json::from_str(text).unwrap()), text);
        }
        assert_eq!(
            python_json(&serde_json::from_str("[1e5,1E16]").unwrap()),
            "[100000.0, 1e+16]"
        );
    }
}
