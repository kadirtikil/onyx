//! Model names and version labels (PLAN §3.1).
//!
//! Both become directory names in the store, so both are checked before they touch the filesystem: a name or version
//! can never contain a path separator, `..`, or anything a shell or another OS would trip over.

use std::cmp::Ordering;
use std::fmt;
use std::str::FromStr;

use crate::Error;

/// A model's name: `[a-z0-9][a-z0-9_-]{0,63}`, for example `sentiment` or `minilm-l6`. `runtime` is taken: the store
/// keeps ONNX Runtime itself in that directory.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ModelName(String);

impl ModelName {
    /// The longest allowed name.
    pub const MAX_LEN: usize = 64;

    /// Names the store uses for itself.
    pub const RESERVED: [&'static str; 1] = [crate::runtime::STORE_DIR];

    /// Checks `name` and wraps it.
    pub fn new(name: impl Into<String>) -> Result<Self, Error> {
        let name = name.into();
        if Self::RESERVED.contains(&name.as_str()) {
            return Err(Error::InvalidName {
                name,
                rule: "`runtime` is reserved: the store keeps ONNX Runtime in that directory",
            });
        }
        let mut chars = name.chars();
        let valid_first = chars
            .next()
            .is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit());
        let valid_rest = chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-');
        if valid_first && valid_rest && name.len() <= Self::MAX_LEN {
            Ok(Self(name))
        } else {
            Err(Error::InvalidName {
                name,
                rule: "a model name is 1 to 64 characters of a-z, 0-9, `_` and `-`, starting with a letter or digit",
            })
        }
    }

    /// The name as a string.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ModelName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl FromStr for ModelName {
    type Err = Error;

    fn from_str(name: &str) -> Result<Self, Error> {
        Self::new(name)
    }
}

impl TryFrom<&str> for ModelName {
    type Error = Error;

    fn try_from(name: &str) -> Result<Self, Error> {
        Self::new(name)
    }
}

/// A version label: `[A-Za-z0-9][A-Za-z0-9._+-]{0,63}`, for example `1.2.0` or `2024-06-01`.
///
/// Labels are free-form. When two labels both parse as semver they order as semver (`1.10.0` > `1.9.0`); a semver
/// label orders above one that isn't; otherwise they order as strings.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Version {
    label: String,
    semver: Option<semver::Version>,
}

impl Version {
    /// The longest allowed label.
    pub const MAX_LEN: usize = 64;

    /// Checks `label` and wraps it.
    pub fn new(label: impl Into<String>) -> Result<Self, Error> {
        let label = label.into();
        let mut chars = label.chars();
        let valid_first = chars.next().is_some_and(|c| c.is_ascii_alphanumeric());
        let valid_rest = chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '+' | '-'));
        if !valid_first || !valid_rest || label.len() > Self::MAX_LEN || label.contains("..") {
            return Err(Error::InvalidName {
                name: label,
                rule: "a version is 1 to 64 characters of A-Z, a-z, 0-9, `.`, `_`, `+` and `-`, starting with a \
                       letter or digit, without `..`",
            });
        }
        let semver = semver::Version::parse(&label).ok();
        Ok(Self { label, semver })
    }

    /// The label as written.
    pub fn as_str(&self) -> &str {
        &self.label
    }

    /// The label as semver, when it is one.
    pub fn semver(&self) -> Option<&semver::Version> {
        self.semver.as_ref()
    }
}

impl Ord for Version {
    fn cmp(&self, other: &Self) -> Ordering {
        match (&self.semver, &other.semver) {
            (Some(a), Some(b)) => a.cmp(b).then_with(|| self.label.cmp(&other.label)),
            (Some(_), None) => Ordering::Greater,
            (None, Some(_)) => Ordering::Less,
            (None, None) => self.label.cmp(&other.label),
        }
    }
}

impl PartialOrd for Version {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.label)
    }
}

impl FromStr for Version {
    type Err = Error;

    fn from_str(label: &str) -> Result<Self, Error> {
        Self::new(label)
    }
}

impl TryFrom<&str> for Version {
    type Error = Error;

    fn try_from(label: &str) -> Result<Self, Error> {
        Self::new(label)
    }
}

macro_rules! string_serde {
    ($type:ty) => {
        impl serde::Serialize for $type {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serializer.serialize_str(self.as_str())
            }
        }

        impl<'de> serde::Deserialize<'de> for $type {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                let raw = String::deserialize(deserializer)?;
                Self::new(raw).map_err(serde::de::Error::custom)
            }
        }
    };
}

string_serde!(ModelName);
string_serde!(Version);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_names() {
        for good in ["sentiment", "minilm-l6", "a", "0", "bge_small", &"a".repeat(64)] {
            assert!(ModelName::new(good).is_ok(), "{good} should be valid");
        }
        for bad in [
            "",
            "Sentiment",
            "-a",
            "_a",
            "a/b",
            "..",
            "a.b",
            "a b",
            &"a".repeat(65),
            "runtime",
        ] {
            assert!(ModelName::new(bad).is_err(), "{bad} should be invalid");
        }
    }

    #[test]
    fn version_labels() {
        for good in ["1.0.0", "2024-06-01", "v2", "1.0.0-rc.1+build.5", "latest"] {
            assert!(Version::new(good).is_ok(), "{good} should be valid");
        }
        for bad in ["", ".1", "-1", "1/2", "1..2", "1 2", "1\\2", &"1".repeat(65)] {
            assert!(Version::new(bad).is_err(), "{bad} should be invalid");
        }
    }

    #[test]
    fn version_order() {
        let v = |s: &str| Version::new(s).unwrap();
        assert!(v("1.10.0") > v("1.9.0"));
        assert!(v("1.0.0") > v("1.0.0-rc.1"));
        assert!(v("0.0.1") > v("zzz"), "semver orders above free labels");
        assert!(v("2024-06-02") > v("2024-06-01"));
    }

    #[test]
    fn serde_checks_on_the_way_in() {
        let name: ModelName = serde_json::from_str("\"sentiment\"").unwrap();
        assert_eq!(serde_json::to_string(&name).unwrap(), "\"sentiment\"");
        assert!(serde_json::from_str::<ModelName>("\"../etc\"").is_err());
        assert!(serde_json::from_str::<Version>("\"1/2\"").is_err());
    }
}
