//! Zero-bloat command-line parsing: `--flag value`, `--flag=value`,
//! `--bool-flag`, and `-x value` single-letter aliases (llama.cpp style).
//! No dependencies.
//!
//! Which options take a **value** and which are **boolean flags** is
//! declared per subcommand (`VALUE_KEYS` / `BOOL_KEYS`), so `--temp -1.5`
//! works (a declared value option consumes the next token even when it
//! starts with `-`). Unknown options are rejected with the valid list.

use std::collections::HashMap;

/// Parsed command line for one subcommand.
#[derive(Debug)]
pub struct Args {
    /// Subcommand (`run` / `bench` / `ppl` / `convert` / `info`).
    pub cmd: String,
    /// `--key value` / `--key=value` / `-k value` options.
    opts: HashMap<String, String>,
    /// Boolean flags (`--embed-q8`, `--cache-f16`, …).
    flags: Vec<String>,
}

impl Args {
    /// Parse `argv[1..]` against the subcommand's option grammar.
    /// Both key lists are dash-stripped names (`"top-k"`, `"m"`, …).
    pub fn parse(
        argv: &[String],
        value_keys: &[&str],
        bool_keys: &[&str],
    ) -> Result<Self, String> {
        if argv.is_empty() {
            return Err("no subcommand given (run | bench | ppl | convert | info)".into());
        }
        let cmd = argv[0].clone();
        let mut opts: HashMap<String, String> = HashMap::new();
        let mut flags: Vec<String> = Vec::new();
        let known = |k: &str| value_keys.contains(&k) || bool_keys.contains(&k);
        let mut i = 1usize;
        while i < argv.len() {
            let a = &argv[i];
            if !a.starts_with('-') || a.len() < 2 {
                return Err(format!("unexpected positional argument '{a}'"));
            }
            let body = if let Some(b) = a.strip_prefix("--") {
                b
            } else {
                &a[1..]
            };
            let (key, inline_val) = match body.split_once('=') {
                Some((k, v)) => (k.to_string(), Some(v.to_string())),
                None => (body.to_string(), None),
            };
            if !known(&key) {
                let mut all: Vec<&str> = value_keys.iter().chain(bool_keys.iter()).copied().collect();
                all.sort_unstable();
                return Err(format!(
                    "unknown option '--{key}' for '{cmd}' (valid: {})",
                    all.join(", ")
                ));
            }
            if let Some(v) = inline_val {
                if v.is_empty() {
                    return Err(format!("empty value for --{key}"));
                }
                if !value_keys.contains(&key.as_str()) {
                    return Err(format!("--{key} is a boolean flag (no value)"));
                }
                opts.insert(key, v);
                i += 1;
                continue;
            }
            if value_keys.contains(&key.as_str()) {
                let Some(v) = argv.get(i + 1) else {
                    return Err(format!("missing value for --{key}"));
                };
                if v.is_empty() {
                    return Err(format!("empty value for --{key}"));
                }
                opts.insert(key, v.clone());
                i += 2;
                continue;
            }
            flags.push(key);
            i += 1;
        }
        Ok(Self { cmd, opts, flags })
    }

    /// Value of a declared value option.
    pub fn get(&self, key: &str) -> Option<&str> {
        self.opts.get(key).map(|s| s.as_str())
    }
    /// First present of the given aliases (e.g. `["m", "model"]`).
    pub fn get_any(&self, keys: &[&str]) -> Option<&str> {
        keys.iter().find_map(|k| self.get(k))
    }
    /// Boolean flag present?
    pub fn flag(&self, key: &str) -> bool {
        self.flags.iter().any(|f| f == key)
    }
    /// Required option or error mentioning it.
    pub fn req(&self, key: &str) -> Result<String, String> {
        self.get(key)
            .map(|s| s.to_string())
            .ok_or_else(|| format!("missing required option --{key}"))
    }

    // ---- typed getters ------------------------------------------------------

    pub fn usize_or(&self, keys: &[&str], default: usize) -> Result<usize, String> {
        match self.get_any(keys) {
            None => Ok(default),
            Some(v) => v
                .parse::<usize>()
                .map_err(|_| format!("invalid integer '{v}' for --{}", keys[0])),
        }
    }
    pub fn u32_or(&self, keys: &[&str], default: u32) -> Result<u32, String> {
        match self.get_any(keys) {
            None => Ok(default),
            Some(v) => v
                .parse::<u32>()
                .map_err(|_| format!("invalid u32 '{v}' for --{}", keys[0])),
        }
    }
    pub fn u64_or(&self, keys: &[&str], default: u64) -> Result<u64, String> {
        match self.get_any(keys) {
            None => Ok(default),
            Some(v) => v
                .parse::<u64>()
                .map_err(|_| format!("invalid u64 '{v}' for --{}", keys[0])),
        }
    }
    pub fn f32_or(&self, keys: &[&str], default: f32) -> Result<f32, String> {
        match self.get_any(keys) {
            None => Ok(default),
            Some(v) => v
                .parse::<f32>()
                .map_err(|_| format!("invalid number '{v}' for --{}", keys[0])),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VALUES: &[&str] = &["m", "temp", "top-k"];
    const BOOLS: &[&str] = &["cache-f16", "verbose"];

    fn sv(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn parses_flags_and_values() {
        let a = Args::parse(
            &sv(&["run", "-m", "x.lbit", "--temp", "0.7", "--top-k=40", "--cache-f16"]),
            VALUES,
            BOOLS,
        )
        .unwrap();
        assert_eq!(a.cmd, "run");
        assert_eq!(a.get("m"), Some("x.lbit"));
        assert_eq!(a.get("temp"), Some("0.7"));
        assert_eq!(a.get("top-k"), Some("40"));
        assert!(a.flag("cache-f16"));
        assert!(!a.flag("verbose"));
        assert!(a.get("threads").is_none());
    }

    #[test]
    fn negative_values_are_still_values() {
        // `temp` is declared value-taking → consumes "-1" as its value.
        let a = Args::parse(&sv(&["run", "-m", "x.lbit", "--temp", "-1"]), VALUES, BOOLS).unwrap();
        assert_eq!(a.get("temp"), Some("-1"));
    }

    #[test]
    fn rejects_positionals_unknowns_and_missing_values() {
        assert!(Args::parse(&[], VALUES, BOOLS).is_err());
        assert!(Args::parse(&sv(&["run", "stray"]), VALUES, BOOLS).is_err());
        assert!(Args::parse(&sv(&["run", "--m="]), VALUES, BOOLS).is_err());
        assert!(Args::parse(&sv(&["run", "--bogus"]), VALUES, BOOLS)
            .unwrap_err()
            .contains("unknown option '--bogus'"));
        assert!(Args::parse(&sv(&["run", "--temp"]), VALUES, BOOLS)
            .unwrap_err()
            .contains("missing value"));
        // Boolean flag given a value inline → error.
        assert!(Args::parse(&sv(&["run", "--verbose=1"]), VALUES, BOOLS)
            .unwrap_err()
            .contains("boolean flag"));
    }

    #[test]
    fn typed_getters() {
        let a = Args::parse(
            &sv(&["bench", "-m", "x", "--temp", "0.5", "--top-k", "40"]),
            VALUES,
            BOOLS,
        )
        .unwrap();
        assert_eq!(a.f32_or(&["temp"], 0.0).unwrap(), 0.5);
        assert_eq!(a.u32_or(&["top-k"], 0).unwrap(), 40);
        assert_eq!(a.usize_or(&["missing"], 9).unwrap(), 9);
        assert_eq!(a.req("m").unwrap(), "x");
        assert!(a.req("tokenizer").is_err());
    }
}
