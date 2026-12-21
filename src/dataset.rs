use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TestCase {
    pub id: String,
    #[serde(default)]
    pub system_prompt: Option<String>,
    pub input: String,
    #[serde(default)]
    pub must_contain: Vec<String>,
    #[serde(default)]
    pub rubric: Option<String>,
}

pub fn load_jsonl(path: &Path) -> Result<Vec<TestCase>> {
    let file = File::open(path)
        .with_context(|| format!("failed to open dataset file: {}", path.display()))?;
    let reader = BufReader::new(file);

    let mut cases = Vec::new();
    for (idx, line_res) in reader.lines().enumerate() {
        let line_num = idx + 1;
        let line = line_res
            .with_context(|| format!("failed reading line {line_num} of {}", path.display()))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let case: TestCase = serde_json::from_str(trimmed).with_context(|| {
            format!("invalid JSON on line {line_num} of {}", path.display())
        })?;
        cases.push(case);
    }

    if cases.is_empty() {
        bail!("dataset '{}' contains no test cases", path.display());
    }
    Ok(cases)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    #[test]
    fn loads_valid_jsonl_and_skips_blank_lines() {
        let mut tmp = NamedTempFile::new().unwrap();
        writeln!(
            tmp,
            r#"{{"id":"c1","input":"hello","must_contain":["world"]}}"#
        )
        .unwrap();
        writeln!(tmp).unwrap();
        writeln!(
            tmp,
            r#"{{"id":"c2","system_prompt":"Be brief","input":"2+2?"}}"#
        )
        .unwrap();

        let cases = load_jsonl(tmp.path()).unwrap();
        assert_eq!(cases.len(), 2);
        assert_eq!(cases[0].id, "c1");
        assert_eq!(cases[0].must_contain, vec!["world"]);
        assert_eq!(cases[1].system_prompt.as_deref(), Some("Be brief"));
    }
}
