use crate::config::ChecksConfig;
use crate::dataset::TestCase;
use anyhow::{Context, Result};
use jsonschema::Validator;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeterministicCheckResult {
    pub passed: bool,
    pub schema_valid: bool,
    pub missing_fields: Vec<String>,
    pub missing_entities: Vec<String>,
    pub errors: Vec<String>,
}

pub struct DeterministicVerifier {
    schema: Option<Validator>,
    required_fields: Vec<String>,
}

impl DeterministicVerifier {
    pub fn from_config(cfg: &ChecksConfig) -> Result<Self> {
        let schema = match &cfg.json_schema {
            Some(path) => {
                let raw = fs::read_to_string(path).with_context(|| {
                    format!("failed to read JSON schema file: {}", path.display())
                })?;
                let schema_val: Value = serde_json::from_str(&raw).with_context(|| {
                    format!("invalid JSON in schema file: {}", path.display())
                })?;
                let compiled = jsonschema::validator_for(&schema_val).with_context(|| {
                    format!("failed to compile JSON schema: {}", path.display())
                })?;
                Some(compiled)
            }
            None => None,
        };

        Ok(Self {
            schema,
            required_fields: cfg.required_fields.clone(),
        })
    }

    pub fn verify(&self, case: &TestCase, output: &str) -> DeterministicCheckResult {
        let mut errors = Vec::new();
        let mut missing_fields = Vec::new();
        let mut schema_valid = true;

        let needs_json = self.schema.is_some() || !self.required_fields.is_empty();
        if needs_json {
            match serde_json::from_str::<Value>(output.trim()) {
                Ok(parsed) => {
                    if let Some(validator) = &self.schema {
                        for err in validator.iter_errors(&parsed) {
                            schema_valid = false;
                            errors.push(format!("schema: {err}"));
                        }
                    }

                    if !self.required_fields.is_empty() {
                        if let Some(obj) = parsed.as_object() {
                            for field in &self.required_fields {
                                if !obj.contains_key(field) {
                                    missing_fields.push(field.clone());
                                }
                            }
                        } else {
                            schema_valid = false;
                            errors.push("expected top-level JSON object for required_fields".to_string());
                        }
                    }
                }
                Err(e) => {
                    schema_valid = false;
                    errors.push(format!("invalid JSON: {e}"));
                }
            }
        }

        let lower = output.to_lowercase();
        let missing_entities: Vec<String> = case
            .must_contain
            .iter()
            .filter(|needle| !lower.contains(&needle.to_lowercase()))
            .cloned()
            .collect();

        let passed = schema_valid && missing_fields.is_empty() && missing_entities.is_empty();

        DeterministicCheckResult {
            passed,
            schema_valid,
            missing_fields,
            missing_entities,
            errors,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    #[test]
    fn validates_json_schema_and_required_fields() {
        let mut schema_file = NamedTempFile::new().unwrap();
        write!(
            schema_file,
            r#"{{"type":"object","required":["summary"],"properties":{{"summary":{{"type":"string"}}}}}}"#
        )
        .unwrap();

        let cfg = ChecksConfig {
            json_schema: Some(schema_file.path().to_path_buf()),
            required_fields: vec!["summary".to_string()],
        };
        let verifier = DeterministicVerifier::from_config(&cfg).unwrap();
        let case = TestCase {
            id: "t1".into(),
            system_prompt: None,
            input: "test".into(),
            must_contain: vec!["ok".into()],
            rubric: None,
        };

        let ok_res = verifier.verify(&case, r#"{"summary":"all ok"}"#);
        assert!(ok_res.passed);
        assert!(ok_res.schema_valid);

        let bad_res = verifier.verify(&case, "Not JSON at all");
        assert!(!bad_res.passed);
        assert!(!bad_res.schema_valid);
        assert!(!bad_res.errors.is_empty());
    }
}
