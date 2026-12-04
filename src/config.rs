//! Runtime configuration, read from the environment (see docs/contract-rag.md).

use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

use crate::embed::DEFAULT_EMBED_TIMEOUT;

/// An agent waiting on a search is better told to fall back to grep than left hanging.
const DEFAULT_QUERY_TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum ConfigError {
    #[error("{var}={value:?} is invalid: {reason}")]
    Invalid {
        var: &'static str,
        value: String,
        reason: String,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// Read-only mount of the target repository (`RAG_REPO_PATH`).
    pub repo_path: PathBuf,
    /// Ref that is indexed by default (`RAG_BASE_REF`).
    pub base_ref: GitRef,
    /// Ollama base URL (`RAG_EMBED_URL`).
    pub embed_url: String,
    /// Ollama embedding model (`RAG_EMBED_MODEL`).
    pub embed_model: String,
    /// Embedding width; probed from the model when unset (`RAG_EMBED_DIMS`).
    pub embed_dims: Option<usize>,
    /// Longest one embedding request may take (`RAG_EMBED_TIMEOUT_SECS`).
    pub embed_timeout: Duration,
    /// Longest a tool call waits for the backends (`RAG_QUERY_TIMEOUT_SECS`).
    pub query_timeout: Duration,
    /// Qdrant gRPC URL (`QDRANT_URL`).
    pub qdrant_url: String,
    /// `owner/name` of the repository; falls back to the directory name (`RAG_REPO_SLUG`).
    pub repo_slug: String,
    /// Listen address (`RAG_LISTEN`).
    pub listen: SocketAddr,
    /// Host headers the MCP endpoint accepts (`RAG_ALLOWED_HOSTS`, comma separated).
    pub allowed_hosts: Vec<String>,
    /// Build the index at startup (`RAG_INDEX_ON_START`).
    pub index_on_start: bool,
    /// Files larger than this are not indexed (`RAG_MAX_FILE_BYTES`).
    pub max_file_bytes: u64,
    /// Texts per embedding request (`RAG_EMBED_BATCH`).
    pub embed_batch: usize,
    /// Chunk size range in characters (`RAG_CHUNK_MIN_CHARS`, `RAG_CHUNK_MAX_CHARS`).
    pub chunk_min_chars: usize,
    pub chunk_max_chars: usize,
}

impl Config {
    pub fn from_env() -> Result<Self, ConfigError> {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    /// Reads configuration through `lookup`, so tests need not touch the process environment.
    pub fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Result<Self, ConfigError> {
        let get = |key: &str| lookup(key).filter(|v| !v.trim().is_empty());

        let repo_path = PathBuf::from(get("RAG_REPO_PATH").unwrap_or_else(|| "/repo".into()));
        let base_ref = get("RAG_BASE_REF").unwrap_or_else(|| "origin/main".into());
        let base_ref = GitRef::parse("RAG_BASE_REF", base_ref)?;

        let embed_url = get("RAG_EMBED_URL")
            .unwrap_or_else(|| "http://host.docker.internal:11434".into())
            .trim_end_matches('/')
            .to_owned();
        let embed_model = get("RAG_EMBED_MODEL").unwrap_or_else(|| "bge-m3".into());
        let embed_dims = parse_opt::<usize>("RAG_EMBED_DIMS", get("RAG_EMBED_DIMS"))?;
        if embed_dims == Some(0) {
            return Err(invalid("RAG_EMBED_DIMS", "0", "must be positive"));
        }

        let seconds = |var, default| -> Result<Duration, ConfigError> {
            let value = parse_opt::<u64>(var, get(var))?.map_or(default, Duration::from_secs);
            if value.is_zero() {
                return Err(invalid(var, "0", "must be positive"));
            }
            Ok(value)
        };
        let embed_timeout = seconds("RAG_EMBED_TIMEOUT_SECS", DEFAULT_EMBED_TIMEOUT)?;
        let query_timeout = seconds("RAG_QUERY_TIMEOUT_SECS", DEFAULT_QUERY_TIMEOUT)?;

        let qdrant_url = get("QDRANT_URL").unwrap_or_else(|| "http://qdrant:6334".into());

        let repo_slug = get("RAG_REPO_SLUG").unwrap_or_else(|| {
            repo_path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "repo".into())
        });

        let listen_raw = get("RAG_LISTEN").unwrap_or_else(|| "0.0.0.0:8080".into());
        let listen = listen_raw
            .parse()
            .map_err(|e| invalid("RAG_LISTEN", &listen_raw, &format!("{e}")))?;

        let allowed_hosts = get("RAG_ALLOWED_HOSTS")
            .unwrap_or_else(|| "rag,localhost,127.0.0.1".into())
            .split(',')
            .map(|h| h.trim().to_owned())
            .filter(|h| !h.is_empty())
            .collect();

        let index_on_start = match get("RAG_INDEX_ON_START").as_deref() {
            None => true,
            Some("1" | "true" | "yes") => true,
            Some("0" | "false" | "no") => false,
            Some(other) => {
                return Err(invalid(
                    "RAG_INDEX_ON_START",
                    other,
                    "expected true or false",
                ));
            }
        };

        let max_file_bytes = parse_opt::<u64>("RAG_MAX_FILE_BYTES", get("RAG_MAX_FILE_BYTES"))?
            .unwrap_or(512 * 1024);
        let embed_batch =
            parse_opt::<usize>("RAG_EMBED_BATCH", get("RAG_EMBED_BATCH"))?.unwrap_or(32);
        if embed_batch == 0 {
            return Err(invalid("RAG_EMBED_BATCH", "0", "must be positive"));
        }
        let chunk_min_chars =
            parse_opt::<usize>("RAG_CHUNK_MIN_CHARS", get("RAG_CHUNK_MIN_CHARS"))?.unwrap_or(400);
        let chunk_max_chars =
            parse_opt::<usize>("RAG_CHUNK_MAX_CHARS", get("RAG_CHUNK_MAX_CHARS"))?.unwrap_or(1800);
        if chunk_min_chars == 0 || chunk_min_chars > chunk_max_chars {
            return Err(invalid(
                "RAG_CHUNK_MIN_CHARS",
                &chunk_min_chars.to_string(),
                "must be positive and not above RAG_CHUNK_MAX_CHARS",
            ));
        }

        Ok(Self {
            repo_path,
            base_ref,
            embed_url,
            embed_model,
            embed_dims,
            embed_timeout,
            query_timeout,
            qdrant_url,
            repo_slug,
            listen,
            allowed_hosts,
            index_on_start,
            max_file_bytes,
            embed_batch,
            chunk_min_chars,
            chunk_max_chars,
        })
    }
}

/// `{repo_slug}__{embed_model}__{dims}`, restricted to `[a-z0-9_-]`.
/// A different embedding model or width therefore always gets a fresh collection.
pub fn collection_name(repo_slug: &str, embed_model: &str, dims: usize) -> String {
    format!("{}__{}__{dims}", sanitize(repo_slug), sanitize(embed_model))
}

fn sanitize(raw: &str) -> String {
    let mapped: String = raw
        .chars()
        .map(|c| match c {
            c if c.is_ascii_alphanumeric() || c == '-' => c.to_ascii_lowercase(),
            _ => '_',
        })
        .collect();
    match mapped.trim_matches('_') {
        "" => "x".to_owned(),
        trimmed => trimmed.to_owned(),
    }
}

/// A ref name that is safe to hand to git: it cannot be mistaken for an option and carries no
/// whitespace or control characters. Whether it resolves is for the repository to say.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GitRef(String);

impl GitRef {
    pub fn parse(var: &'static str, value: String) -> Result<Self, ConfigError> {
        let reject = |reason| Err(invalid(var, &value, reason));
        if value.is_empty() || value.len() > 255 {
            return reject("must be 1..=255 characters");
        }
        if value.starts_with('-') {
            return reject("must not start with '-'");
        }
        if value.chars().any(|c| c.is_control() || c.is_whitespace()) {
            return reject("must not contain whitespace or control characters");
        }
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for GitRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

fn parse_opt<T: std::str::FromStr>(
    var: &'static str,
    value: Option<String>,
) -> Result<Option<T>, ConfigError>
where
    T::Err: std::fmt::Display,
{
    value
        .map(|v| {
            v.trim()
                .parse::<T>()
                .map_err(|e| invalid(var, &v, &e.to_string()))
        })
        .transpose()
}

fn invalid(var: &'static str, value: &str, reason: &str) -> ConfigError {
    ConfigError::Invalid {
        var,
        value: value.to_owned(),
        reason: reason.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn config(pairs: &[(&str, &str)]) -> Result<Config, ConfigError> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        Config::from_lookup(|k| map.get(k).cloned())
    }

    #[test]
    fn defaults_match_the_contract() {
        let c = config(&[]).unwrap();
        assert_eq!(c.repo_path, PathBuf::from("/repo"));
        assert_eq!(c.base_ref.as_str(), "origin/main");
        assert_eq!(c.qdrant_url, "http://qdrant:6334");
        assert_eq!(c.listen, "0.0.0.0:8080".parse().unwrap());
        assert_eq!(c.repo_slug, "repo");
        assert_eq!(c.allowed_hosts, vec!["rag", "localhost", "127.0.0.1"]);
        assert!(c.index_on_start);
        assert_eq!(c.max_file_bytes, 512 * 1024);
        assert_eq!(c.embed_timeout, Duration::from_secs(120));
        assert_eq!(c.query_timeout, Duration::from_secs(15));
    }

    #[test]
    fn empty_values_fall_back_to_defaults() {
        let c = config(&[("RAG_BASE_REF", "  "), ("RAG_REPO_SLUG", "")]).unwrap();
        assert_eq!(c.base_ref.as_str(), "origin/main");
    }

    #[test]
    fn invalid_values_are_rejected_with_the_variable_name() {
        let err = config(&[("RAG_EMBED_DIMS", "abc")]).unwrap_err();
        assert!(matches!(
            err,
            ConfigError::Invalid {
                var: "RAG_EMBED_DIMS",
                ..
            }
        ));
        assert!(config(&[("RAG_BASE_REF", "--upload-pack=x")]).is_err());
        assert!(config(&[("RAG_INDEX_ON_START", "maybe")]).is_err());
        assert!(config(&[("RAG_EMBED_TIMEOUT_SECS", "0")]).is_err());
        assert!(config(&[("RAG_QUERY_TIMEOUT_SECS", "0")]).is_err());
        assert!(config(&[("RAG_CHUNK_MIN_CHARS", "5000")]).is_err());
    }

    #[test]
    fn collection_names_are_sanitized_and_carry_model_and_width() {
        assert_eq!(
            collection_name("lsfera/agentic-dev", "bge-m3:latest", 1024),
            "lsfera_agentic-dev__bge-m3_latest__1024"
        );
        assert_eq!(collection_name("///", "", 8), "x__x__8");
    }
}
