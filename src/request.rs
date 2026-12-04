//! Caller input, parsed at the boundary into types the core can trust.
//!
//! The front ends turn wire input into these before calling [`crate::service::Service`], so
//! the core has no invalid-argument cases to handle.

use globset::{GlobBuilder, GlobMatcher};

use crate::contract::{DEFAULT_K, Lang, MAX_K, MAX_QUERY_CHARS, SearchCodeInput};

const MAX_GLOB_BYTES: usize = 512;
const MAX_ID_BYTES: usize = 128;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("invalid argument: {0}")]
pub struct InvalidArgument(String);

/// A valid `search_code` call.
#[derive(Debug, Clone)]
pub struct SearchRequest {
    pub(crate) query: String,
    pub(crate) k: usize,
    pub(crate) glob: Option<GlobMatcher>,
    pub(crate) lang: Option<Lang>,
}

impl TryFrom<SearchCodeInput> for SearchRequest {
    type Error = InvalidArgument;

    fn try_from(input: SearchCodeInput) -> Result<Self, Self::Error> {
        let query = input.query.trim();
        if query.is_empty() {
            return Err(invalid("query must not be empty"));
        }
        if query.chars().count() > MAX_QUERY_CHARS {
            return Err(invalid(format!(
                "query must be at most {MAX_QUERY_CHARS} characters"
            )));
        }
        let k = input.k.unwrap_or(DEFAULT_K);
        if !(1..=MAX_K).contains(&k) {
            return Err(invalid(format!("k must be between 1 and {MAX_K}")));
        }
        Ok(Self {
            query: query.to_owned(),
            k: k as usize,
            glob: input.path_glob.as_deref().map(compile_glob).transpose()?,
            lang: input.lang,
        })
    }
}

/// A well-formed chunk id. Whether such a chunk exists is for the index to say.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkId(pub(crate) String);

impl TryFrom<String> for ChunkId {
    type Error = InvalidArgument;

    fn try_from(id: String) -> Result<Self, Self::Error> {
        let id = id.trim();
        if id.is_empty() || id.len() > MAX_ID_BYTES {
            return Err(invalid(format!("id must be 1..={MAX_ID_BYTES} characters")));
        }
        Ok(Self(id.to_owned()))
    }
}

fn invalid(reason: impl Into<String>) -> InvalidArgument {
    InvalidArgument(reason.into())
}

fn compile_glob(pattern: &str) -> Result<GlobMatcher, InvalidArgument> {
    let pattern = pattern.trim().trim_start_matches("./");
    if pattern.is_empty() || pattern.len() > MAX_GLOB_BYTES {
        return Err(invalid(format!(
            "path_glob must be 1..={MAX_GLOB_BYTES} characters"
        )));
    }
    // gitignore-style: a pattern without '/' matches the file name at any depth.
    let pattern = if pattern.contains('/') {
        pattern.to_owned()
    } else {
        format!("**/{pattern}")
    };
    GlobBuilder::new(&pattern)
        .literal_separator(true)
        .build()
        .map(|g| g.compile_matcher())
        .map_err(|e| invalid(format!("path_glob: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn globs_follow_gitignore_conventions() {
        let g = compile_glob("src/**/*.rs").unwrap();
        assert!(g.is_match("src/a/b.rs"));
        assert!(g.is_match("src/b.rs"));
        assert!(!g.is_match("tests/b.rs"));
        let name_only = compile_glob("*.md").unwrap();
        assert!(name_only.is_match("docs/adr/0001.md"));
        assert!(name_only.is_match("README.md"));
        let dir = compile_glob("docs/adr/**").unwrap();
        assert!(dir.is_match("docs/adr/0001.md"));
        assert!(!compile_glob("src/*.rs").unwrap().is_match("src/a/b.rs"));
        assert!(compile_glob("").is_err());
        assert!(compile_glob("src/[").is_err());
    }
}
