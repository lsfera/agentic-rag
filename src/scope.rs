//! Which files are indexed (docs/contract-rag.md, "Index scope").

use crate::contract::Lang;

/// Directories that hold vendored, generated or build output anywhere in the tree.
const EXCLUDED_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    "dist",
    "bin",
    "obj",
    "vendor",
    ".venv",
    "venv",
    "__pycache__",
    ".next",
    "coverage",
];

/// Markdown files indexed at the repository root, besides everything under `docs/`.
const ROOT_DOCS: &[&str] = &["GLOSSARY.md", "CLAUDE.md", "AGENTS.md", "README.md"];

/// Classifies a repository-relative path (forward slashes). `None` means "not indexed".
pub fn classify(path: &str) -> Option<Lang> {
    if path.is_empty() || path.starts_with('/') {
        return None;
    }
    let mut parts = path.split('/').collect::<Vec<_>>();
    let file = parts.pop()?;
    if parts.iter().any(|dir| EXCLUDED_DIRS.contains(dir)) {
        return None;
    }
    if file.ends_with(".min.js") || file.ends_with(".min.mjs") {
        return None;
    }
    let ext = file.rsplit_once('.').map(|(_, e)| e)?;
    match ext {
        "rs" => Some(Lang::Rust),
        "ts" | "tsx" | "mts" | "cts" => Some(Lang::Typescript),
        "js" | "jsx" | "mjs" | "cjs" => Some(Lang::Javascript),
        "py" => Some(Lang::Python),
        "go" => Some(Lang::Go),
        "cs" => Some(Lang::Csharp),
        "md" => {
            let at_root = parts.is_empty();
            let under_docs = parts.first() == Some(&"docs");
            if under_docs || (at_root && ROOT_DOCS.contains(&file)) {
                Some(Lang::Markdown)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// True when the bytes look binary (a NUL byte in the first 8 KiB, as git decides).
pub fn is_probably_binary(bytes: &[u8]) -> bool {
    bytes.iter().take(8000).any(|&b| b == 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_files_map_to_their_language() {
        assert_eq!(classify("src/lib.rs"), Some(Lang::Rust));
        assert_eq!(classify("web/app.tsx"), Some(Lang::Typescript));
        assert_eq!(classify("web/app.mjs"), Some(Lang::Javascript));
        assert_eq!(classify("tool/main.py"), Some(Lang::Python));
        assert_eq!(classify("cmd/x/main.go"), Some(Lang::Go));
        assert_eq!(classify("Api/Program.cs"), Some(Lang::Csharp));
    }

    #[test]
    fn markdown_is_limited_to_docs_and_root_agent_files() {
        assert_eq!(classify("docs/adr/0001-x.md"), Some(Lang::Markdown));
        assert_eq!(classify("GLOSSARY.md"), Some(Lang::Markdown));
        assert_eq!(classify("CLAUDE.md"), Some(Lang::Markdown));
        assert_eq!(classify("README.md"), Some(Lang::Markdown));
        assert_eq!(classify("src/README.md"), None);
        assert_eq!(classify("CHANGELOG.md"), None);
    }

    #[test]
    fn vendored_generated_and_unknown_files_are_excluded() {
        assert_eq!(classify("target/debug/build.rs"), None);
        assert_eq!(classify("web/node_modules/x/index.js"), None);
        assert_eq!(classify("Api/obj/Debug/Gen.cs"), None);
        assert_eq!(classify("static/app.min.js"), None);
        assert_eq!(classify("Cargo.lock"), None);
        assert_eq!(classify("package-lock.json"), None);
        assert_eq!(classify("Makefile"), None);
        assert_eq!(classify(""), None);
    }

    #[test]
    fn binary_detection_looks_for_nul() {
        assert!(is_probably_binary(b"abc\0def"));
        assert!(!is_probably_binary(b"fn main() {}\n"));
    }
}
