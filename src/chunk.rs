//! Splits files into retrieval chunks: tree-sitter for code, Markdown structure for docs.

use std::collections::HashMap;

use sha2::{Digest, Sha256};
use text_splitter::{ChunkConfig, CodeSplitter, MarkdownSplitter, TextSplitter};

use crate::contract::Lang;

/// A unit of retrieval: a contiguous line range of one file at one commit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chunk {
    /// Stable for a given (path, content, occurrence in file).
    pub id: String,
    pub path: String,
    pub lang: Lang,
    pub start_line: u32,
    pub end_line: u32,
    pub symbol: Option<String>,
    pub content: String,
}

#[derive(Debug, thiserror::Error)]
#[error("tree-sitter grammar for {grammar} is incompatible: {source}")]
pub struct ChunkerError {
    grammar: &'static str,
    #[source]
    source: text_splitter::CodeSplitterError,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Grammar {
    Rust,
    Typescript,
    Tsx,
    Javascript,
    Python,
    Go,
    Csharp,
}

pub struct Chunker {
    sizes: (usize, usize),
    code: HashMap<Grammar, CodeSplitter<text_splitter::Characters>>,
    markdown: MarkdownSplitter<text_splitter::Characters>,
    text: TextSplitter<text_splitter::Characters>,
}

impl Chunker {
    /// Chunks hold between `min_chars` and `max_chars` characters where the structure allows.
    pub fn new(min_chars: usize, max_chars: usize) -> Result<Self, ChunkerError> {
        let config = || ChunkConfig::new(min_chars..max_chars);
        let grammars: [(Grammar, &'static str, tree_sitter_language::LanguageFn); 7] = [
            (Grammar::Rust, "rust", tree_sitter_rust::LANGUAGE),
            (
                Grammar::Typescript,
                "typescript",
                tree_sitter_typescript::LANGUAGE_TYPESCRIPT,
            ),
            (Grammar::Tsx, "tsx", tree_sitter_typescript::LANGUAGE_TSX),
            (
                Grammar::Javascript,
                "javascript",
                tree_sitter_javascript::LANGUAGE,
            ),
            (Grammar::Python, "python", tree_sitter_python::LANGUAGE),
            (Grammar::Go, "go", tree_sitter_go::LANGUAGE),
            (Grammar::Csharp, "csharp", tree_sitter_c_sharp::LANGUAGE),
        ];
        let code = grammars
            .into_iter()
            .map(|(grammar, name, language)| {
                CodeSplitter::new(language, config())
                    .map(|splitter| (grammar, splitter))
                    .map_err(|source| ChunkerError {
                        grammar: name,
                        source,
                    })
            })
            .collect::<Result<HashMap<_, _>, _>>()?;
        Ok(Self {
            sizes: (min_chars, max_chars),
            code,
            markdown: MarkdownSplitter::new(config()),
            text: TextSplitter::new(config()),
        })
    }

    /// The configured `(min_chars, max_chars)`.
    pub fn sizes(&self) -> (usize, usize) {
        self.sizes
    }

    /// Splits `text` (the content of `path`) into chunks with 1-based inclusive line ranges.
    pub fn chunk(&self, path: &str, lang: Lang, text: &str) -> Vec<Chunk> {
        let pieces: Vec<(usize, &str)> = match grammar_for(path, lang) {
            Some(g) => self.code[&g].chunk_indices(text).collect(),
            None if lang == Lang::Markdown => self.markdown.chunk_indices(text).collect(),
            None => self.text.chunk_indices(text).collect(),
        };

        let lines = LineIndex::new(text);
        let mut seen: HashMap<String, u32> = HashMap::new();
        pieces
            .into_iter()
            .filter(|(_, piece)| !piece.trim().is_empty())
            .map(|(offset, piece)| {
                let start_line = lines.line_of(offset);
                let end_line = start_line + piece.matches('\n').count() as u32;
                let occurrence = {
                    let n = seen.entry(piece.to_owned()).or_insert(0);
                    *n += 1;
                    *n
                };
                Chunk {
                    id: chunk_id(path, piece, occurrence),
                    path: path.to_owned(),
                    lang,
                    start_line,
                    end_line,
                    symbol: symbol_of(lang, piece),
                    content: piece.to_owned(),
                }
            })
            .collect()
    }
}

fn grammar_for(path: &str, lang: Lang) -> Option<Grammar> {
    match lang {
        Lang::Rust => Some(Grammar::Rust),
        Lang::Typescript if path.ends_with(".tsx") => Some(Grammar::Tsx),
        Lang::Typescript => Some(Grammar::Typescript),
        Lang::Javascript => Some(Grammar::Javascript),
        Lang::Python => Some(Grammar::Python),
        Lang::Go => Some(Grammar::Go),
        Lang::Csharp => Some(Grammar::Csharp),
        Lang::Markdown => None,
    }
}

/// First 32 hex characters of SHA-256 over path, content and occurrence index.
pub fn chunk_id(path: &str, content: &str, occurrence: u32) -> String {
    let mut h = Sha256::new();
    h.update(path.as_bytes());
    h.update([0]);
    h.update(content.as_bytes());
    h.update([0]);
    h.update(occurrence.to_le_bytes());
    hex::encode(h.finalize())[..32].to_owned()
}

/// Maps byte offsets to 1-based line numbers.
struct LineIndex {
    newlines: Vec<usize>,
}

impl LineIndex {
    fn new(text: &str) -> Self {
        Self {
            newlines: text.match_indices('\n').map(|(i, _)| i).collect(),
        }
    }

    fn line_of(&self, offset: usize) -> u32 {
        (self.newlines.partition_point(|&nl| nl < offset) + 1) as u32
    }
}

const MODIFIERS: &[&str] = &[
    "pub",
    "pub(crate)",
    "pub(super)",
    "async",
    "unsafe",
    "const",
    "extern",
    "export",
    "default",
    "static",
    "public",
    "private",
    "protected",
    "internal",
    "abstract",
    "sealed",
    "override",
    "virtual",
    "partial",
    "readonly",
    "declare",
];

/// A best-effort label for the chunk: the first definition-looking line, or a Markdown heading.
fn symbol_of(lang: Lang, chunk: &str) -> Option<String> {
    let keywords: &[&str] = match lang {
        Lang::Rust => &[
            "fn",
            "struct",
            "enum",
            "trait",
            "impl",
            "mod",
            "type",
            "macro_rules!",
        ],
        Lang::Typescript | Lang::Javascript => &[
            "function",
            "class",
            "interface",
            "type",
            "enum",
            "namespace",
        ],
        Lang::Python => &["def", "class"],
        Lang::Go => &["func", "type"],
        Lang::Csharp => &[
            "class",
            "interface",
            "struct",
            "record",
            "enum",
            "namespace",
        ],
        Lang::Markdown => {
            return chunk
                .lines()
                .map(str::trim)
                .find(|l| l.starts_with('#'))
                .map(|l| truncate(l.trim_start_matches('#').trim()));
        }
    };

    chunk
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .take(8)
        .find(|line| {
            let mut rest = *line;
            while let Some((head, tail)) = rest.split_once(char::is_whitespace)
                && MODIFIERS.contains(&head)
            {
                rest = tail.trim_start();
            }
            keywords.iter().any(|kw| {
                rest.strip_prefix(kw).is_some_and(|after| {
                    after.starts_with(|c: char| c.is_whitespace() || c == '<' || c == '(')
                        || kw.ends_with('!')
                })
            })
        })
        .map(|l| truncate(l.trim_end_matches('{').trim_end()))
}

fn truncate(s: &str) -> String {
    const MAX: usize = 120;
    if s.chars().count() <= MAX {
        s.to_owned()
    } else {
        s.chars().take(MAX).collect::<String>() + "…"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunker() -> Chunker {
        Chunker::new(40, 200).unwrap()
    }

    const RUST: &str = "use std::fmt;\n\n/// Parses things.\npub fn parse_config(input: &str) -> Config {\n    let mut c = Config::default();\n    c.name = input.to_owned();\n    c\n}\n\npub struct Config {\n    pub name: String,\n}\n\nimpl fmt::Display for Config {\n    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {\n        write!(f, \"{}\", self.name)\n    }\n}\n";

    #[test]
    fn line_ranges_point_at_the_chunk_text() {
        let chunks = chunker().chunk("src/lib.rs", Lang::Rust, RUST);
        assert!(chunks.len() > 1, "expected several chunks, got {chunks:?}");
        let lines: Vec<&str> = RUST.lines().collect();
        for c in &chunks {
            let span = lines[(c.start_line - 1) as usize..c.end_line as usize].join("\n");
            assert_eq!(span.trim(), c.content.trim(), "chunk {c:?}");
        }
    }

    #[test]
    fn ids_are_stable_and_unique_within_a_file() {
        let a = chunker().chunk("src/lib.rs", Lang::Rust, RUST);
        let b = chunker().chunk("src/lib.rs", Lang::Rust, RUST);
        assert_eq!(a, b);
        let mut ids: Vec<_> = a.iter().map(|c| c.id.clone()).collect();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), a.len());
        let other = chunker().chunk("src/other.rs", Lang::Rust, RUST);
        assert_ne!(a[0].id, other[0].id, "path is part of the id");
    }

    #[test]
    fn duplicate_content_gets_distinct_ids() {
        assert_ne!(chunk_id("a.rs", "x", 1), chunk_id("a.rs", "x", 2));
    }

    #[test]
    fn symbols_are_detected_per_language() {
        assert_eq!(
            symbol_of(
                Lang::Rust,
                "/// doc\npub fn parse_config(input: &str) -> Config {"
            ),
            Some("pub fn parse_config(input: &str) -> Config".into())
        );
        assert_eq!(
            symbol_of(Lang::Typescript, "export default class Foo<T> {"),
            Some("export default class Foo<T>".into())
        );
        assert_eq!(
            symbol_of(Lang::Python, "@dec\nasync def run(x):"),
            Some("async def run(x):".into())
        );
        assert_eq!(
            symbol_of(Lang::Go, "func (s *S) Run() error {"),
            Some("func (s *S) Run() error".into())
        );
        assert_eq!(
            symbol_of(Lang::Csharp, "public sealed record Point(int X);"),
            Some("public sealed record Point(int X);".into())
        );
        assert_eq!(
            symbol_of(Lang::Markdown, "intro\n## Decision\ntext"),
            Some("Decision".into())
        );
        assert_eq!(symbol_of(Lang::Rust, "let x = 1;"), None);
        assert_eq!(symbol_of(Lang::Rust, "let fnord = 1;"), None);
    }

    #[test]
    fn markdown_and_every_code_grammar_chunk_without_panicking() {
        let c = chunker();
        let samples = [
            (
                "docs/adr/0001.md",
                Lang::Markdown,
                "# Title\n\nSome text.\n\n## Section\n\nMore text here.\n",
            ),
            (
                "a.ts",
                Lang::Typescript,
                "export function f(a: number): number { return a + 1; }\n",
            ),
            (
                "a.tsx",
                Lang::Typescript,
                "export const C = () => <div className=\"x\">hi</div>;\n",
            ),
            (
                "a.js",
                Lang::Javascript,
                "function f(a) { return a + 1; }\n",
            ),
            ("a.py", Lang::Python, "def f(a):\n    return a + 1\n"),
            (
                "a.go",
                Lang::Go,
                "package main\n\nfunc f(a int) int { return a + 1 }\n",
            ),
            ("a.cs", Lang::Csharp, "class A { int F(int a) => a + 1; }\n"),
        ];
        for (path, lang, text) in samples {
            let chunks = c.chunk(path, lang, text);
            assert!(!chunks.is_empty(), "{path} produced no chunks");
            assert!(
                chunks
                    .iter()
                    .all(|ch| ch.start_line >= 1 && ch.end_line >= ch.start_line)
            );
        }
    }

    #[test]
    fn whitespace_only_files_produce_no_chunks() {
        assert!(chunker().chunk("a.rs", Lang::Rust, "\n\n   \n").is_empty());
    }
}
