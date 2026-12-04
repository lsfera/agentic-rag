//! Read-only access to the mounted repository through the `git` binary.
//!
//! Every command runs with `GIT_OPTIONAL_LOCKS=0` and `safe.directory` set, so it works
//! on a read-only bind mount owned by another UID and never writes to the repository.

use std::path::{Path, PathBuf};
use std::process::Stdio;

use tokio::io::AsyncWriteExt;
use tokio::process::Command;

#[derive(Debug, thiserror::Error)]
pub enum GitError {
    #[error("could not run git: {0}")]
    Spawn(#[from] std::io::Error),
    #[error("git {command} failed: {stderr}")]
    Failed { command: String, stderr: String },
    #[error("unexpected git output: {0}")]
    Parse(String),
    #[error("invalid ref {0:?}")]
    InvalidRef(String),
}

/// A blob in a tree listing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeEntry {
    pub path: String,
    pub blob: String,
    pub size: u64,
}

#[derive(Debug, Clone)]
pub struct GitRepo {
    path: PathBuf,
}

impl GitRepo {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn command(&self) -> Command {
        let mut cmd = Command::new("git");
        cmd.arg("-c")
            .arg(format!("safe.directory={}", self.path.display()))
            .arg("-C")
            .arg(&self.path)
            .env("GIT_OPTIONAL_LOCKS", "0")
            .env("GIT_TERMINAL_PROMPT", "0")
            .env("LC_ALL", "C")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        cmd
    }

    async fn run(&self, args: &[&str]) -> Result<Vec<u8>, GitError> {
        let output = self.command().args(args).output().await?;
        if output.status.success() {
            Ok(output.stdout)
        } else {
            Err(GitError::Failed {
                command: args.first().copied().unwrap_or_default().to_owned(),
                stderr: String::from_utf8_lossy(&output.stderr).trim().to_owned(),
            })
        }
    }

    /// Resolves `git_ref` to a full commit SHA.
    pub async fn resolve(&self, git_ref: &str) -> Result<String, GitError> {
        crate::config::validate_ref("ref", git_ref)
            .map_err(|_| GitError::InvalidRef(git_ref.to_owned()))?;
        let spec = format!("{git_ref}^{{commit}}");
        let out = self
            .run(&[
                "rev-parse",
                "--verify",
                "--quiet",
                "--end-of-options",
                &spec,
            ])
            .await
            .map_err(|e| match e {
                GitError::Failed { .. } => GitError::InvalidRef(git_ref.to_owned()),
                other => other,
            })?;
        let sha = String::from_utf8_lossy(&out).trim().to_owned();
        if sha.len() < 40 || !sha.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err(GitError::Parse(format!("rev-parse returned {sha:?}")));
        }
        Ok(sha)
    }

    /// Lists every blob reachable from `commit` (submodules, symlinks and non-UTF-8 paths
    /// excluded).
    pub async fn ls_tree(&self, commit: &str) -> Result<Vec<TreeEntry>, GitError> {
        let out = self
            .run(&["ls-tree", "-r", "-l", "-z", "--full-tree", commit])
            .await?;
        out.split(|&b| b == 0)
            .filter(|r| !r.is_empty())
            .filter_map(|r| parse_tree_record(r).transpose())
            .collect()
    }

    /// Paths that differ between two commits. Renames appear as a delete plus an add.
    pub async fn diff_paths(&self, from: &str, to: &str) -> Result<Vec<String>, GitError> {
        let out = self
            .run(&[
                "diff",
                "--name-only",
                "-z",
                "--no-renames",
                "--no-ext-diff",
                from,
                to,
                "--",
            ])
            .await?;
        Ok(out
            .split(|&b| b == 0)
            .filter(|p| !p.is_empty())
            .filter_map(utf8_path)
            .map(str::to_owned)
            .collect())
    }

    /// Reads blobs in one `git cat-file --batch` process, in input order.
    pub async fn read_blobs(&self, blobs: &[String]) -> Result<Vec<Vec<u8>>, GitError> {
        if blobs.is_empty() {
            return Ok(Vec::new());
        }
        let mut child = self
            .command()
            .args(["cat-file", "--batch"])
            .stdin(Stdio::piped())
            .spawn()?;
        let mut stdin = child.stdin.take().expect("stdin is piped");
        let input = blobs.join("\n") + "\n";
        let writer = tokio::spawn(async move {
            stdin.write_all(input.as_bytes()).await?;
            stdin.shutdown().await
        });
        let output = child.wait_with_output().await?;
        writer
            .await
            .map_err(|e| GitError::Parse(format!("cat-file writer: {e}")))??;
        if !output.status.success() {
            return Err(GitError::Failed {
                command: "cat-file".into(),
                stderr: String::from_utf8_lossy(&output.stderr).trim().to_owned(),
            });
        }
        parse_batch(&output.stdout, blobs.len())
    }
}

/// Parses one `ls-tree -l` record, `<mode> <type> <sha> <size>\t<path>`. `None` for entries
/// that are not indexable files.
fn parse_tree_record(record: &[u8]) -> Result<Option<TreeEntry>, GitError> {
    let bad = || GitError::Parse(String::from_utf8_lossy(record).into_owned());
    let tab = record.iter().position(|&b| b == b'\t').ok_or_else(bad)?;
    let meta = std::str::from_utf8(&record[..tab]).map_err(|_| bad())?;
    let Some(path) = utf8_path(&record[tab + 1..]) else {
        return Ok(None);
    };
    let mut fields = meta.split_whitespace();
    let (Some(mode), Some(kind), Some(blob), Some(size)) =
        (fields.next(), fields.next(), fields.next(), fields.next())
    else {
        return Err(bad());
    };
    // 120000 is a symlink: its "content" is a path, not source.
    if kind != "blob" || mode == "120000" {
        return Ok(None);
    }
    Ok(Some(TreeEntry {
        path: path.to_owned(),
        blob: blob.to_owned(),
        size: size.parse().map_err(|_| bad())?,
    }))
}

/// Paths travel through the API as JSON strings, so a file named otherwise is not indexed.
fn utf8_path(path: &[u8]) -> Option<&str> {
    std::str::from_utf8(path)
        .inspect_err(|_| {
            tracing::debug!(path = %String::from_utf8_lossy(path), "skipping non-UTF-8 path");
        })
        .ok()
}

/// Parses `<sha> <type> <size>\n<content>\n` records.
fn parse_batch(mut out: &[u8], expected: usize) -> Result<Vec<Vec<u8>>, GitError> {
    let mut contents = Vec::with_capacity(expected);
    while !out.is_empty() {
        let header_end = out
            .iter()
            .position(|&b| b == b'\n')
            .ok_or_else(|| GitError::Parse("truncated cat-file header".into()))?;
        let header = std::str::from_utf8(&out[..header_end])
            .map_err(|_| GitError::Parse("non-UTF-8 cat-file header".into()))?;
        if header.ends_with(" missing") {
            return Err(GitError::Parse(format!("blob {header}")));
        }
        let size: usize = header
            .rsplit(' ')
            .next()
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| GitError::Parse(format!("bad cat-file header {header:?}")))?;
        let start = header_end + 1;
        let end = start + size;
        if out.len() < end + 1 {
            return Err(GitError::Parse("truncated cat-file content".into()));
        }
        contents.push(out[start..end].to_vec());
        out = &out[end + 1..];
    }
    if contents.len() != expected {
        return Err(GitError::Parse(format!(
            "cat-file returned {} blobs for {expected} requests",
            contents.len()
        )));
    }
    Ok(contents)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_output_is_split_by_declared_size() {
        let out = b"aaa blob 3\nabc\nbbb blob 5\nx\ny\nz\n";
        let blobs = parse_batch(out, 2).unwrap();
        assert_eq!(blobs, vec![b"abc".to_vec(), b"x\ny\nz".to_vec()]);
    }

    #[test]
    fn missing_or_truncated_batch_output_is_an_error() {
        assert!(parse_batch(b"abc missing\n", 1).is_err());
        assert!(parse_batch(b"aaa blob 10\nabc\n", 1).is_err());
        assert!(parse_batch(b"aaa blob 3\nabc\n", 2).is_err());
    }
}
