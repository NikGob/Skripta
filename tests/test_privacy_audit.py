"""Repository hygiene audit: no personal data, no machine-specific paths, no tooling traces.

Personal identifiers are never stored in the repository, not even split into
pieces: the audit keeps only SHA-256 digests of normalized word n-grams
(lower-cased runs of letters/digits joined by single spaces) and compares them
with the digests of every 1-, 2- and 3-gram found in each scanned file.

Generic checks (Windows user-profile paths, tool trace words) are plain regexes
because they contain nothing personal.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

SKIP_DIRS = {
    ".git", "node_modules", "dist", "build", "data", "__pycache__", ".pytest_cache",
    ".venv", "venv", ".mypy_cache", ".ruff_cache", ".idea", ".vscode",
}
SKIP_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif", ".ico", ".pdf", ".lock",
    ".pyc", ".pyo", ".pt", ".pth", ".safetensors", ".onnx", ".bin", ".woff", ".woff2", ".ttf",
    ".otf", ".zip", ".tar", ".gz", ".7z", ".exe", ".dll", ".db",
}
SKIP_FILE_NAMES = {"pnpm-lock.yaml"}
MAX_SCAN_BYTES = 2_000_000

# SHA-256 of forbidden normalized n-grams, keyed by n-gram length.
FORBIDDEN_DIGESTS: dict[int, frozenset[str]] = {
    1: frozenset({
        "5ab25d7bf61b20bdca507029108fc2c1886286b34b5b1332fa167d6d32ae6ebf",
        "22d0f38c3739b4cb7d1aa36c8872a07239135e23dbd458872f9c64036802ed59",
        "6b384e1099fbf1350e0391a1577d64c5d6ac17b5b8ef3cdd923e9e12d095d313",
        "2fd69466d405da8a10d7dd5ede41ac34cb93cd30cd0c16e526c7afdd2681025f",
        "03bc6def04d0ccfde86ae6ea7493d89fa9b013059b772eee6c9b77fded84c72a",
        "9f3d23b0fae8cc552e29e104b28d91bbda69399b59f36cc5f3870e27925ac9ab",
        "268e5b56da8f7b859c3e03dac48241291b977feb7e25349e87249cf35fc6334c",
        "de3d13c3576cc95314debb226042453f7c8855d92a359f83c9ff413d0ba3a22b",
        "7dffb0d5b59e2d64f5598c5758af121c85574cfa895d822197b4734fcd3e6479",
        "abc09dc24bf78112c715ab98c33573d01889f008513c96dc0a0096139be29564",
        "1a101d1996ef857d29d9741f8436720624a55588d20fb42abc318bf4ad5083cd",
        "9b8217621046c1a5eb955a17e07137eb3df343cf53a3d109d993d12c87f05b90",
        "d4a9849b9873e79a3a3947c282edd757de0b7f3b4d6216988134c9f026702716",
        "315de1aeb07b6a3e75fe07107d19dd4de492dd085ced669af344bfb35d9c82b2",
    }),
    2: frozenset({
        "003f4fc37d5dbfbaf4713f4d57122c5ed1856d29a6501828301cfdd40852c15b",
        "414132ceae4c677030e21e80a6c2e3838cfd22a170e64dcb3af5ec08ca4bbf17",
        "831f92d07885fa9100caa6636167b61ddb050013cdd9380be9dd1d00e6e200a5",
    }),
    3: frozenset({
        "db876f1222a04e729cbb6bb0b57730488206b2f3c0de27899d76c1f21d4b3b1a",
        "4414f1c5b690a180af881a59e0a4a85d1026946db9d778afdd06c09ff4d419e8",
        "54338edfce184d7602349db794bb4a0c5f16cc87d7eb24902f3d8213e3087a6c",
        "d8b4629b09f8e50ea6b385f4a247804cd4a1a796d50f0c288f3143f22257665b",
    }),
}

# Windows user-profile paths such as X:\Users\<name>\ (placeholders like <you> or %USERNAME% are fine).
USER_PATH_RE = re.compile(r"\b[A-Za-z]:[\\/]{1,2}Users[\\/]{1,2}(?![<%{$])[A-Za-z0-9._-]+", re.IGNORECASE)

# Tool and assistant trace words (case-insensitive, whole words).
TRACE_WORDS = ["clau" + "de", "anthro" + "pic", "open" + "ai", "chat" + "gpt", "gem" + "ini", "co" + "dex",
               "gl" + "m", "op" + "us", "antigr" + "avity", "mistral " + "vibe", "generated " + "by"]
TRACE_RE = re.compile(r"\b(" + "|".join(re.escape(w) for w in TRACE_WORDS) + r")\b", re.IGNORECASE)

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def normalize_words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower().replace("ё", "е"))


def _digest(words: list[str]) -> str:
    return hashlib.sha256(" ".join(words).encode("utf-8")).hexdigest()


def personal_hits(line: str) -> list[str]:
    words = normalize_words(line)
    hits = []
    for n, digests in FORBIDDEN_DIGESTS.items():
        for i in range(len(words) - n + 1):
            gram = words[i : i + n]
            if _digest(gram) in digests:
                hits.append(" ".join(gram))
    return hits


def _iter_candidate_files(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if name in SKIP_FILE_NAMES or path.suffix.lower() in SKIP_SUFFIXES:
                continue
            try:
                if path.stat().st_size > MAX_SCAN_BYTES:
                    continue
            except OSError:
                continue
            yield path


def scan_file(path: Path) -> list[str]:
    try:
        text = path.read_bytes().decode("utf-8", errors="replace")
    except OSError:
        return []
    rel = path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path
    hits: list[str] = []
    for idx, line in enumerate(text.splitlines(), start=1):
        for gram in personal_hits(line):
            hits.append(f"{rel}:{idx}: personal identifier (n-gram of {len(gram.split())} word(s))")
        if USER_PATH_RE.search(line):
            hits.append(f"{rel}:{idx}: user profile path")
        m = TRACE_RE.search(line)
        if m:
            hits.append(f"{rel}:{idx}: tooling trace {m.group(1)!r}")
    return hits


def test_repository_is_clean():
    files = list(_iter_candidate_files(REPO_ROOT))
    assert len(files) > 20, "the audit should scan the whole source tree"
    hits: list[str] = []
    for path in files:
        hits.extend(scan_file(path))
    assert not hits, "Forbidden content found:\n" + "\n".join(hits)


def test_digest_matcher_detects_known_shapes():
    # Synthetic, non-personal sanity checks of the n-gram machinery itself.
    assert normalize_words("Foo_bar-BAZ ёж") == ["foo", "bar", "baz", "еж"]
    assert _digest(["a", "b"]) == hashlib.sha256(b"a b").hexdigest()
    assert USER_PATH_RE.search("C:" + "\\" + "Users" + "\\" + "someone" + "\\" + "file.txt")
    assert not USER_PATH_RE.search(r"C:\Users\<you>\file.txt")
    assert TRACE_RE.search("this text was " + "generated " + "by a tool")
    assert not TRACE_RE.search("glimpse operational")


def test_audit_file_is_self_clean():
    assert not scan_file(Path(__file__))
