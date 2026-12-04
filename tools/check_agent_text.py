#!/usr/bin/env python3
"""Check the agent-facing documentation for dead references.

The repository's prose is allowed to explain judgement calls, but every
machine-checkable claim it makes must still resolve. This script is the
executable contract for that rule:

* every relative Markdown link points at a file that exists;
* every repository path in backticks exists, and an explicit line or line
  range is inside the file;
* every conformance case id mentioned in prose exists under
  `tests/conformance/cases/`;
* every snake_case test/function name named in a `## Pinning tests` section
  exists as a Rust `fn`;
* the case corpus has a well-formed envelope and the required per-kind keys
  (the case files are the schema; the Rust runner enforces the kinds).

Run it directly (`python3 tools/check_agent_text.py`) or via the
`agent-text` CI workflow / pre-commit hook. Exit code 1 lists every dead
reference; there is no "warn only" mode.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# One-off audit reports quote deleted paths as evidence; they are not
# instructions, so the live-reference check does not apply to them.
REPORT_DOCS = {"docs/agent-text-audit.md"}

ROOT_DOCS = [
    "AGENTS.md",
    "README.md",
    "tests/conformance/TOLERANCES.md",
    "jpdict-core/FEATURES.md",
    "jpdict-core/UNIFFI_READINESS.md",
]

# Paths that live in the Android checkout (or another project) and cannot be
# resolved from this repository.
EXTERNAL_PREFIXES = (
    "app/",
    "util/",
    "tools/char_placement/",
    "docs/char-placement-conformance.md",
    "synthesize.py",
    "eval.py",
    "tag_bank_1.json",
    "src/android_main.rs",
)

CASE_KINDS = (
    "gap-detection",
    "char-placement",
    "reading-order",
    "ruby-style",
    "deinflection",
    "recognition",
    "dictionary",
    "furigana",
    "detection",
    "geometry",
    "normalize",
    "charlm",
    "kana",
    "gap",
)

CASE_ID_RE = re.compile(
    r"(?<![\w-])(?:" + "|".join(CASE_KINDS) + r")-\d{2}-[a-z0-9-]+(?![\w-])"
)
LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
BACKTICK_RE = re.compile(r"`([^`\n]+)`")
PATH_RE = re.compile(
    r"^([A-Za-z0-9_./-]+\.(?:rs|md|json|toml|sh|yml|yaml|py|cpp|h|txt))"
    r"(?::(\d+)(?:-(\d+))?)?$"
)
FN_RE = re.compile(r"\bfn\s+([a-z_][a-z0-9_]*)")
TEST_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{8,}$")
PIN_HEADING_RE = re.compile(r"^##\s+Pinning tests\s*$", re.MULTILINE | re.IGNORECASE)
HEADING_RE = re.compile(r"^##\s", re.MULTILINE)


class Problems:
    def __init__(self) -> None:
        self.items: list[str] = []

    def add(self, where: Path | str, message: str) -> None:
        self.items.append(f"{where}: {message}")

    def fail(self) -> None:
        if not self.items:
            print("agent text: ok")
            return
        for item in self.items:
            print(f"DEAD REFERENCE  {item}")
        print(f"\n{len(self.items)} dead reference(s); fix or delete the prose.")
        sys.exit(1)


def doc_files() -> list[Path]:
    files = [ROOT / name for name in ROOT_DOCS]
    files.extend(sorted((ROOT / "docs").rglob("*.md")))
    return [
        p
        for p in files
        if p.exists() and p.relative_to(ROOT).as_posix() not in REPORT_DOCS
    ]


def all_rust_fns() -> set[str]:
    names: set[str] = set()
    for p in ROOT.rglob("*.rs"):
        if "target" in p.parts or ".git" in p.parts:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        names.update(FN_RE.findall(text))
    return names


def resolve_path(raw: str, doc: Path) -> Path | None:
    """Resolve a repo-relative path or a unique basename."""
    if raw.startswith(EXTERNAL_PREFIXES):
        return None
    candidates = []
    direct = ROOT / raw
    if direct.exists():
        candidates.append(direct)
    local = doc.parent / raw
    if local.exists():
        candidates.append(local)
    if not candidates:
        name = Path(raw).name
        matches = [
            p
            for p in ROOT.rglob(name)
            if "target" not in p.parts and ".git" not in p.parts
        ]
        if len(matches) == 1:
            candidates.append(matches[0])
    return candidates[0] if candidates else (ROOT / raw)


def check_links(doc: Path, text: str, problems: Problems) -> None:
    for target in LINK_RE.findall(text):
        target = target.strip()
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        target = target.split("#", 1)[0].strip().strip("<>")
        if not target:
            continue
        if not (doc.parent / target).exists():
            problems.add(doc, f"Markdown link target missing: {target}")


def check_paths(doc: Path, text: str, problems: Problems) -> None:
    for token in BACKTICK_RE.findall(text):
        token = token.strip()
        if " " in token or token.startswith(("<", ".scratch/")):
            continue
        if token.startswith(EXTERNAL_PREFIXES):
            continue
        m = PATH_RE.match(token)
        if not m:
            continue
        raw, start, end = m.group(1), m.group(2), m.group(3)
        resolved = resolve_path(raw, doc)
        if resolved is None:
            continue
        if not resolved.exists():
            problems.add(doc, f"path missing: {raw}")
            continue
        if start is not None:
            line_count = len(resolved.read_text(encoding="utf-8", errors="replace").splitlines())
            first = int(start)
            last = int(end) if end is not None else first
            if first < 1 or last > line_count:
                problems.add(
                    doc,
                    f"line reference out of range: {raw}:{start}"
                    + (f"-{end}" if end else "")
                    + f" (file has {line_count} lines)",
                )


def check_case_ids(doc: Path, text: str, case_ids: set[str], problems: Problems) -> None:
    for case_id in CASE_ID_RE.findall(text):
        if case_id not in case_ids:
            problems.add(doc, f"conformance case id missing: {case_id}")


def check_pinning_names(doc: Path, text: str, fns: set[str], problems: Problems) -> None:
    match = PIN_HEADING_RE.search(text)
    if not match:
        return
    rest = text[match.end():]
    next_heading = HEADING_RE.search(rest)
    section = rest[: next_heading.start()] if next_heading else rest
    for token in BACKTICK_RE.findall(section):
        token = token.strip()
        if "/" in token or "." in token or "::" in token:
            continue
        if not TEST_NAME_RE.match(token):
            continue
        if token in fns:
            continue
        # The conformance runner names are Rust test fns too, so a miss here
        # is a real dead pointer.
        problems.add(doc, f"pinning test/function not found in Rust source: {token}")


REQUIRED_CASE_KEYS = {
    "char_lm": ["entries", "mass", "counts", "ranks"],
    "char_placement": [
        "gray", "crop_w", "crop_h", "orientation", "seq_len_total",
        "text", "char_cols", "steps", "expect_boxes",
    ],
    "deinflection": ["surface", "expect_term", "expect_reasons"],
    "detection": ["image", "det_thresh", "det_unclip", "furigana_filter", "expect_lines"],
    "dictionary": ["term", "reading", "expect"],
    "furigana": ["img", "pairs"],
    "gap": ["alternatives", "text", "gap_index", "expect"],
    "gap_detection": ["lines"],
    "geometry": ["frames"],
    "kana": [],
    "normalize": ["cases"],
    "reading_order": ["boxes", "expect_order"],
    "recognition": [
        "image", "det_thresh", "det_unclip", "furigana_filter", "expect_lines",
    ],
    "ruby_style": ["modes"],
}


def check_case_shape(path: Path, data: dict, problems: Problems) -> None:
    kind = data.get("kind")
    case = data.get("case")
    if not isinstance(case, dict):
        return
    if kind == "dictionary":
        if ("definitions" in case) == ("definitions_ref" in case):
            problems.add(path, "dictionary needs exactly one of `definitions` / `definitions_ref`")
    if kind == "kana":
        if "encoder" not in case and "policy" not in case:
            problems.add(path, "kana needs `encoder` or `policy`")
        return
    for key in REQUIRED_CASE_KEYS.get(kind, []):
        if key not in case:
            problems.add(path, f"`case.{key}` is required for kind {kind}")


def check_corpus(problems: Problems) -> None:
    cases_dir = ROOT / "tests/conformance/cases"
    for path in sorted(cases_dir.glob("*.json")):
        stem = path.stem
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            problems.add(path, f"invalid JSON: {exc}")
            continue
        if data.get("id") != stem:
            problems.add(path, f"id {data.get('id')!r} must match file stem {stem!r}")
        kind = data.get("kind")
        if not isinstance(kind, str) or not kind:
            problems.add(path, "missing string `kind`")
        description = data.get("description")
        if not isinstance(description, str) or not description.strip():
            problems.add(path, "missing non-empty `description`")
        if "mobile_mirror" not in data:
            problems.add(path, "missing `mobile_mirror` (null is allowed)")
        if not isinstance(data.get("case"), dict):
            problems.add(path, "missing object `case`")
        else:
            check_case_shape(path, data, problems)
        if "mobile_mirror" in data and not (
            data["mobile_mirror"] is None or isinstance(data["mobile_mirror"], str)
        ):
            problems.add(path, "`mobile_mirror` must be a string or null")


def main() -> None:
    problems = Problems()
    fns = all_rust_fns()
    case_ids = {p.stem for p in (ROOT / "tests/conformance/cases").glob("*.json")}
    for doc in doc_files():
        text = doc.read_text(encoding="utf-8")
        check_links(doc, text, problems)
        check_paths(doc, text, problems)
        check_case_ids(doc, text, case_ids, problems)
        check_pinning_names(doc, text, fns, problems)
    check_corpus(problems)
    problems.fail()


if __name__ == "__main__":
    main()
