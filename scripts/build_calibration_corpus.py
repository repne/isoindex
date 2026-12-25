#!/usr/bin/env python3
"""
IsoIndex Permissive Multi-Domain Calibration Corpus Builder & Dataset Downloader.

Builds a compact, self-contained, 100% Apache-2.0 / MIT multi-domain calibration corpus
(`data/isoindex_calibration_mix.jsonl.gz`, ~400 KB gzipped for 32 independent 8K-16K docs,
~288K tokens) that can be committed directly inside the repository so offline IsoIndex
gauge calibration runs with ZERO network access.

All calibration sources are strictly ungated and permissively licensed (Apache-2.0 / MIT),
using only train/validation splits (zero overlap with MultiHopRAG, GovReport, or test splits):

  1. prose (default NoPE blend weight 0.35, Apache-2.0):
       - emozilla/pg19 (validation split, Apache-2.0): long-form public-domain books (8K-16K)
       - abisee/cnn_dailymail (3.0.0 validation split, Apache-2.0): modern news/expository prose
  2. code (default NoPE blend weight 0.30, MIT):
       - ronantakizawa/github-top-code (train split, MIT; strictly permissive MIT/Apache-2.0/BSD/ISC repos):
         multi-file repository concatenations grouped by repo_name across Python, TypeScript/JS(+TSX),
         Rust, C/C++(+Headers), and Go/Java
       - SWE-bench/SWE-smith (train split, MIT): real issue statements + unified git diffs
       - bigcode/commitpackft (sql, MIT) + Shell scripts from github-top-code (MIT)
  3. chat_tools (default NoPE blend weight 0.15, Apache-2.0):
       - NousResearch/hermes-function-calling-v1 (Apache-2.0): multi-turn tool schemas,
         function calls/responses, and agentic JSON-schema transcripts
  4. math (default NoPE blend weight 0.10, Apache-2.0):
       - AI-MO/NuminaMath-CoT (train split, Apache-2.0): competition math + step-by-step LaTeX CoT
  5. multilingual (default NoPE blend weight 0.10, Apache-2.0):
       - OpenAssistant/oasst1 (train split, Apache-2.0): reconstructed multi-turn threads in
         Chinese (zh), European (es/fr/de), and Cyrillic (ru/uk-UA)
       - CohereLabs/aya_dataset (train split, Apache-2.0): Japanese, Arabic, Vietnamese, Tamil, Hindi

Optional `--download-paper-eval` also downloads the original paper evaluation corpora
(`yixuantt/MultiHopRAG` [ODC-By] and `ccdv/govreport-summarization` [US Gov public domain])
into `HF_HOME` so all `benchmarks/isoindex_qwen4/stage*.py` scripts run out of the box.

Zero HuggingFace `datasets` dependency: uses only `huggingface_hub`, `pyarrow`, and stdlib.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import random
import re
from collections import defaultdict
from datetime import datetime, timezone
from typing import Callable

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

DEFAULT_OUT_PATH = "data/isoindex_calibration_mix.jsonl.gz"
DEFAULT_LICENSE_DOC = "data/CALIBRATION_LICENSES.md"

DEFAULT_DOMAIN_WEIGHTS = {
    "prose": 0.35,
    "code": 0.30,
    "chat_tools": 0.15,
    "math": 0.10,
    "multilingual": 0.10,
}

# Exact pinned shards (compact, ungated, strictly Apache-2.0 / MIT)
SOURCES = {
    "pg19": {
        "repo": "emozilla/pg19",
        "files": ["data/validation-00000-of-00001-0f92e2337f79aeac.parquet"],
        "license": "Apache-2.0",
        "split": "validation",
        "domain": "prose",
    },
    "cnn_dailymail": {
        "repo": "abisee/cnn_dailymail",
        "files": ["3.0.0/validation-00000-of-00001.parquet"],
        "license": "Apache-2.0",
        "split": "validation",
        "domain": "prose",
    },
    "github_top_code": {
        "repo": "ronantakizawa/github-top-code",
        "files": [
            "data/train/train-00000-of-00020.parquet",
            "data/train/train-00001-of-00020.parquet",
        ],
        "license": "MIT",
        "split": "train",
        "domain": "code",
    },
    "swe_smith": {
        "repo": "SWE-bench/SWE-smith",
        "files": ["data/train-00000-of-00011.parquet"],
        "license": "MIT",
        "split": "train",
        "domain": "code",
    },
    "commitpackft_sql": {
        "repo": "bigcode/commitpackft",
        "files": ["data/sql/data.jsonl"],
        "license": "MIT",
        "split": "train",
        "domain": "code",
    },
    "hermes_fc": {
        "repo": "NousResearch/hermes-function-calling-v1",
        "files": ["func-calling.json", "json-mode-agentic.json"],
        "license": "Apache-2.0",
        "split": "train",
        "domain": "chat_tools",
    },
    "numina_math": {
        "repo": "AI-MO/NuminaMath-CoT",
        "files": ["data/train-00000-of-00005.parquet"],
        "license": "Apache-2.0",
        "split": "train",
        "domain": "math",
    },
    "oasst1": {
        "repo": "OpenAssistant/oasst1",
        "files": ["data/train-00000-of-00001-b42a775f407cee45.parquet"],
        "license": "Apache-2.0",
        "split": "train",
        "domain": "multilingual",
    },
    "aya_dataset": {
        "repo": "CohereLabs/aya_dataset",
        "files": ["data/train-00000-of-00001.parquet"],
        "license": "Apache-2.0",
        "split": "train",
        "domain": "multilingual",
    },
}

PAPER_EVAL_SOURCES = [
    ("yixuantt/MultiHopRAG", "corpus.json", "ODC-By"),
    ("yixuantt/MultiHopRAG", "MultiHopRAG.json", "ODC-By"),
    ("ccdv/govreport-summarization", "document/test-00000-of-00001.parquet", "US-Gov-Public-Domain"),
    ("ccdv/govreport-summarization", "document/validation-00000-of-00001.parquet", "US-Gov-Public-Domain"),
]


def _make_token_counter(tokenizer_name: str | None, local_files_only: bool) -> tuple[Callable[[str], int], str]:
    """Return (count_tokens_fn, label). Uses an actual HF tokenizer if provided/available, else heuristic."""
    if tokenizer_name:
        from transformers import AutoTokenizer

        if os.path.isdir(os.path.join(tokenizer_name, "tokenizer-compat")):
            tok = AutoTokenizer.from_pretrained(os.path.join(tokenizer_name, "tokenizer-compat"), local_files_only=local_files_only)
        else:
            tok = AutoTokenizer.from_pretrained(tokenizer_name, local_files_only=local_files_only)
        return (lambda s: len(tok.encode(s, add_special_tokens=False))), f"tokenizer:{tokenizer_name}"

    # Try local Qwen4 tokenizer silently if already cached in HF_HOME; otherwise use script-aware heuristic
    try:
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        snap = snapshot_download("Qwen/Qwen4-35B-A3B", local_files_only=True)
        compat = os.path.join(snap, "tokenizer-compat")
        tok = AutoTokenizer.from_pretrained(compat if os.path.isdir(compat) else snap, local_files_only=True)
        return (lambda s: len(tok.encode(s, add_special_tokens=False))), "tokenizer:Qwen/Qwen4-35B-A3B"
    except Exception:
        pass

    def _heuristic_tokens(s: str) -> int:
        # Script-aware BPE token estimator: ~3.7 chars/tok for ASCII prose/code, ~1.5 chars/tok for non-ASCII/CJK
        ascii_chars = sum(1 for ch in s if ord(ch) < 128)
        non_ascii = len(s) - ascii_chars
        return int(ascii_chars / 3.7 + non_ascii / 1.5)

    return _heuristic_tokens, "heuristic_bpe_estimate"


def _fetch(repo: str, filename: str, local_files_only: bool) -> str:
    return hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset", local_files_only=local_files_only)


def _strip_gutenberg_header(text: str) -> str:
    """Drop Project Gutenberg preamble / footer boilerplate when present."""
    m = re.search(r"\*\*\*\s*START OF (?:THIS|THE) PROJECT GUTENBERG.*?\*\*\*", text, flags=re.IGNORECASE | re.DOTALL)
    if m:
        text = text[m.end() :]
    m_end = re.search(r"\*\*\*\s*END OF (?:THIS|THE) PROJECT GUTENBERG", text, flags=re.IGNORECASE)
    if m_end:
        text = text[: m_end.start()]
    return text.strip()


def _trim_to_token_budget(text: str, target_toks: int, count_toks: Callable[[str], int]) -> str:
    """Trim a long single text cleanly on a paragraph/line boundary slightly above target_toks."""
    cur = count_toks(text)
    if cur <= int(target_toks * 1.10):
        return text
    # Binary search on character index, then snap to nearest newline
    lo, hi = 0, len(text)
    while hi - lo > 256:
        mid = (lo + hi) // 2
        if count_toks(text[:mid]) < target_toks:
            lo = mid
        else:
            hi = mid
    nl = text.find("\n", hi)
    cut = nl if (nl != -1 and nl - hi < 1200) else hi
    return text[:cut].strip()


def _pack_items_into_docs(
    items: list[str],
    doc_targets: list[int],
    count_toks: Callable[[str], int],
    sep: str = "\n\n---\n\n",
) -> list[str]:
    """Pack independent items cleanly into non-overlapping documents meeting each target token budget."""
    docs: list[str] = []
    idx = 0
    n = len(items)
    for target in doc_targets:
        buf: list[str] = []
        tok_acc = 0
        while idx < n and tok_acc < target:
            piece = items[idx].strip()
            idx += 1
            if not piece:
                continue
            pt = count_toks(piece)
            if pt == 0:
                continue
            # Avoid a single monster item blowing way past target unless buffer is empty
            if buf and tok_acc + pt > int(target * 1.35) and tok_acc >= int(target * 0.92):
                idx -= 1
                break
            buf.append(piece)
            tok_acc += pt + 2
        doc_txt = sep.join(buf)
        if count_toks(doc_txt) < int(target * 0.85):
            raise RuntimeError(f"Insufficient source items to reach target={target} tokens (got {count_toks(doc_txt)})")
        docs.append(doc_txt)
    return docs


def _is_clean_code_file(path: str, content: str) -> bool:
    if not content or len(content) < 250 or len(content) > 45_000:
        return False
    low = path.lower()
    bad_parts = (
        ".min.",
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock",
        "cargo.lock",
        "go.sum",
        "generated",
        "vendor/",
        "node_modules/",
        "third_party/",
        "dist/",
        ".pb.",
    )
    if any(b in low for b in bad_parts):
        return False
    lines = content.splitlines()
    if len(lines) < 10:
        return False
    # Reject minified / data-blob files
    if max(len(ln) for ln in lines[:200]) > 400:
        return False
    # Reject high non-ASCII binary-like blobs
    non_ascii = sum(1 for c in content[:2000] if ord(c) > 127)
    if non_ascii / max(1, min(len(content), 2000)) > 0.15:
        return False
    return True


def _build_prose_docs(
    rng: random.Random,
    count_toks: Callable[[str], int],
    scale: float,
    local_files_only: bool,
) -> list[dict]:
    docs: list[dict] = []

    # 1a. PG-19 long-form books (Apache-2.0, validation split)
    p_pg = _fetch("emozilla/pg19", SOURCES["pg19"]["files"][0], local_files_only)
    tbl_pg = pq.read_table(p_pg, columns=["short_book_title", "text"])
    books = [
        (t or f"book_{i}", _strip_gutenberg_header(txt or ""))
        for i, (t, txt) in enumerate(zip(tbl_pg["short_book_title"].to_pylist(), tbl_pg["text"].to_pylist()))
    ]
    books = [(t, txt) for t, txt in books if len(txt) >= 65_000]
    rng.shuffle(books)

    n_pg_8k = max(1, round(3 * scale))
    n_pg_16k = max(1, round(2 * scale))
    pg_targets = [8800] * n_pg_8k + [16800] * n_pg_16k
    for i, target in enumerate(pg_targets):
        title, raw = books[i % len(books)]
        # Skip first 4,000 chars of book front-matter/TOC to get clean narrative/expository prose
        body = raw[4000:] if len(raw) > 80_000 else raw
        trimmed = _trim_to_token_budget(f"# {title}\n\n{body}", target, count_toks)
        docs.append(
            {
                "doc_id": f"prose_pg19_{i:02d}",
                "domain": "prose",
                "subdomain": "pg19_long_book",
                "source": "emozilla/pg19",
                "license": "Apache-2.0",
                "text": trimmed,
            }
        )

    # 1b. CNN/DailyMail modern expository news bundles (Apache-2.0, 3.0.0 validation split)
    p_cnn = _fetch("abisee/cnn_dailymail", SOURCES["cnn_dailymail"]["files"][0], local_files_only)
    tbl_cnn = pq.read_table(p_cnn, columns=["article", "highlights"])
    articles = []
    for art, hi in zip(tbl_cnn["article"].to_pylist(), tbl_cnn["highlights"].to_pylist()):
        art = (art or "").strip()
        if len(art) >= 1200:
            hi_clean = (hi or "").strip().replace("\n", " ")
            articles.append(f"### Summary: {hi_clean}\n\n{art}" if hi_clean else art)
    rng.shuffle(articles)
    n_cnn = max(1, round(5 * scale))
    packed_cnn = _pack_items_into_docs(articles, [8800] * n_cnn, count_toks, sep="\n\n")
    for i, txt in enumerate(packed_cnn):
        docs.append(
            {
                "doc_id": f"prose_cnn_{i:02d}",
                "domain": "prose",
                "subdomain": "cnn_dailymail_news",
                "source": "abisee/cnn_dailymail",
                "license": "Apache-2.0",
                "text": txt,
            }
        )
    return docs


def _build_code_docs(
    rng: random.Random,
    count_toks: Callable[[str], int],
    scale: float,
    local_files_only: bool,
) -> list[dict]:
    docs: list[dict] = []

    # 2a. Multi-file repository concatenations from ronantakizawa/github-top-code (MIT; strictly permissive repos)
    n_shards = 1 if scale <= 1.25 else 2
    repo_files: dict[str, dict[str, list[tuple[str, str, str]]]] = defaultdict(lambda: defaultdict(list))
    shell_files: list[str] = []

    lang_buckets = {
        "python": {"Python"},
        "typescript_js": {"TypeScript", "TypeScript (TSX)", "JavaScript", "JavaScript (JSX)"},
        "rust": {"Rust"},
        "cpp_c": {"C++", "C", "C/C++ Header"},
        "go_java": {"Go", "Java"},
    }
    lang_to_bucket = {lang: b for b, ls in lang_buckets.items() for lang in ls}

    for sf in SOURCES["github_top_code"]["files"][:n_shards]:
        p = _fetch("ronantakizawa/github-top-code", sf, local_files_only)
        tbl = pq.read_table(p, columns=["repo_name", "file_path", "file_language", "repo_primary_language", "content"])
        for rname, fpath, flang, plang, content in zip(
            tbl["repo_name"].to_pylist(),
            tbl["file_path"].to_pylist(),
            tbl["file_language"].to_pylist(),
            tbl["repo_primary_language"].to_pylist(),
            tbl["content"].to_pylist(),
        ):
            if not _is_clean_code_file(fpath or "", content or ""):
                continue
            if flang == "Shell":
                shell_files.append(f"# Repository: {rname}\n# File: {fpath}\n{content.strip()}")
            b = lang_to_bucket.get(flang)
            if b is not None and rname:
                repo_files[b][rname].append((fpath, flang, plang or "", content.strip()))

    # Target archetype plan at scale=1.0: 3 Python (incl. one 16K), 2 TS/JS (incl. one 16K), 1 Rust, 1 C/C++, 1 Go/Java
    archetype_plan = [
        ("python", [8800] * max(1, round(2 * scale)) + [16800] * max(1, round(1 * scale))),
        ("typescript_js", [8800] * max(1, round(1 * scale)) + [16800] * max(1, round(1 * scale))),
        ("rust", [8800] * max(1, round(1 * scale))),
        ("cpp_c", [8800] * max(1, round(1 * scale))),
        ("go_java", [8800] * max(1, round(1 * scale))),
    ]

    for bucket, targets in archetype_plan:
        # Sort repos by clean multi-file availability; prefer repos whose primary language matches the bucket
        cand_repos = []
        for rname, flist in repo_files[bucket].items():
            flist_sorted = sorted(flist, key=lambda x: x[0])
            tot_chars = sum(len(x[3]) for x in flist_sorted)
            primary_match = any(x[2] in lang_buckets[bucket] for x in flist_sorted[:1])
            if len(flist_sorted) >= 3 and tot_chars >= 18_000:
                cand_repos.append((rname, flist_sorted, tot_chars, primary_match))
        rng.shuffle(cand_repos)
        cand_repos.sort(key=lambda x: (x[3], x[2] >= 42_000), reverse=True)

        repo_cursor = 0
        for doc_i, target in enumerate(targets):
            parts: list[str] = []
            tok_acc = 0
            repos_used: list[str] = []
            while tok_acc < target and repo_cursor < len(cand_repos):
                rname, flist_sorted, _, _ = cand_repos[repo_cursor]
                repo_cursor += 1
                repos_used.append(rname)
                parts.append(f"# ==========================================\n# Repository: {rname} ({bucket})\n# ==========================================")
                for fpath, flang, _, content in flist_sorted:
                    chunk = f"# File: {fpath} ({flang})\n{content}"
                    ct = count_toks(chunk)
                    if tok_acc > 0 and tok_acc + ct > int(target * 1.25) and tok_acc >= int(target * 0.94):
                        break
                    parts.append(chunk)
                    tok_acc += ct + 2
                    if tok_acc >= target:
                        break
            if tok_acc < int(target * 0.85):
                raise RuntimeError(f"Insufficient {bucket} repo files for target={target} (got {tok_acc})")
            docs.append(
                {
                    "doc_id": f"code_{bucket}_{doc_i:02d}",
                    "domain": "code",
                    "subdomain": f"{bucket}_repo",
                    "source": "ronantakizawa/github-top-code",
                    "license": "MIT",
                    "repos": repos_used,
                    "text": "\n\n".join(parts),
                }
            )

    # 2b. Unified git diffs + issue descriptions from SWE-bench/SWE-smith (MIT)
    p_swe = _fetch("SWE-bench/SWE-smith", SOURCES["swe_smith"]["files"][0], local_files_only)
    tbl_swe = pq.read_table(p_swe, columns=["repo", "instance_id", "problem_statement", "patch"])
    diff_items = []
    for repo, iid, prob, patch in zip(
        tbl_swe["repo"].to_pylist(),
        tbl_swe["instance_id"].to_pylist(),
        tbl_swe["problem_statement"].to_pylist(),
        tbl_swe["patch"].to_pylist(),
    ):
        patch = (patch or "").strip()
        prob = (prob or "").strip()
        if len(patch) >= 400 and len(patch) <= 12_000 and len(prob) >= 100:
            diff_items.append(
                f"### Issue: {iid} (repo: {repo})\n\n{prob[:2500]}\n\n```diff\n{patch}\n```"
            )
    rng.shuffle(diff_items)
    n_diff = max(1, round(1 * scale))
    for i, txt in enumerate(_pack_items_into_docs(diff_items, [8800] * n_diff, count_toks, sep="\n\n")):
        docs.append(
            {
                "doc_id": f"code_git_diffs_{i:02d}",
                "domain": "code",
                "subdomain": "git_diffs_issues",
                "source": "SWE-bench/SWE-smith",
                "license": "MIT",
                "text": txt,
            }
        )

    # 2c. SQL commits (bigcode/commitpackft, MIT) + Shell scripts (github-top-code, MIT)
    p_sql = _fetch("bigcode/commitpackft", SOURCES["commitpackft_sql"]["files"][0], local_files_only)
    sql_items = []
    with open(p_sql, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            old_c = (rec.get("old_contents") or "").strip()
            new_c = (rec.get("new_contents") or "").strip()
            msg = (rec.get("subject") or rec.get("message") or "").strip()
            if 150 <= len(new_c) <= 8000:
                entry = f"-- Commit: {msg}\n-- Before:\n{old_c[:1500]}\n-- After:\n{new_c}" if old_c else f"-- Commit: {msg}\n{new_c}"
                sql_items.append(entry)
    rng.shuffle(sql_items)
    rng.shuffle(shell_files)
    # Interleave SQL and Shell scripts cleanly
    sql_shell = []
    for k in range(max(len(sql_items), len(shell_files))):
        if k < len(sql_items):
            sql_shell.append(sql_items[k])
        if k < len(shell_files):
            sql_shell.append(shell_files[k])
    n_sqlsh = max(1, round(1 * scale))
    for i, txt in enumerate(_pack_items_into_docs(sql_shell, [8800] * n_sqlsh, count_toks, sep="\n\n")):
        docs.append(
            {
                "doc_id": f"code_sql_shell_{i:02d}",
                "domain": "code",
                "subdomain": "sql_and_shell",
                "source": "bigcode/commitpackft+ronantakizawa/github-top-code",
                "license": "MIT",
                "text": txt,
            }
        )
    return docs


def _format_hermes_conv(item: dict) -> str:
    cat = (item.get("category") or "general").strip()
    sub = (item.get("subcategory") or item.get("task") or "dialog").strip()
    cid = (item.get("id") or "").strip()[:12]
    header = f"### Tool Session [{cat} / {sub}] ({cid})" if cid else f"### Tool Session [{cat} / {sub}]"
    turns = [header]
    for msg in item.get("conversations", []):
        role = msg.get("from", "user")
        val = (msg.get("value") or "").strip()
        if val:
            turns.append(f"<|role:{role}|>\n{val}")
    return "\n\n".join(turns)


def _build_chat_tools_docs(
    rng: random.Random,
    count_toks: Callable[[str], int],
    scale: float,
    local_files_only: bool,
) -> list[dict]:
    docs: list[dict] = []
    p_fc = _fetch("NousResearch/hermes-function-calling-v1", "func-calling.json", local_files_only)
    p_jm = _fetch("NousResearch/hermes-function-calling-v1", "json-mode-agentic.json", local_files_only)

    fc_items = [_format_hermes_conv(it) for it in json.load(open(p_fc, "r", encoding="utf-8"))]
    fc_items = [s for s in fc_items if len(s) >= 800]
    rng.shuffle(fc_items)
    n_fc = max(1, round(3 * scale))
    for i, txt in enumerate(_pack_items_into_docs(fc_items, [8800] * n_fc, count_toks, sep="\n\n===\n\n")):
        docs.append(
            {
                "doc_id": f"chat_tools_fc_{i:02d}",
                "domain": "chat_tools",
                "subdomain": "function_calling",
                "source": "NousResearch/hermes-function-calling-v1",
                "license": "Apache-2.0",
                "text": txt,
            }
        )

    jm_items = [_format_hermes_conv(it) for it in json.load(open(p_jm, "r", encoding="utf-8"))]
    jm_items = [s for s in jm_items if len(s) >= 600]
    rng.shuffle(jm_items)
    n_jm = max(1, round(2 * scale))
    for i, txt in enumerate(_pack_items_into_docs(jm_items, [8800] * n_jm, count_toks, sep="\n\n===\n\n")):
        docs.append(
            {
                "doc_id": f"chat_tools_json_{i:02d}",
                "domain": "chat_tools",
                "subdomain": "json_mode_agentic",
                "source": "NousResearch/hermes-function-calling-v1",
                "license": "Apache-2.0",
                "text": txt,
            }
        )
    return docs


def _build_math_docs(
    rng: random.Random,
    count_toks: Callable[[str], int],
    scale: float,
    local_files_only: bool,
) -> list[dict]:
    p_m = _fetch("AI-MO/NuminaMath-CoT", SOURCES["numina_math"]["files"][0], local_files_only)
    tbl = pq.read_table(p_m, columns=["source", "problem", "solution"])
    items = []
    for src, prob, sol in zip(
        tbl["source"].to_pylist(),
        tbl["problem"].to_pylist(),
        tbl["solution"].to_pylist(),
    ):
        prob = (prob or "").strip()
        sol = (sol or "").strip()
        if len(prob) >= 60 and len(sol) >= 400:
            items.append(f"### Problem ({src})\n{prob}\n\n### Solution\n{sol}")
    rng.shuffle(items)
    n_m = max(1, round(3 * scale))
    docs = []
    for i, txt in enumerate(_pack_items_into_docs(items, [8800] * n_m, count_toks, sep="\n\n---\n\n")):
        docs.append(
            {
                "doc_id": f"math_cot_{i:02d}",
                "domain": "math",
                "subdomain": "numinamath_cot",
                "source": "AI-MO/NuminaMath-CoT",
                "license": "Apache-2.0",
                "text": txt,
            }
        )
    return docs


def _reconstruct_oasst_threads(parquet_path: str, allowed_langs: set[str]) -> list[str]:
    """Reconstruct linear root->leaf conversation threads from OpenAssistant/oasst1."""
    tbl = pq.read_table(
        parquet_path,
        columns=["message_id", "parent_id", "text", "role", "lang", "deleted", "review_result", "rank"],
    )
    by_id = {}
    children: dict[str, list[str]] = defaultdict(list)
    roots = []
    for mid, pid, txt, role, lang, deleted, rev, rank in zip(
        tbl["message_id"].to_pylist(),
        tbl["parent_id"].to_pylist(),
        tbl["text"].to_pylist(),
        tbl["role"].to_pylist(),
        tbl["lang"].to_pylist(),
        tbl["deleted"].to_pylist(),
        tbl["review_result"].to_pylist(),
        tbl["rank"].to_pylist(),
    ):
        if deleted or rev is False or not txt or lang not in allowed_langs:
            continue
        by_id[mid] = (role, lang, txt.strip(), rank if rank is not None else 99)
        if pid is None:
            roots.append(mid)
        else:
            children[pid].append(mid)

    threads = []
    for r in roots:
        # Follow highest-ranked (lowest rank value) branch down the tree
        chain = []
        cur = r
        while cur in by_id:
            role, lang, txt, _ = by_id[cur]
            chain.append(f"[{role}/{lang}]\n{txt}")
            ch = [c for c in children.get(cur, []) if c in by_id]
            if not ch:
                break
            ch.sort(key=lambda c: by_id[c][3])
            cur = ch[0]
        if len(chain) >= 2:
            threads.append("\n\n".join(chain))
    return threads


def _build_multilingual_docs(
    rng: random.Random,
    count_toks: Callable[[str], int],
    scale: float,
    local_files_only: bool,
) -> list[dict]:
    docs: list[dict] = []
    p_oa = _fetch("OpenAssistant/oasst1", SOURCES["oasst1"]["files"][0], local_files_only)

    # 5a. Chinese (zh), European (es/fr/de), and Cyrillic (ru/uk-UA) threads from oasst1 (Apache-2.0)
    oa_groups = [
        ("zh_cjk", {"zh"}, max(1, round(1 * scale))),
        ("euro_es_fr_de", {"es", "fr", "de"}, max(1, round(1 * scale))),
        ("cyrillic_ru_uk", {"ru", "uk-UA"}, max(1, round(1 * scale))),
    ]
    for sub, langs, n_docs in oa_groups:
        threads = _reconstruct_oasst_threads(p_oa, langs)
        rng.shuffle(threads)
        for i, txt in enumerate(_pack_items_into_docs(threads, [8800] * n_docs, count_toks, sep="\n\n---\n\n")):
            docs.append(
                {
                    "doc_id": f"multilingual_{sub}_{i:02d}",
                    "domain": "multilingual",
                    "subdomain": sub,
                    "source": "OpenAssistant/oasst1",
                    "license": "Apache-2.0",
                    "text": txt,
                }
            )

    # 5b. Japanese, Arabic, Vietnamese, Tamil, Hindi/Panjabi from CohereLabs/aya_dataset (Apache-2.0)
    p_aya = _fetch("CohereLabs/aya_dataset", SOURCES["aya_dataset"]["files"][0], local_files_only)
    tbl_aya = pq.read_table(p_aya, columns=["language", "inputs", "targets"])
    target_aya_langs = {"Japanese", "Standard Arabic", "Vietnamese", "Tamil", "Hindi", "Turkish", "Portuguese"}
    by_lang: dict[str, list[str]] = defaultdict(list)
    for lang, inp, tgt in zip(
        tbl_aya["language"].to_pylist(),
        tbl_aya["inputs"].to_pylist(),
        tbl_aya["targets"].to_pylist(),
    ):
        if lang in target_aya_langs and inp and tgt and len(tgt) >= 120:
            by_lang[lang].append(f"[{lang}]\nQ: {inp.strip()}\nA: {tgt.strip()}")
    for v in by_lang.values():
        rng.shuffle(v)
    # Round-robin across non-Latin / diverse scripts
    interleaved = []
    lang_keys = sorted(by_lang.keys())
    max_len = max((len(v) for v in by_lang.values()), default=0)
    for k in range(max_len):
        for lk in lang_keys:
            if k < len(by_lang[lk]):
                interleaved.append(by_lang[lk][k])
    n_aya = max(1, round(1 * scale))
    for i, txt in enumerate(_pack_items_into_docs(interleaved, [8800] * n_aya, count_toks, sep="\n\n---\n\n")):
        docs.append(
            {
                "doc_id": f"multilingual_aya_global_{i:02d}",
                "domain": "multilingual",
                "subdomain": "aya_ja_ar_vi_ta_tr_pt",
                "source": "CohereLabs/aya_dataset",
                "license": "Apache-2.0",
                "text": txt,
            }
        )
    return docs


def download_paper_eval_datasets(local_files_only: bool = False) -> None:
    print("Downloading paper evaluation corpora into HF_HOME cache...", flush=True)
    for repo, fname, lic in PAPER_EVAL_SOURCES:
        p = _fetch(repo, fname, local_files_only)
        print(f"  [OK] {repo} :: {fname} ({lic}) -> {p}", flush=True)


def write_license_doc(path: str, docs: list[dict], token_counter_label: str, out_path: str) -> None:
    by_dom: dict[str, list[dict]] = defaultdict(list)
    for d in docs:
        by_dom[d["domain"]].append(d)

    total_toks = sum(d["approx_tokens"] for d in docs)
    total_chars = sum(d["char_len"] for d in docs)
    gz_kb = os.path.getsize(out_path) / 1024.0

    lines = [
        "# IsoIndex Permissive Multi-Domain Calibration Corpus — Data Card & Licenses",
        "",
        f"- **Artifact:** `{out_path}` (`{gz_kb:.1f} KiB` gzipped JSONL, `{len(docs)}` independent documents, `{total_toks:,}` tokens via `{token_counter_label}`, `{total_chars:,}` UTF-8 chars)",
        f"- **Generated:** `{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}` via `scripts/build_calibration_corpus.py`",
        "- **License Guarantee:** **100% Apache-2.0 and MIT** (zero copyleft/CC-BY-SA, zero NC, zero gated repositories).",
        "- **Leakage Guarantee:** Uses only `train` and `validation` splits; zero overlap with `MultiHopRAG`, `GovReport`, or benchmark `test` splits.",
        "",
        "## Domain Breakdown & Default NoPE Mixture Weights",
        "",
        "| Domain | Docs | Tokens | Default NoPE Blend Weight | License(s) | Source Dataset(s) |",
        "| :--- | ---: | ---: | ---: | :--- | :--- |",
    ]
    for dom in ("prose", "code", "chat_tools", "math", "multilingual"):
        dlist = by_dom.get(dom, [])
        dtoks = sum(x["approx_tokens"] for x in dlist)
        lics = ", ".join(sorted({x["license"] for x in dlist}))
        srcs = ", ".join(sorted({x["source"] for x in dlist}))
        lines.append(
            f"| `{dom}` | {len(dlist)} | {dtoks:,} | {DEFAULT_DOMAIN_WEIGHTS[dom]:.2f} | {lics} | `{srcs}` |"
        )
    lines += [
        "",
        "## Upstream Source Shards & SPDX Licenses",
        "",
        "| Key | Hugging Face Repo | Split | Pinned File(s) | SPDX License |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for key, spec in SOURCES.items():
        fs = ", ".join(f"`{f}`" for f in spec["files"])
        lines.append(f"| `{key}` | `{spec['repo']}` | `{spec['split']}` | {fs} | `{spec['license']}` |")

    lines += [
        "",
        "## Regenerating or Scaling Up",
        "",
        "```bash",
        "# Rebuild default ~288K-token (32-doc) calibration corpus",
        "python scripts/build_calibration_corpus.py",
        "",
        "# Scale 2x (~576K tokens, 64 docs) for wider NoPE head dimensions (e.g. d_nope=128)",
        "python scripts/build_calibration_corpus.py --scale 2.0 --out data/isoindex_calibration_mix_2x.jsonl.gz",
        "",
        "# Also download MultiHopRAG + GovReport for full paper benchmark reproduction",
        "python scripts/build_calibration_corpus.py --download-paper-eval",
        "```",
        "",
    ]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description="Build/download permissive IsoIndex calibration corpus (+ optional paper eval data).")
    ap.add_argument("--out", default=DEFAULT_OUT_PATH, help="Output .jsonl.gz or .jsonl path")
    ap.add_argument("--license-doc", default=DEFAULT_LICENSE_DOC, help="Output Markdown data card / license manifest")
    ap.add_argument("--scale", type=float, default=1.0, help="Document count multiplier (1.0=32 docs ~288K tok; 2.0=64 docs ~576K tok)")
    ap.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed")
    ap.add_argument("--tokenizer", default=None, help="Optional HF tokenizer name/path for exact token counting")
    ap.add_argument("--local-files-only", action="store_true", help="Read only from local HF cache (no network)")
    ap.add_argument("--download-paper-eval", action="store_true", help="Also download MultiHopRAG & GovReport eval datasets into HF_HOME")
    ap.add_argument("--paper-eval-only", action="store_true", help="Only download paper eval datasets (skip building calibration mix)")
    args = ap.parse_args()

    if args.download_paper_eval or args.paper_eval_only:
        download_paper_eval_datasets(local_files_only=args.local_files_only)
        if args.paper_eval_only:
            return

    count_toks, counter_label = _make_token_counter(args.tokenizer, args.local_files_only)
    print(f"Building permissive multi-domain IsoIndex calibration mix (scale={args.scale}, seed={args.seed}, {counter_label})...", flush=True)

    rng = random.Random(args.seed)
    all_docs: list[dict] = []
    all_docs.extend(_build_prose_docs(rng, count_toks, args.scale, args.local_files_only))
    all_docs.extend(_build_code_docs(rng, count_toks, args.scale, args.local_files_only))
    all_docs.extend(_build_chat_tools_docs(rng, count_toks, args.scale, args.local_files_only))
    all_docs.extend(_build_math_docs(rng, count_toks, args.scale, args.local_files_only))
    all_docs.extend(_build_multilingual_docs(rng, count_toks, args.scale, args.local_files_only))

    # Hygiene assertions: unique SHA-256 hashes, unique prefixes, minimum length >= 8,000 tokens
    seen_hash = set()
    seen_prefix = set()
    for d in all_docs:
        txt = d["text"]
        h = hashlib.sha256(txt.encode("utf-8")).hexdigest()
        pref = txt[:256]
        assert h not in seen_hash, f"Duplicate document hash detected for {d['doc_id']}"
        assert pref not in seen_prefix, f"Duplicate 256-char prefix detected for {d['doc_id']}"
        seen_hash.add(h)
        seen_prefix.add(pref)
        d["sha256"] = h[:16]
        d["char_len"] = len(txt)
        d["approx_tokens"] = int(count_toks(txt))
        assert d["approx_tokens"] >= 7500, f"Doc {d['doc_id']} too short: {d['approx_tokens']} tokens"

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if args.out.endswith(".gz"):
        with open(args.out, "wb") as raw_f:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, compresslevel=9, mtime=0) as gz_f:
                with io.TextIOWrapper(gz_f, encoding="utf-8", newline="\n") as f:
                    for d in all_docs:
                        f.write(json.dumps(d, ensure_ascii=False) + "\n")
    else:
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            for d in all_docs:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

    write_license_doc(args.license_doc, all_docs, counter_label, args.out)

    by_dom = defaultdict(lambda: [0, 0])
    for d in all_docs:
        by_dom[d["domain"]][0] += 1
        by_dom[d["domain"]][1] += d["approx_tokens"]
    tot_toks = sum(d["approx_tokens"] for d in all_docs)
    print(f"\nWrote {len(all_docs)} docs ({tot_toks:,} tokens) -> {args.out} ({os.path.getsize(args.out) / 1024:.1f} KiB)", flush=True)
    for dom in ("prose", "code", "chat_tools", "math", "multilingual"):
        cnt, tks = by_dom[dom]
        print(f"  {dom:14s}: {cnt:2d} docs | {tks:7,d} tokens ({100.0 * tks / max(1, tot_toks):5.1f}%) | default NoPE w={DEFAULT_DOMAIN_WEIGHTS[dom]:.2f}", flush=True)
    print(f"Wrote data card -> {args.license_doc}", flush=True)


if __name__ == "__main__":
    main()
