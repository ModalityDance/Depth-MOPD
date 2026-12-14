#!/usr/bin/env python3
"""Reconstruct the code specialist's prepared candidate pool.

The published exclusion counts match this filter exactly. The result is the
17,320 candidates before the unpublished 64-prompt development holdout, so it
is not byte-identical to the missing ``code-train.jsonl`` (17,256 rows).
"""

import hashlib
import json
import re
from pathlib import Path

import pyarrow.parquet as pq

from transformers import AutoTokenizer

REVISION = "177913a7bd43791646ef6a43645caa3c871ab3db"
ROOT = Path("datasets/DeepCoder-Preview-Dataset")
TOKENIZER = "Qwen/Qwen3-4B"
OUTPUT = Path("datasets/code_teacher_prepared_candidates.jsonl")
INTERACTIVE = re.compile(r"interactive problem", re.I)
ALNUM = re.compile(r"[^a-z0-9]+")



def _tests(value):
    value = json.loads(value) if isinstance(value, str) else value
    if isinstance(value, dict) and "inputs" in value:
        pairs = list(zip(value["inputs"], value["outputs"], strict=True))
        return pairs, value.get("fn_name")
    if isinstance(value, list):
        pairs = [(item.get("input"), item.get("output")) for item in value]
        kind = value[0].get("type") if value else None
        return pairs, kind
    raise ValueError("unsupported tests")


def _reason(source, row, tokenizer):
    tests = json.loads(row["tests"]) if isinstance(row["tests"], str) else row["tests"]
    if source == "taco" and isinstance(tests, dict) and tests.get("fn_name"):
        return "function_call_task"
    if source == "primeintellect" and isinstance(tests, list) and tests and tests[0].get("type") == "function_call":
        return "unsupported_tests"
    pairs, _kind = _tests(tests)
    text_size = sum(len(str(item)) + len(str(other)) for item, other in pairs)
    if len(pairs) > 200 or len(pairs) < 5 or text_size > 4 * 1024 * 1024:
        return "test_budget"
    if any(not isinstance(item, str) or not isinstance(other, str) for item, other in pairs):
        return "non_text_io"
    problem = row["problem"] or ""
    if INTERACTIVE.search(problem):
        return "interactive_task"
    if len(tokenizer.encode(problem, add_special_tokens=False)) > 4096:
        return "prompt_too_long"
    return None


def main():
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, revision="1cfa9a7208912126459214e8b04321603b3df60c")
    counts = {}
    seen = set()
    kept = []
    for source in ("taco", "primeintellect", "lcbv5"):
        for path in sorted((ROOT / source).glob("train-*.parquet")):
            for index, row in enumerate(pq.read_table(path).to_pylist()):
                reason = _reason(source, row, tokenizer)
                if reason:
                    counts[reason] = counts.get(reason, 0) + 1
                    continue
                key = ALNUM.sub("", (row["problem"] or "").lower())
                if key in seen:
                    counts["duplicate_or_eval_overlap"] = counts.get("duplicate_or_eval_overlap", 0) + 1
                    continue
                seen.add(key)
                kept.append(
                    {
                        "source": source,
                        "source_path": str(path.relative_to(ROOT)),
                        "source_index": index,
                        "problem": row["problem"],
                        "starter_code": row.get("starter_code") or "",
                        "tests": row["tests"] if isinstance(row["tests"], str) else json.dumps(row["tests"]),
                        "dataset_revision": REVISION,
                    }
                )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    digest = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
    expected = {
        "function_call_task": 1049,
        "unsupported_tests": 1254,
        "test_budget": 1919,
        "non_text_io": 91,
        "interactive_task": 38,
        "prompt_too_long": 2,
        "duplicate_or_eval_overlap": 2614,
    }
    manifest = {
        "rows": len(kept),
        "sha256": digest,
        "output": str(OUTPUT),
        "excluded": counts,
        "expected_excluded": expected,
        "published_code_train_rows": 17256,
        "unpublished_development_holdout": 64,
        "note": "17,320 prepared candidates. The published code-train.jsonl is this pool minus 64 development prompts whose identities were not released.",
    }
    manifest_path = OUTPUT.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    if counts != expected or len(kept) != 17320:
        raise SystemExit(f"reconstruction counts diverged: {manifest}")
    print(f"wrote {len(kept)} rows to {OUTPUT}")
    print(f"sha256 {digest}")


if __name__ == "__main__":
    main()
