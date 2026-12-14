#!/usr/bin/env python3
"""Build a balanced prompt pool from the established Math, Code and HIR sources."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata

import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer

DOMAINS = ("math_dapo", "codecontests", "instruction_following")
HIR_SHA256 = "d6690a29cd4f24a3627dd8d48e78953191d0c97ad6acb92cdaf2bf5f1b67568a"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def normalize(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text)).casefold()).strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for flag in ("baseline", "math-code-pool", "hir", "tokenizer", "ifeval-prompts", "math-eval-dir", "lcb-glob", "output"):
        ap.add_argument("--" + flag, required=True)
    ap.add_argument("--seed", type=int, default=20261030)
    ap.add_argument("--max-prompt-tokens", type=int, default=2048)
    args = ap.parse_args()
    baseline, pool, hir = map(Path, (args.baseline, args.math_code_pool, args.hir))
    output = Path(args.output)
    manifest = Path(str(output) + ".manifest.json")
    if output.exists() or manifest.exists():
        raise SystemExit("Refusing to overwrite an existing output or manifest")
    if sha(hir) != HIR_SHA256:
        raise ValueError("HIR source hash does not match the original experiment")

    # Match only the exposed evaluation inputs; this is not a near-duplicate audit.
    if_bench = {normalize(json.loads(x)["prompt"]) for x in Path(args.ifeval_prompts).read_text().splitlines() if x}
    math_bench = set()
    for name in ("AIME24", "AIME25", "AIMO"):
        for row in pq.read_table(Path(args.math_eval_dir) / name / "test.parquet", columns=["prompt"]).to_pylist():
            math_bench.add(normalize(row["prompt"][0]["content"]))
    import glob
    lcb_files = sorted(map(Path, glob.glob(args.lcb_glob)))
    if len(lcb_files) != 8:
        raise ValueError(f"Expected 8 LCB shards, got {len(lcb_files)}")
    code_bench = set()
    for path in lcb_files:
        code_bench.update(normalize(x) for x in pq.read_table(path, columns=["problem"]).column("problem").to_pylist())
    if len(if_bench) != 541 or len(code_bench) != 279:
        raise ValueError("Unexpected IF or code evaluation prompt counts")
    math_bench = {x for x in math_bench if len(x) >= 40}
    code_bench = {x for x in code_bench if len(x) >= 40}

    schema = pq.read_schema(baseline)
    columns = schema.names
    candidates = {d: [] for d in DOMAINS}
    seen = {d: set() for d in DOMAINS}
    stats = {d: Counter() for d in DOMAINS}

    def ingest(row, origin):
        domain = row["data_source"]
        if domain not in candidates:
            raise ValueError(f"Unexpected domain {domain}")
        stats[domain]["input_" + origin] += 1
        prompt = row.get("prompt")
        if not isinstance(prompt, list) or len(prompt) != 1 or prompt[0].get("role") != "user":
            stats[domain]["invalid_prompt"] += 1
            return
        text = prompt[0].get("content")
        if not isinstance(text, str) or not text.strip():
            stats[domain]["invalid_prompt"] += 1
            return
        key = normalize(text)
        # Code harness wraps the raw problem; compare the problem text itself.
        if domain == "codecontests":
            parts = text.split("\n\n", 1)
            if len(parts) == 2:
                key_problem = normalize(parts[1].split("### Format:", 1)[0])
            else:
                key_problem = key
            overlap = key_problem in code_bench
        elif domain == "instruction_following":
            overlap = key in if_bench
        else:
            overlap = any(e in key or key in e for e in math_bench if min(len(e), len(key)) >= 40)
        if overlap:
            stats[domain]["evaluation_exact_overlap"] += 1
            return
        if key in seen[domain]:
            stats[domain]["duplicate_prompt"] += 1
            return
        seen[domain].add(key)
        candidates[domain].append((origin, {k: row.get(k) for k in columns}))

    for batch in pq.ParquetFile(baseline).iter_batches(batch_size=128):
        for row in batch.to_pylist():
            ingest(row, "baseline")
    for batch in pq.ParquetFile(pool).iter_batches(batch_size=128):
        for row in batch.to_pylist():
            ingest(row, "pool")
    with hir.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            if row.get("messages") != [{"role": "user", "content": row.get("prompt")}]:
                raise ValueError(f"Unexpected HIR format at {index}")
            ingest({"data_source": "instruction_following", "prompt": row["messages"], "ability": "IF",
                    "reward_model": {"ground_truth": "", "style": "ifeval"},
                    "extra_info": {"index": str(row["id"]), "source": "TURLEing/Rubrics-To-Tokens",
                                   "source_index": str(index), "source_type": row["source"],
                                   "question": row["question"],
                                   "rubrics_json": json.dumps(row["rubrics"], ensure_ascii=False),
                                   "ground_truth_json": json.dumps(row["ground_truth"], ensure_ascii=False)}}, "hir")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True, local_files_only=True)
    usable = {d: [] for d in DOMAINS}
    for domain in DOMAINS:
        for idx, (origin, row) in enumerate(candidates[domain], 1):
            try:
                length = len(tokenizer.apply_chat_template(row["prompt"], add_generation_prompt=True,
                                                          enable_thinking=True))
            except Exception as exc:
                raise RuntimeError(f"Tokenizer failed on {domain} candidate {idx}") from exc
            if length > args.max_prompt_tokens:
                stats[domain]["overlong"] += 1
                continue
            usable[domain].append((origin, row))
            if idx % 2000 == 0:
                print(f"{domain}: checked {idx}/{len(candidates[domain])}", flush=True)
        stats[domain]["usable"] = len(usable[domain])

    count = min(len(v) for v in usable.values())
    if not count:
        raise ValueError("No balanced candidates")
    rng = random.Random(args.seed)
    result = []
    for domain in DOMAINS:
        originals = [r for o, r in usable[domain] if o == "baseline"]
        extra = [r for o, r in usable[domain] if o != "baseline"]
        if len(originals) > count:
            raise ValueError("Cannot retain all usable baseline rows at balanced size")
        chosen = originals + rng.sample(extra, count - len(originals))
        result.extend(chosen)
        stats[domain]["selected_baseline"] = len(originals)
        stats[domain]["selected_total"] = len(chosen)
    rng.shuffle(result)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".tmp")
    pq.write_table(pa.Table.from_pylist(result, schema=schema), tmp, compression="zstd")
    result_hash = sha(tmp)
    tmp.rename(output)
    record = {"rows": len(result), "per_domain": count, "seed": args.seed,
              "counts": {d: dict(stats[d]) for d in DOMAINS},
              "inputs": {str(p): sha(p) for p in (baseline, pool, hir)},
              "tokenizer": args.tokenizer, "max_prompt_tokens": args.max_prompt_tokens,
              "template": "native add_generation_prompt=True enable_thinking=True",
              "evaluation_audit": "normalized exact IF and code problem matches; normalized substring Math; not near-duplicate detection",
              "benchmark_inputs": {str(p): sha(p) for p in [Path(args.ifeval_prompts), *lcb_files,
                                      *(Path(args.math_eval_dir) / n / 'test.parquet' for n in ('AIME24', 'AIME25', 'AIMO'))]},
              "code_pool_caveat": "Prepared 17320 candidates include 64 unreleased-identity development holdout items; not identical to published 17256-row training split.",
              "output_sha256": result_hash}
    manifest.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(record, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
