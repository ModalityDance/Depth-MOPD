#!/usr/bin/env python3
"""Build the fixed full Math + prepared DeepCoder pool for multi-teacher OPD."""

import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from build_multiteacher_math_code_data import (
    DEEPCODER_DATASET_REVISION,
    format_deepcoder_question,
    normalize_tests,
)


MATH = Path("datasets/dapo-math-17k.parquet")
CODE = Path("datasets/code_teacher_prepared_candidates.jsonl")
OUTPUT = Path("datasets/multiteacher_math_dapo_code_teacher_prepared.parquet")

SCHEMA = pa.schema(
    [
        pa.field("data_source", pa.string()),
        pa.field("prompt", pa.list_(pa.struct([pa.field("role", pa.string()), pa.field("content", pa.string())]))),
        pa.field("ability", pa.string()),
        pa.field("reward_model", pa.struct([pa.field("style", pa.string()), pa.field("ground_truth", pa.string())])),
        pa.field("extra_info", pa.struct([
            pa.field("index", pa.string()),
            pa.field("source", pa.string()),
            pa.field("source_index", pa.string()),
            pa.field("source_path", pa.string()),
            pa.field("dataset_revision", pa.string()),
        ])),
    ]
)


def main() -> None:
    if OUTPUT.exists():
        raise SystemExit(f"Refusing to overwrite {OUTPUT}")
    counts = {"math_dapo": 0, "codecontests": 0}
    buffer = []
    with pq.ParquetWriter(OUTPUT, SCHEMA, compression="snappy") as writer:
        def append(row):
            buffer.append(row)
            if len(buffer) >= 128:
                writer.write_table(pa.Table.from_pylist(buffer, schema=SCHEMA), row_group_size=128)
                buffer.clear()

        for batch in pq.ParquetFile(MATH).iter_batches(batch_size=128):
            for row in batch.to_pylist():
                row["extra_info"] = {"index": str(row["extra_info"]["index"])}
                append(row)
                counts["math_dapo"] += 1

        with CODE.open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                source = item["source"]
                source_index = item["source_index"]
                prompt = format_deepcoder_question(item["problem"], item.get("starter_code") or None)
                tests = normalize_tests(item["tests"])
                append({
                    "data_source": "codecontests",
                    "prompt": [{"role": "user", "content": prompt}],
                    "ability": "CODE",
                    "reward_model": {"style": "sandbox_fusion", "ground_truth": json.dumps(tests)},
                    "extra_info": {
                        "index": f"{source}:{source_index}",
                        "source": source,
                        "source_index": str(source_index),
                        "source_path": item["source_path"],
                        "dataset_revision": DEEPCODER_DATASET_REVISION,
                    },
                })
                counts["codecontests"] += 1

        if buffer:
            writer.write_table(pa.Table.from_pylist(buffer, schema=SCHEMA), row_group_size=128)

    assert counts == {"math_dapo": 17917, "codecontests": 17320}, counts
    digest = hashlib.sha256()
    with OUTPUT.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    manifest = {
        "rows": sum(counts.values()),
        "output_sha256": digest.hexdigest(),
        "pool_mode": "code_teacher_prepared",
        "data_source_counts": counts,
        "code_rows": counts["codecontests"],
        "development_holdout_included": 64,
        "harness": "agentica-project/rllm DeepCoder single-turn prompt contract",
        "reward_semantics": "all_tests_pass_binary_validation_only",
        "deepcoder_dataset_revision": DEEPCODER_DATASET_REVISION,
        "source_code_candidates_sha256": json.loads(Path("datasets/code_teacher_prepared_candidates.manifest.json").read_text())["sha256"],
    }
    Path(str(OUTPUT) + ".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {OUTPUT}: {manifest['rows']} rows, sha256={digest.hexdigest()}")


if __name__ == "__main__":
    main()
