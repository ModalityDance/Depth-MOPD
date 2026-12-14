"""Prepend the original domain system messages to the balanced pool in file order."""
import argparse
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from evaluation.protocol import SMOL_FILES
from scripts.prepare import check


def systems(data):
    result = {}
    for domain, name in (("math_dapo", "aime24"), ("codecontests", "lcb"), ("instruction_following", "ifeval")):
        table = pq.read_table(data / "eval" / SMOL_FILES[name], columns=["prompt"])
        turns = table.column("prompt").to_pylist()
        texts = {messages[0]["content"] for messages in turns if messages[0]["role"] == "system"}
        if len(texts) != 1:
            raise ValueError(f"Unexpected system messages for {domain}")
        result[domain] = texts.pop()
    return result


def build(source, data, output):
    templates = systems(data)
    rows = pq.read_table(source).to_pylist()
    for row in rows:
        if [m["role"] for m in row["prompt"]] != ["user"]:
            raise ValueError("Expected a single user turn")
        row["prompt"].insert(0, {"role": "system", "content": templates[row["data_source"]]})
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    pq.write_table(pa.Table.from_pylist(rows), output, compression="zstd", row_group_size=128)
    check(output, "smollm3")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("datasets/balanced.parquet"))
    parser.add_argument("--data", type=Path, default=Path("datasets"))
    parser.add_argument("--output", type=Path, default=Path("data/smollm3.parquet"))
    args = parser.parse_args()
    build(args.source, args.data, args.output)
