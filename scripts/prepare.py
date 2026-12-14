"""Prepare inputs locally. Never upload training rows or model weights."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from scripts.config import ROOT, SCALES, config

POOLS = {
    "qwen": (800, "ff49dc5db3e00524fa550ef1e43609f2bb7903efef5176c740626a9d6b469ee8"),
    "smollm3": (16623, "2ce5c999e124a24e300fdefdf571648a32fa29bab90dc0a1ca543f331f115a63"),
}
PROMPT_HASHES = {
    "qwen": "a9bfcfb4a8dc18ff3bfcc53ecad721716cf77d1bf298ea785cd670725ab4843b",
    "smollm3": "7b96fd01569355ff738539377ab62fc46b95af49272493308c18da4466b962bd",
}
DOMAINS = ("math_dapo", "codecontests", "instruction_following")


def check(path, pool, exact=False):
    import pyarrow.parquet as pq

    count, expected = POOLS[pool]
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if exact and digest != expected:
        raise ValueError(f"Unexpected SHA-256 for {pool}: {digest}")
    roles = ["system", "user"] if pool == "smollm3" else ["user"]
    counts = Counter()
    prompts = hashlib.sha256()
    for batch in pq.ParquetFile(path).iter_batches(columns=["data_source", "prompt"], batch_size=256):
        for row in batch.to_pylist():
            prompts.update(json.dumps(row, sort_keys=True, separators=(",", ":")).encode() + b"\n")
            counts[row["data_source"]] += 1
            if [m["role"] for m in row["prompt"]] != roles or not all(
                m["content"].strip() for m in row["prompt"]
            ):
                raise ValueError(f"Expected nonempty messages with roles {roles}")
    if counts != Counter(dict.fromkeys(DOMAINS, count)):
        raise ValueError(f"Unexpected training pool {counts}")
    if prompts.hexdigest() != PROMPT_HASHES[pool]:
        raise ValueError(f"Prompt text or ordering differs from the {pool} training pool")
    print(f"{path} {dict(counts)} SHA-256={digest} original_bytes={digest == expected}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scale", choices=SCALES)
    parser.add_argument("--models", action="store_true", help="Fetch student and specialists")
    parser.add_argument("--data", type=Path, help="Validate a local training parquet")
    parser.add_argument("--exact", action="store_true", help="Require original parquet bytes")
    args = parser.parse_args()
    spec = config(args.scale)
    if not (args.models or args.data):
        parser.error("Specify --models and/or --data")
    if args.data:
        check(args.data, spec["pool"], args.exact)
    if args.models:
        from huggingface_hub import snapshot_download

        for role, model in spec["models"].items():
            dest = ROOT / "models" / args.scale / role
            snapshot_download(model["id"], revision=model["revision"], local_dir=dest,
                              ignore_patterns=["*.gguf", "*.onnx", "*.h5", "*.msgpack"])
            print(role, dest)


if __name__ == "__main__":
    main()
