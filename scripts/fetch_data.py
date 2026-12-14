"""Download upstream inputs to datasets/ without redistributing them."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import urlopen

from evaluation.contests import TEST_FILENAME, ensure_test_parquet
from evaluation.protocol import SMOL_FILES
from scripts.build_multiteacher_math_code_data import DEEPCODER_DATASET_REVISION

ROOT = Path("datasets")
OPD = "https://raw.githubusercontent.com/thunlp/OPD/87d4f704aa8e895f133118eef720606d388d52cc/datasets"


def download(url, name, sha):
    path = ROOT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        with urlopen(url, timeout=120) as src, path.with_suffix(".part").open("wb") as dst:
            shutil.copyfileobj(src, dst)
        path.with_suffix(".part").replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Unexpected contents for {path}")


def aimo():
    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets import load_dataset

    path = ROOT / "AIMO/test.parquet"
    if path.is_file():
        return
    splits = load_dataset("project-numina/aimo-validation-amc")
    rows = []
    for item in next(s for s in splits.values() if len(s) == 83):
        text = item.get("prompt", item.get("problem"))
        answer = str(float(item["answer"]))
        rows.append({"prompt": [{"role": "user", "content": text +
                     r" Please reason step by step, and put your final answer within \boxed{}."}],
                     "reward_model": {"ground_truth": answer}})
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def hir():
    from huggingface_hub import HfApi, hf_hub_download

    out = ROOT / "HIR_trainv1_rubrics_processed.jsonl"
    if out.exists():
        return
    repo = "TURLEing/Rubrics-To-Tokens"
    paths = HfApi().list_repo_files(repo, repo_type="dataset")
    files = [name for name in paths if Path(name).name == out.name]
    if len(files) != 1:
        raise FileNotFoundError(f"Supply the original {out} from {repo}")
    shutil.copyfile(hf_hub_download(repo, files[0], repo_type="dataset"), out)


def main():
    from huggingface_hub import snapshot_download
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("purpose", choices=("train", "eval"))
    p.add_argument("pool", choices=("qwen", "smollm3"))
    args = p.parse_args()
    train = args.purpose == "train"
    smol = args.pool == "smollm3"
    files = []
    if train:
        download(OPD + "/dapo-math-17k.parquet", "dapo-math-17k.parquet",
                 "039f3afd689c846985bd2bf58e55a2210a8b08a1a9e1f60dbc07107a5f341925")
        hir()
        files.extend(f"{source}/train-{'*' if smol else '00000'}-of-*.parquet"
                     for source in ("taco", "primeintellect", "lcbv5"))
    if not train or smol:
        aimo()
        if train or not smol:
            for name, digest in (
                ("AIME24", "dc3ae15e0236828eb95033a68aab60e19da7ea1afdaad80e26924e5f82d3d96f"),
                ("AIME25", "14ee9a0e8d79cba76c62247bc5ebee1647e023eccf60e31994e279113777dad2"),
            ):
                download(f"{OPD}/test_data/{name}/test.parquet", f"{name}/test.parquet", digest)
            files.append("lcbv5/test-*.parquet")
            download("https://raw.githubusercontent.com/google-research/google-research/"
                     "e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval/input_data.jsonl",
                     "ifeval.jsonl", "67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49")
    if not train:
        ensure_test_parquet(ROOT / TEST_FILENAME)
        files.append("codeforces/test-*.parquet")
        if not smol:
            download("https://raw.githubusercontent.com/allenai/IFBench/"
                     "1c40f0c10d9b5c5c2f10a175a28007ebb64f7f4d/data/IFBench_test.jsonl",
                     "ifbench.jsonl", "d2ada7da94a38cfe406351614c4e686846ed2da6d1b339db95fa5ead19554a4a")
    snapshot_download("agentica-org/DeepCoder-Preview-Dataset", repo_type="dataset",
                      revision=DEEPCODER_DATASET_REVISION, allow_patterns=files,
                      local_dir=ROOT / "DeepCoder-Preview-Dataset")
    if smol:
        snapshot_download("BytedTsinghua-SIA/Open-MOPD-Data", repo_type="dataset",
                          allow_patterns=["eval/" + path for path in SMOL_FILES.values()], local_dir=ROOT)
        if train:
            spec = json.loads(Path("configs/7b.json").read_text())["models"]["student"]
            snapshot_download(spec["id"], revision=spec["revision"], local_dir="models/7b/student",
                              allow_patterns=["*.json", "*.txt", "*.jinja", "*.model"])


if __name__ == "__main__":
    main()
