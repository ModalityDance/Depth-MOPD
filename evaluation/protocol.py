"""One input record per problem. Keep reference answers out of generation prompts."""
from functools import lru_cache
import hashlib
import json

from scripts.config import config

MATH = ("aime24", "aime25", "aimo")
CODE = ("lcb", "codecontests", "codeelo")
IF = ("ifeval", "ifbench")
DOMAINS = {"math": MATH, "code": CODE, "if": IF}
TASKS = MATH + CODE + IF
COUNTS = dict(zip(TASKS, (30, 30, 83, 279, 165, 408, 541, 300), strict=True))
SMOL_FILES = {
    "aime24": "math/aime24.parquet", "aime25": "math/aime25.parquet",
    "lcb": "code/livecodebench_v5.parquet",
    "ifeval": "if/ifeval_aligned.parquet", "ifbench": "if/ifbench_test_aligned.parquet",
}


def count(scale, task):
    return 167 if scale == "3b" and task == "lcb" else COUNTS[task]


@lru_cache
def sampling(scale, task):
    protocol = config("evaluation")
    if task in protocol["shared"]:
        return protocol["shared"][task]
    group = "smollm3" if scale == "3b" else "qwen"
    key = "math" if task in MATH else task
    if task == "ifeval" and group == "qwen":
        key += "_" + scale
    return protocol[group][key]


def user(content):
    return [{"role": "user", "content": content}]


def records(data, scale, task):
    import pyarrow.parquet as pq

    if scale == "3b" and task in SMOL_FILES:
        rows = pq.read_table(data / "eval" / SMOL_FILES[task]).to_pylist()
        for row in rows:
            if isinstance(row["prompt"], str):
                row["prompt"] = json.loads(row["prompt"])
            if isinstance(row["metadata"], str):
                row["metadata"] = json.loads(row["metadata"])
            if [m["role"] for m in row["prompt"]] != ["system", "user"]:
                raise ValueError("Expected original system and user turns")
    elif task in MATH:
        rows = []
        if scale == "3b":
            system = records(data, scale, "aime24")[0]["prompt"][0]
        for row in pq.read_table(data / task.upper() / "test.parquet").to_pylist():
            text = row["prompt"][0]["content"]
            answer = str(row["reward_model"]["ground_truth"]).strip()
            if scale == "3b":
                prompt = [system, *user(text)]
                answer = str(int(float(answer)))
            else:
                prompt = user(text.strip() + r" Please reason step by step, and put your final answer within \boxed{}.")
            rows.append({"prompt": prompt, "answer": answer})
    elif task in IF:
        with (data / f"{task}.jsonl").open() as f:
            rows = [{"prompt": user(row["prompt"]), "metadata": row} for row in map(json.loads, f)]
        if len({row["metadata"]["key"] for row in rows}) != len(rows):
            raise ValueError("Duplicate instruction key")
    elif task == "codecontests":
        from evaluation.contests import load_deepmind_codecontests165_rows, TEST_FILENAME
        rows = load_deepmind_codecontests165_rows(data / TEST_FILENAME)
        for row in rows:
            row["prompt"] = user(row["question"])
    else:
        from scripts.build_multiteacher_math_code_data import format_deepcoder_question, normalize_tests
        sub = "lcbv5" if task == "lcb" else "codeforces"
        shards = sorted((data / "DeepCoder-Preview-Dataset" / sub).glob("test-*.parquet"))
        if len(shards) != (8 if task == "lcb" else 1):
            raise ValueError(f"Incomplete {sub} test shards")
        rows = []
        for path in shards:
            for item in pq.read_table(path).to_pylist():
                meta = item.get("metadata") or {}
                if isinstance(meta, str):
                    meta = json.loads(meta) or {}
                starter = item.get("starter_code") or ""
                question = format_deepcoder_question(item["problem"], starter if starter.strip() else None)
                tests = normalize_tests(item["tests"], fn_name=meta.get("func_name") or meta.get("fn_name"))
                rows.append({"prompt": user(question), "tests": tests})
    if len(rows) != count(scale, task):
        raise ValueError(f"{task} expected {count(scale, task)} problems, found {len(rows)}")
    return rows


def fingerprint(row):
    return hashlib.sha256(json.dumps(row, sort_keys=True, default=str).encode()).hexdigest()


def validate(rows, responses, n):
    if len(rows) != len(responses):
        raise ValueError("Incomplete problem coverage")
    for i, (row, result) in enumerate(zip(rows, responses, strict=True)):
        if result["index"] != i or result["sha256"] != fingerprint(row):
            raise ValueError(f"Changed problem or order at row {i}")
        samples = result["responses"]
        if not isinstance(samples, list) or len(samples) != n or not all(isinstance(x, str) for x in samples):
            raise ValueError(f"Expected {n} responses at row {i}")
