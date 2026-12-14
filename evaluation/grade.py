"""CPU grading for a complete generation. Reuse successful task scores on restart."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
from statistics import mean
import sys

from evaluation.code import judge, lcb_tests, official_lcb
from evaluation.protocol import CODE, IF, TASKS, records, sampling, validate
from evaluation.summarize import summarize


def integer(text):
    text = str(text).strip()
    boxed = re.findall(r"\\boxed\{([^}]*)\}", text)
    if boxed:
        digits = re.findall(r"-?\d+", boxed[-1].replace(",", ""))
        return int(digits[-1]) if digits else boxed[-1].strip()
    for line in reversed(text.splitlines()):
        digits = re.findall(r"-?\d+", line.replace(",", ""))
        if len(digits) == 1 and re.fullmatch(r"\d{1,3}", digits[0]):
            return int(digits[0])
    digits = re.findall(r"-?\d+", text.replace(",", ""))
    return int(digits[-1]) if digits else text


def instructions(scale, task, rows, generated):
    from langdetect import DetectorFactory

    DetectorFactory.seed = 0
    sys.path.insert(0, str(Path("external/google-research").resolve()))
    sys.path.insert(0, str(Path("external/IFBench").resolve()))
    from instruction_following_eval import evaluation_lib as google, instructions_registry as google_registry

    if task == "ifbench":
        try:
            registry = importlib.import_module("instructions_registry")
        except ModuleNotFoundError:
            registry = importlib.import_module("ifbench.instructions_registry")
            sys.modules["instructions_registry"] = registry
        checker = importlib.import_module("evaluation_lib")
    else:
        checker, registry = google, google_registry
    totals = Counter()
    for row, outputs in zip(rows, generated, strict=True):
        info = row["metadata"]
        ids = info["instruction_id_list"]
        prompt = info["prompt"]
        kwargs = info["kwargs"]
        if scale == "3b":
            if isinstance(kwargs, str):
                kwargs = json.loads(kwargs)
            for name, cls in google_registry.INSTRUCTION_DICT.items():
                registry.INSTRUCTION_DICT.setdefault(name, cls)
            filtered = []
            for i, name in enumerate(ids):
                allowed = registry.INSTRUCTION_DICT[name](name).get_instruction_args_keys() or []
                item = kwargs[i] if i < len(kwargs) else {}
                filtered.append({k: int(v) if isinstance(v, float) and v.is_integer() else v
                                 for k, v in item.items() if v is not None and k in allowed})
            kwargs = filtered
            prompt = str(row["prompt"])
        example = checker.InputExample(key=info["key"], instruction_id_list=ids, prompt=prompt, kwargs=kwargs)
        for text in outputs["responses"]:
            if scale == "3b":
                answer = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
            else:
                answer = text.rsplit("</think>", 1)[-1]
                if (task == "ifbench" or scale == "7b") and "</think>" not in text:
                    answer = ""
                for marker in ("<|im_end|>", "<｜end▁of▁sentence｜>", "<|endoftext|>"):
                    answer = answer.removesuffix(marker).rstrip()
            for mode in ("strict", "loose"):
                result = getattr(checker, "test_instruction_following_" + mode)(example, {prompt: answer.strip()})
                totals[mode + "_prompt"] += int(result.follow_all_instructions)
                totals[mode + "_instruction"] += int(sum(result.follow_instruction_list))
            totals["prompt"] += 1
            totals["instruction"] += len(ids)
    return {f"{m}_{u}": 100 * totals[f"{m}_{u}"] / totals[u]
            for m in ("strict", "loose") for u in ("prompt", "instruction")}


def grade(scale, task, rows, generated, url, workers):
    if task in IF:
        metrics = instructions(scale, task, rows, generated)
        return {"score": mean(metrics.values()), "metrics": metrics}
    if task in CODE:
        official = task == "lcb" and scale == "3b"
        if official:
            for row in rows:
                row["tests"] = lcb_tests(row["metadata"])

        def score(pair):
            row, text = pair
            if official:
                return official_lcb(url, row["tests"], text)
            return judge(url, task, row["tests"], text)
    else:
        from verl.utils.reward_score.math_evaluation import grade_answer_verl

        def score(pair):
            row, text = pair
            if scale == "3b":
                return integer(text) == integer(row["answer"])
            return bool(grade_answer_verl(text, row["answer"]))

    jobs = [(row, text) for row, output in zip(rows, generated, strict=True) for text in output["responses"]]
    if task in CODE:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            verdicts = list(pool.map(score, jobs))
    else:
        verdicts = list(map(score, jobs))
    n = len(generated[0]["responses"])
    return {"score": 100 * mean(verdicts), "pass_at_n": 100 * mean(
        any(verdicts[i:i + n]) for i in range(0, len(verdicts), n)), "verdicts": verdicts}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--data", type=Path, default=Path("datasets"))
    p.add_argument("--sandbox", default=os.getenv("SANDBOX_URL", "http://127.0.0.1:8080/run_code"))
    p.add_argument("--workers", type=int, default=4, help="Simultaneous sandbox grading jobs")
    args = p.parse_args()
    run = json.loads((args.run / "run.json").read_text())
    scale = run["scale"]
    scores = {}
    for task in TASKS:
        path = args.run / f"{task}.jsonl"
        cached = args.run / f"{task}.graded.json"
        if run["protocol"][task] != sampling(scale, task):
            raise ValueError(f"Sampling mismatch for {task}")
        with path.open() as stream:
            generated = list(map(json.loads, stream))
        rows = records(args.data, scale, task)
        validate(rows, generated, sampling(scale, task)["n"])
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if cached.exists():
            result = json.loads(cached.read_text())
            if result["sha256"] != digest or result["scale"] != scale:
                raise ValueError(f"Stale score for {task}")
        else:
            result = grade(scale, task, rows, generated, args.sandbox, args.workers)
            result.update(sha256=digest, scale=scale)
            temp = cached.with_suffix(".tmp")
            temp.write_text(json.dumps(result))
            temp.replace(cached)
        scores[task] = result["score"]
        print(task, scores[task], flush=True)
    (args.run / "scores.json").write_text(json.dumps({scale: scores}, indent=2))
    print(json.dumps(summarize(scale, scores), indent=2))


if __name__ == "__main__":
    main()
