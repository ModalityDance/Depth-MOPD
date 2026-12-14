"""Score generated programs only through a separately deployed SandboxFusion."""
import base64
import hashlib
import io
import json
import pickle
import re
import zlib
from functools import lru_cache
from pathlib import Path

import requests


class _StringReader(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError("Unexpected object in encoded test cases")


def lcb_tests(meta):
    public = meta["public_test_cases"]
    private = meta["private_test_cases"]
    if isinstance(public, str):
        public = json.loads(public)
    if isinstance(private, str):
        try:
            private = json.loads(private)
        except ValueError:
            data = zlib.decompress(base64.b64decode(private))
            private = json.loads(_StringReader(io.BytesIO(data)).load())
    details = meta.get("metadata") or {}
    if isinstance(details, str):
        details = json.loads(details)
    tests = public + private
    if not tests:
        raise ValueError("No test cases")
    return {"inputs": [t["input"] for t in tests], "outputs": [t["output"] for t in tests],
            "fn_name": details.get("func_name")}


@lru_cache
def harness():
    path = Path("external/LiveCodeBench/lcb_runner/evaluation/testing_util.py")
    if hashlib.sha256(path.read_bytes()).hexdigest() != "b7cb6a8a69807bb868150a61742e25d7bb5328bbe01d514471b6ec43c9fa9ed2":
        raise ValueError("Expected pinned LiveCodeBench checker")
    return path.read_text()


def official_lcb(url, tests, response):
    lines = response.split("\n")
    fences = [i for i, line in enumerate(lines) if "```" in line]
    if len(fences) < 2:
        return False
    program = "\n".join(lines[fences[-2] + 1:fences[-1]])
    if not program.strip():
        return False
    count = len(tests["inputs"])
    timeout = 7 * count + 5
    sample = {"input_output": json.dumps(tests)}
    encoded = base64.b64encode(zlib.compress(json.dumps([program, sample]).encode())).decode()
    wrapper = f"""import json, base64, zlib
namespace = {{"__name__": "official_lcb"}}
exec({harness()!r}, namespace)
program, sample = json.loads(zlib.decompress(base64.b64decode({encoded!r})))
try:
    results, _ = namespace["run_test"](sample, test=program, timeout=6)
    passed = len(results) == {count} and all(bool(x > 0) for x in results)
except BaseException:
    passed = False
print("__LCB_RESULT__" + json.dumps(passed))
"""
    reply = requests.post(url, json=dict(language="python", code=wrapper, stdin="", compile_timeout=20,
                                         run_timeout=timeout, memory_limit_MB=4096, files={}, fetch_files=[]),
                          timeout=timeout + 90)
    reply.raise_for_status()
    run = reply.json().get("run_result") or {}
    if run.get("status") in ("TimeLimitExceeded", "MemoryLimitExceeded") or run.get("return_code") == -11:
        return False
    last = run.get("stdout", "").strip().split("\n")[-1]
    if last not in ("__LCB_RESULT__true", "__LCB_RESULT__false"):
        raise RuntimeError(f"Missing LiveCodeBench verdict ({run.get('status')})")
    return last.endswith("true")


def judge(url, task, tests, response):
    from verl.utils.reward_score.sandbox_fusion import utils

    utils.API_TIMEOUT = 180
    if task == "codecontests":
        blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", response, re.S | re.I)
    else:
        blocks = re.findall(r"```(?:\w+)?\n(.*?)```", response, re.S)
    if not blocks:
        return False
    if not tests["inputs"] or len(tests["inputs"]) != len(tests["outputs"]):
        raise ValueError("Invalid test case count")
    for i, (stdin, expected) in enumerate(zip(tests["inputs"], tests["outputs"], strict=True)):
        result, info = utils._process_single_case(
            i, stdin, expected, url, blocks[-1].strip(), 10 if task == "codecontests" else 6,
            1024, "python", None, tests.get("fn_name"), True,
        )
        if result == -1:
            raise RuntimeError(f"SandboxFusion error on test {i}: {info.get('status')}")
        if result is not True:
            return False
    return True
