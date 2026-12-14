"""Submit all prompts and sampling parameters in a single offline vLLM call."""
import argparse
import json
import os
from pathlib import Path

from evaluation.protocol import IF, MATH, TASKS, fingerprint, records, sampling, validate
from evaluation.stop_tokens import special_stop_token_ids
from scripts.config import SCALES, config


def request(tokenizer, scale, task, index, row):
    from verl.utils.chat_templates import (
        RLLM_DEEPSEEK_QWEN_CHAT_TEMPLATE,
        RLLM_DEEPSEEK_QWEN_NO_PREASSISTANT_EOS_CHAT_TEMPLATE,
    )
    kwargs = {}
    params = sampling(scale, task).copy()
    if task == "codeelo":
        kwargs["enable_thinking"] = scale == "3b"
        params.update(seed=params["seed"] + index // 8 * 8, stop_token_ids=[tokenizer.eos_token_id])
    elif scale == "3b" or task in MATH:
        kwargs["enable_thinking"] = True
    elif task in IF:
        if task == "ifeval" and scale == "1.5b":
            kwargs["chat_template"] = RLLM_DEEPSEEK_QWEN_NO_PREASSISTANT_EOS_CHAT_TEMPLATE
        params.update(seed=params["seed"] + int(row["metadata"]["key"]), skip_special_tokens=False)
    else:
        kwargs["chat_template"] = RLLM_DEEPSEEK_QWEN_CHAT_TEMPLATE
    ids = tokenizer.apply_chat_template(row["prompt"], tokenize=True, add_generation_prompt=True, **kwargs)
    if scale == "3b" and task not in ("codecontests", "codeelo"):
        params.update(max_tokens=min(params["max_tokens"], 32768 - len(ids)), stop_token_ids=[128012])
    elif task in MATH:
        params["stop_token_ids"] = special_stop_token_ids(tokenizer) or None
    if params["max_tokens"] <= 0 or len(ids) + params["max_tokens"] > 40960:
        raise ValueError(f"Context overflow for {task} problem {index}")
    return {"prompt_token_ids": ids}, params


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scale", choices=SCALES)
    p.add_argument("--model", help="Hugging Face ID or path")
    p.add_argument("--data", type=Path, default=Path("datasets"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tp", type=int, default=4)
    args = p.parse_args()
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from vllm import LLM, SamplingParams

    model = args.model or config(args.scale)["checkpoint"]
    if Path(model).exists():
        model = str(Path(model).resolve())
    identity = dict(model=model, scale=args.scale, tp=args.tp,
                    protocol={k: sampling(args.scale, k) for k in TASKS})
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "run.json").write_text(json.dumps(identity, indent=2))
    datasets = {task: records(args.data, args.scale, task) for task in TASKS}
    llm = LLM(model=model, tensor_parallel_size=args.tp, dtype="bfloat16", max_model_len=40960,
              gpu_memory_utilization=0.9, generation_config="vllm", seed=0)
    tokenizer = llm.get_tokenizer()
    prompts, params, destinations = [], [], []
    grouped = {}
    for task, rows in datasets.items():
        grouped[task] = []
        for index, row in enumerate(rows):
            prompt, options = request(tokenizer, args.scale, task, index, row)
            prompts.append(prompt)
            params.append(SamplingParams(**options))
            result = dict(index=index, sha256=fingerprint(row), responses=[])
            grouped[task].append(result)
            destinations.append(result)
    outputs = llm.generate(prompts, params, use_tqdm=True)
    for result, out in zip(destinations, outputs, strict=True):
        result["responses"] = [s.text for s in sorted(out.outputs, key=lambda item: item.index)]
    for task, results in grouped.items():
        validate(datasets[task], results, identity["protocol"][task]["n"])
        with (args.out / f"{task}.jsonl").open("w") as f:
            for result in results:
                f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
