"""Launch a single-node Depth-MOPD recipe with the bundled verl runtime."""
import argparse
import json
import os
from pathlib import Path
import shlex
import sys

from scripts.config import ROOT, SCALES, config, training
from scripts.prepare import check


def overrides(scale, method, data, models, output, sandbox):
    values = training(scale, method)
    student = str(models / "student")
    base = student if values["reward_model.expertalign_enabled"] else None
    values.update({
        "data.train_files": str(data),
        "actor_rollout_ref.model.path": student,
        "actor_rollout_ref.actor.expertalign_base_model": base,
        "reward_model.teacher_base_model_path": base,
        "reward_model.cross_tokenizer_student_model_path": student,
        "reward_model.model.path": str(models / "math"),
        "reward_model.secondary_model_path": str(models / "code"),
        "reward_model.tertiary_model_path": str(models / "if"),
        "reward_model.sandbox_fusion.url": sandbox,
        "trainer.experiment_name": f"{scale}-{method}",
        "trainer.default_local_dir": str(output),
        "trainer.output_log_path": str(output / "train.log"),
        "trainer.validation_data_dir": str(output / "validation"),
    })
    return [f"++{k}={json.dumps(v, separators=(',', ':'))}" for k, v in values.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scale", choices=SCALES)
    parser.add_argument("--method", default="depth")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sandbox", default=os.getenv("SANDBOX_URL", "http://127.0.0.1:8080/run_code"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    spec = config(args.scale)
    pool = spec["pool"]
    data = (args.data or ROOT / "data" / f"{pool}.parquet").resolve()
    models = (args.models or ROOT / "models" / args.scale).resolve()
    out = (args.output or ROOT / "outputs" / f"{args.scale}-{args.method}").resolve()
    command = [sys.executable, "-m", "verl.trainer.main_ppo",
               *overrides(args.scale, args.method, data, models, out, args.sandbox)]
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return
    check(data, pool)
    for role in spec["models"]:
        if not (models / role / "config.json").is_file():
            parser.error(f"Missing {models / role}. Run python -m scripts.prepare {args.scale} --models")
    out.mkdir(parents=True, exist_ok=False)
    os.chdir(ROOT)
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), os.getenv("PYTHONPATH")]))
    os.environ.setdefault("TORCH_NCCL_BLOCKING_WAIT", "1")
    if args.scale == "3b":
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.execv(command[0], command)


if __name__ == "__main__":
    main()
