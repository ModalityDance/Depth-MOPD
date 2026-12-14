"""Compute main-table scores and recovery from percentages before rounding."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from evaluation.protocol import DOMAINS, TASKS
from scripts.config import ROOT, config


def summarize(scale, scores):
    if set(scores) != set(TASKS) or not all(
        type(s) in (int, float) and math.isfinite(s) and 0 <= s <= 100 for s in scores.values()
    ):
        raise ValueError("Expected all eight benchmark percentages in [0,100]")
    refs = config("anchors")[scale]
    base, teacher = refs["base"], refs["teacher"]
    avg = {d: mean(scores[k] for k in tasks) for d, tasks in DOMAINS.items()}
    gain = {d: avg[d] - base[d] for d in avg}
    gap = {d: teacher[d] - base[d] for d in avg}
    rec = {d: 100 * gain[d] / gap[d] for d in avg}
    return dict(benchmarks=scores, averages=avg, overall=mean(avg.values()), recovery=rec,
                mean_recovery=mean(rec.values()), overall_recovery=100 * sum(gain.values()) / sum(gap.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path, nargs="?", default=ROOT / "results/depth.json")
    args = parser.parse_args()
    for scale, scores in json.loads(args.scores.read_text()).items():
        print(scale, json.dumps(summarize(scale, scores), indent=2))


if __name__ == "__main__":
    main()
