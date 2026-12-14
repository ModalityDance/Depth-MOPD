#!/usr/bin/env bash
# Run from the repository root after fetching the source datasets.
set -euo pipefail
pool=${1:?Choose qwen or smollm3}
case "$pool" in
  qwen|smollm3) ;;
  *) echo 'Choose qwen or smollm3' >&2; exit 2 ;;
esac
hir=datasets/HIR_trainv1_rubrics_processed.jsonl
mkdir -p data
if [[ ! -f data/qwen.parquet ]]; then
  python scripts/build_multiteacher_math_code_data.py
  python scripts/build_three_teacher_hir_data.py --math-code datasets/math_code.parquet \
    --hir "$hir" --output data/qwen.parquet --manifest data/qwen.manifest.json
fi
python -m scripts.prepare 1.5b --data data/qwen.parquet
if [[ "$pool" == smollm3 ]]; then
  if [[ ! -f datasets/balanced.parquet ]]; then
    if [[ ! -f datasets/multiteacher_math_dapo_code_teacher_prepared.parquet ]]; then
      python scripts/build_code_teacher_prepared.py
      python scripts/build_math_code_prepared_full.py
    fi
    python scripts/build_balanced_three_teacher_pool.py --baseline data/qwen.parquet \
      --math-code-pool datasets/multiteacher_math_dapo_code_teacher_prepared.parquet \
      --hir "$hir" --tokenizer models/7b/student --ifeval-prompts datasets/ifeval.jsonl \
      --math-eval-dir datasets --lcb-glob 'datasets/DeepCoder-Preview-Dataset/lcbv5/test-*.parquet' \
      --output datasets/balanced.parquet
  fi
  if [[ ! -f data/smollm3.parquet ]]; then
    python -m scripts.prepare_smollm3_training_set
  fi
  python -m scripts.prepare 3b --data data/smollm3.parquet
fi
