<div align="center">
  <img src="assets/LOGO.png" alt="ModalityDance" width="86">
  <h1>Mind-MOPD</h1>
  <strong>A Fusion of Minds: Multi-Teacher On-Policy Distillation across Dynamic Depth</strong>
  <p>Runyang You · Zhiyuan Liu · Tiezheng Yu · Yongqi Li · Wenjie Li</p>
</div>

Mind-MOPD trains one language model from math, coding and instruction-following specialists.
The student generates its own responses. At each update, it learns from the teachers' final predictions
and from three intermediate blocks chosen using the history of layer losses.

<img src="assets/overview.png" alt="Mind-MOPD teacher fusion and dynamic depth selection" width="100%">

## News

**December 2026** · The code includes training recipes for three sizes and the eight-benchmark evaluation suite.
The model links below are planned release locations. Until the repositories are accessible, use a local Hugging Face checkpoint.

**Contents** · [Quick start](#quick-start) · [Usage example](#usage-example) · [How it works](#how-it-works) · [Community](#community) · [Acknowledgements](#acknowledgements) · [Citation](#citation)

## Quick start

### Inference

Use Python 3.12. The short example needs PyTorch, Transformers and Accelerate.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 transformers==4.57.6 accelerate
python inference.py 1.5b "How many trailing zeros does 100! have?" --model /path/to/checkpoint
```

[The example](inference.py) loads the tokenizer and weights from the same location, applies the native
chat template, and decodes the generated tokens. Use `3b` or `7b` for the other sizes.
Omit `--model` to load from the Hub once available.

| Final model | Config | Steps | GPUs | Rollout / minibatch | Overall recovery |
|---|---|---:|---:|---:|---:|
| [R1-Distill-Qwen-1.5B](https://huggingface.co/ModalityDance/Mind-MOPD-R1-Distill-Qwen-1.5B) | [1.5b](configs/1.5b.json) | 150 | 4 | 16 / 8 | 91.79% |
| [SmolLM3-3B](https://huggingface.co/ModalityDance/Mind-MOPD-SmolLM3-3B) | [3b](configs/3b.json) | 150 | 8 | 128 / 64 | 88.94% |
| [R1-Distill-Qwen-7B](https://huggingface.co/ModalityDance/Mind-MOPD-R1-Distill-Qwen-7B) | [7b](configs/7b.json) | 100 | 8 | 128 / 64 | 89.86% |

### Training environment

Run from the repository root on Linux. The recipes target single-node BF16 training on 96 GB GPUs with CUDA 12.8.
The modified [verl runtime](verl) is included. Use the same virtual environment for the driver and Ray workers.

```bash
python -m pip install -r requirements.txt
python -m pip install flash-attn==2.8.3 --no-build-isolation
python -m pytest -q
python train.py 1.5b --dry-run
```

The dry run prints the resolved Hydra command without downloading models or starting Ray.
Training logs to the console and [SwanLab](https://docs.swanlab.cn/en/). Run `swanlab login` before training,
or set `SWANLAB_MODE=local` for local tracking.

### Data and models

[Data preparation](scripts/fetch_data.py) uses [DAPO-Math-17k](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k)
in the [OPD format](https://github.com/thunlp/OPD/tree/87d4f704aa8e895f133118eef720606d388d52cc/datasets),
[DeepCoder](https://huggingface.co/datasets/agentica-org/DeepCoder-Preview-Dataset/tree/177913a7bd43791646ef6a43645caa3c871ab3db)
and [Rubrics-To-Tokens](https://huggingface.co/datasets/TURLEing/Rubrics-To-Tokens).
SmolLM3 uses the domain system messages from [Open-MOPD-Data](https://huggingface.co/datasets/BytedTsinghua-SIA/Open-MOPD-Data).
The prepared pools are distributed separately. Obtain access to the upstream sources under their respective terms.
If the HIR source is unavailable through the Hub, place the original 16,968-row
`HIR_trainv1_rubrics_processed.jsonl` in `datasets/` before running the fetcher.

```bash
# Both Qwen backbones use the same 2,400 prompts.
python -m scripts.fetch_data train qwen
bash scripts/build_data.sh qwen

# The 49,869-prompt pool also uses the Qwen 7B tokenizer for length filtering.
python -m scripts.fetch_data train smollm3
bash scripts/build_data.sh smollm3
```

If you already have the training files, place them in `data/qwen.parquet` and `data/smollm3.parquet`.
The loader verifies the domain, message roles, text and order. Use `--exact` with
`python -m scripts.prepare 3b --data data/smollm3.parquet` to also verify original parquet bytes.
Intermediate data may include reference answers and test cases. Keep these files local.
The 3B code candidate pool includes 17,320 rows before the upstream development holdout of 64 unidentified rows.

| Size | Initial student | Math | Code | Instruction following |
|---|---|---|---|---|
| 1.5B | [Distill-Qwen](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) | [JustRL](https://huggingface.co/hbx/JustRL-DeepSeek-1.5B) | [DeepCoder](https://huggingface.co/agentica-org/DeepCoder-1.5B-Preview) | [Nemotron ProRL v2](https://huggingface.co/nvidia/Nemotron-Research-Reasoning-Qwen-1.5B/tree/c62ac5e70bd578a9235aa9d8e11fff2f1f63d4a0) |
| 3B | [MixSFT](https://huggingface.co/BytedTsinghua-SIA/Open-MOPD-SmolLM3-3B-MixSFT) | [RL-Math](https://huggingface.co/BytedTsinghua-SIA/Open-MOPD-SmolLM3-3B-RL-Math) | [RL-Code](https://huggingface.co/BytedTsinghua-SIA/Open-MOPD-SmolLM3-3B-RL-Code) | [RL-IF](https://huggingface.co/BytedTsinghua-SIA/Open-MOPD-SmolLM3-3B-RL-IF) |
| 7B | [Distill-Qwen](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B) | [Skywork-OR1](https://huggingface.co/Skywork/Skywork-OR1-Math-7B) | [AceReason](https://huggingface.co/nvidia/AceReason-Nemotron-7B) | [RAIF](https://huggingface.co/yolay/RAIF-DeepSeek-Qwen-7B) |

## Usage example

### Train a student

Select one pair of commands. Each preparation command downloads the four models to
`models/<scale>/{student,math,code,if}`. If those directories already exist, run the training command directly.
Each training run needs a fresh output directory.

```bash
python -m scripts.prepare 1.5b --models
python train.py 1.5b

python -m scripts.prepare 3b --models
python train.py 3b

python -m scripts.prepare 7b --models
python train.py 7b
```

The default method is `mind`. For the two output-only baselines use `python train.py 7b --method mopd`
for source-domain routing or `python train.py 7b --method router` for token-level cosine routing.
The same flags work at each scale. Settings combine [shared parameters](configs/common.json)
with the selected scale and method. Each prompt generates two completions.
The 1.5B recipe preserves sequential order. The 3B and 7B recipes use a random sampler.

```bash
python inference.py 1.5b "Explain the Euclidean algorithm." \
  --model outputs/1.5b-mind/global_step_150/actor/huggingface
```

### Evaluate the main table

See [main-table results](results/main.csv) for the rounded scores of the included methods.
To recompute the paper's aggregate scores from the [saved benchmark percentages](results/mind.json),
run `python -m evaluation.summarize`. This requires only Python.

For a fresh evaluation, fetch the benchmark inputs and pinned checkers. The [protocol](configs/evaluation.json)
covers [AIME24 and AIME25](https://github.com/thunlp/OPD/tree/87d4f704aa8e895f133118eef720606d388d52cc/datasets/test_data),
[AIMO](https://huggingface.co/datasets/project-numina/aimo-validation-amc),
[LiveCodeBench v5](https://github.com/LiveCodeBench/LiveCodeBench),
[CodeContests](https://huggingface.co/datasets/deepmind/code_contests),
[CodeElo](https://huggingface.co/datasets/agentica-org/DeepCoder-Preview-Dataset/tree/main/codeforces),
[IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval)
and [IFBench](https://github.com/allenai/IFBench). LiveCodeBench uses 279 DeepCoder problems
for Qwen and 167 problems for SmolLM3. CodeElo reports the response solve rate over 408 problems,
eight samples each.

```bash
bash scripts/checkers.sh
python -m scripts.fetch_data eval qwen
python -m scripts.fetch_data eval smollm3

python -m evaluation.generate 1.5b --out outputs/eval-1.5b \
  --model outputs/1.5b-mind/global_step_150/actor/huggingface
python -m evaluation.generate 3b --out outputs/eval-3b \
  --model outputs/3b-mind/global_step_150/actor/huggingface
python -m evaluation.generate 7b --out outputs/eval-7b \
  --model outputs/7b-mind/global_step_100/actor/huggingface
```

Generation uses four GPUs by default and submits all eight benchmarks in one vLLM call.
Use a fresh `--out` per checkpoint. Start CPU grading as soon as a generation exits.
Deploy [SandboxFusion](https://github.com/bytedance/SandboxFusion) on an isolated machine
with Python and NumPy support. Keep the service private and stop it after the last grading job.
Generated programs are untrusted. The grader only sends them to the configured sandbox.

```bash
export SANDBOX_URL=http://127.0.0.1:8080/run_code
for scale in 1.5b 3b 7b; do
  python -m evaluation.grade "outputs/eval-$scale"
  python -m evaluation.summarize "outputs/eval-$scale/scores.json"
done
```

The grader checks the input order and number of responses and caches completed tasks.
Each instruction benchmark averages strict and loose accuracy at both prompt and instruction level.
Domain scores average their benchmarks equally. Overall recovery divides the sum of gains over
the base student by the sum of specialist gains, using [fixed references](configs/anchors.json).
The 1.5B CodeContests and CodeElo references use published two-decimal percentages.
The historical 1.5B coding specialist used a 65,536-token LiveCodeBench cap.
The 7B base used a 15,000-token cap on LiveCodeBench and IFEval.

## How it works

1. The [trainer](verl/trainer/ppo/ray_trainer.py) collects on-policy responses and freezes the student's top-16 candidate IDs at each supervised depth.
2. The [router](verl/utils/expertalign_router.py) compares each specialist's change from the base model with the correction it offers the student. It uses cosine at the output and a student-probability-weighted, centered cosine at intermediate blocks. Where no teacher qualifies, the student supplies a detached target.
3. The [actor](verl/workers/actor/dp_actor.py) adds the average [intermediate loss](verl/utils/layerwise_opd.py) over the last 2,000 response positions to the final-policy objective.
4. The [selector](verl/utils/layer_selector.py) explores one least-visited block and selects two more by moving-average loss. The first update uses zero-based indices 1/2/3 at 1.5B and 3B, and 24/25/26 at 7B.

## Community

Use GitHub Issues for questions and reproducibility reports. Include the model size, software versions,
and a minimal command. Remove access tokens and private data from logs.

## Acknowledgements

We thank the authors of [verl](https://github.com/verl-project/verl), [OPD](https://github.com/thunlp/OPD),
[OPRD](https://github.com/ShenzhiYang2000/OPRD), [rLLM](https://github.com/agentica-project/rllm)
and the model, dataset and benchmark maintainers. See [upstream notices](third_party/verl/README.md)
and the [project license](LICENSE). Models and datasets remain subject to their own terms.

## Citation

```bibtex
@unpublished{you2026mindmopd,
  title = {A Fusion of Minds: Multi-Teacher On-Policy Distillation across Dynamic Depth},
  author = {You, Runyang and Liu, Zhiyuan and Yu, Tiezheng and Li, Yongqi and Li, Wenjie},
  year = {2026},
  note = {Manuscript}
}
```
