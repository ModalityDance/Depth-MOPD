<a name="readme-top"></a>

<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="assets/depth-mopd-banner-mobile.svg">
    <img src="assets/depth-mopd-banner.svg" width="100%" alt="Depth-MOPD — A Fusion of Minds">
  </picture>
</p>

<p align="center">
  <strong>Multi-Teacher On-Policy Distillation across Dynamic Depth</strong><br>
  Runyang You · Zhiyuan Liu · Tiezheng Yu · Yongqi Li · Wenjie Li
</p>

<p align="center">
  <a href="#quick-start"><img src="assets/nav-start.svg" alt="Quick start"></a>
  <a href="docs/reproduction.md"><img src="assets/nav-guide.svg" alt="Reproduction guide"></a>
  <a href="#data"><img src="assets/nav-data.svg" alt="Training data"></a>
  <a href="#main-results"><img src="assets/nav-results.svg" alt="Benchmark results"></a>
  <a href="#citation"><img src="assets/nav-cite.svg" alt="Citation"></a>
</p>

Multi-teacher on-policy distillation (MOPD) consolidates reinforcement learning (RL) specialists into a single student by matching final output distributions, yet RL specialists often diverge most from their shared base model at intermediate layers where substantial teacher–student discrepancies persist. **Depth-MOPD** bridges these intermediate gaps by fusing specialists' internal next-token predictions at dynamically selected depths along the student's own trajectories, without extra projection heads or diagnostic passes. Across two model families and three scales (1.5B, 3B, and 7B), it closes approximately **90%** of the overall base-to-specialist capability gap across mathematics, coding, and instruction following. This repository provides the complete training recipes, bundled `verl` runtime, inference script, and eight-benchmark evaluation pipeline.

### 🪐 Key Features

- **Native-Head Intermediate Distillation.** Aligns intermediate next-token predictions directly through each model's native normalization and vocabulary head, requiring no trainable projection heads and leaving a single standard student at inference time.
- **Expertise-Guided Multi-Teacher Fusion.** Weights each specialist at every selected layer and token using student-probability-weighted centered cosine alignment between its base-relative RL shift and its proposed update to the student.
- **Online Dynamic Depth Selection.** Selects three intermediate blocks per update—one least-visited exploration slot and two highest EMA-loss exploitation slots—using online training losses alone, improving 1.5B overall recovery by **+4.60 pp** over full-depth supervision with **39.7%** fewer GPU-hours.
- **Consistent Recovery Across Families & Scales.** Outperforms output-only MOPD and domain-routed baselines across DeepSeek-R1-Distill-Qwen (1.5B, 7B) and SmolLM3 (3B), surpassing the coding specialist in average coding performance at every scale.

<div align="center">
  <img src="assets/fig1_overview.png" width="100%" alt="Depthwise RL specialist divergence, dynamic-depth prediction fusion in Depth-MOPD, and capability recovery gains.">
  <p><em>Depthwise specialist divergence, dynamic-depth prediction fusion in Depth-MOPD, and capability recovery gains.</em></p>
</div>

## 🔥 News <span id="news"></span>

- **[2026.12]** Released the Depth-MOPD training recipes ([1.5B](configs/1.5b.json), [3B](configs/3b.json), [7B](configs/7b.json)), inference script ([inference.py](inference.py)), and eight-benchmark [evaluation suite](configs/evaluation.json).
- **[2026.12]** Uploaded final student checkpoints for 1.5B, 3B, and 7B to Hugging Face (currently private under [ModalityDance](https://huggingface.co/ModalityDance)).

## 📑 Table of Contents <span id="table-of-contents"></span>

- [🔥 News](#news)
- [📑 Table of Contents](#table-of-contents)
- [📊 Main Results](#main-results)
- [✨ How It Works](#how-it-works)
- [🚀 Quick Start](#quick-start)
  - [1. Installation](#installation)
  - [2. Data & Model Preparation](#data)
  - [3. Training & Baselines](#running)
  - [4. Evaluation](#evaluation)
- [🧪 Usage Example](#usage-example)
- [📁 Project Structure](#project-structure)
- [🤝 Community](#community)
- [🌱 Acknowledgements](#acknowledgements)
  - [🔗 Related Projects](#related-projects)
- [📚 Citation](#citation)

## 📊 Main Results <span id="main-results"></span>

<p align="center">
  <a href="https://huggingface.co/ModalityDance/Depth-MOPD-R1-Distill-Qwen-1.5B"><img src="assets/result-15b.svg" width="248" alt="R1-Distill-Qwen 1.5B · 91.79% overall recovery · +14.50 pp vs. MOPD"></a>
  <a href="https://huggingface.co/ModalityDance/Depth-MOPD-SmolLM3-3B"><img src="assets/result-3b.svg" width="248" alt="SmolLM3 3B · 88.94% overall recovery · +8.17 pp vs. MOPD"></a>
  <a href="https://huggingface.co/ModalityDance/Depth-MOPD-R1-Distill-Qwen-7B"><img src="assets/result-7b.svg" width="248" alt="R1-Distill-Qwen 7B · 89.86% overall recovery · +11.75 pp vs. MOPD"></a>
  <br>
  <sub><a href="docs/reproduction.md#metrics">Overall recovery</a> · Gains in percentage points · Private checkpoints on Hugging Face</sub>
</p>

Summary across eight benchmarks spanning mathematics (AIME 2024, AIME 2025, AIMO), coding (LiveCodeBench v5, CodeContests, CodeElo), and instruction following (IFEval, IFBench):

| Backbone | Method | Math | Code | IF | Overall | Mean Rec. | Overall Rec. |
|---|---|---:|---:|---:|---:|---:|---:|
| **R1-Distill-Qwen-1.5B** | Base | 38.33 | 7.83 | 29.71 | 25.29 | — | — |
| | Teachers | 54.60 | 13.61 | 48.85 | 39.02 | — | — |
| | MOPD | 49.75 | 14.17 | 43.79 | 35.90 | 84.49% | 77.29% |
| | MOPD-Router | 49.35 | 16.89 | 41.43 | 35.89 | 95.28% | 77.20% |
| | **Depth-MOPD** | **52.19** | **17.70** | **43.79** | **37.89** | **109.89%** | **91.79%** |
| **SmolLM3-3B** | Base | 28.99 | 7.07 | 46.51 | 27.52 | — | — |
| | Teachers | 36.66 | 14.98 | 53.95 | 35.20 | — | — |
| | MOPD | **36.51** | 12.85 | 51.81 | 33.72 | 80.75% | 80.77% |
| | MOPD-Router | 36.32 | 14.50 | 50.81 | 33.87 | 82.42% | 82.78% |
| | **Depth-MOPD** | 35.18 | **15.97** | **51.89** | **34.35** | **88.54%** | **88.94%** |
| **R1-Distill-Qwen-7B** | Base | 59.03 | 24.28 | 39.83 | 41.05 | — | — |
| | Teachers | 70.96 | 32.77 | 45.23 | 49.65 | — | — |
| | MOPD | **68.05** | 31.92 | 43.34 | 47.77 | 76.85% | 78.11% |
| | MOPD-Router | 67.47 | 32.44 | 43.55 | 47.82 | 78.60% | 78.72% |
| | **Depth-MOPD** | 67.77 | **33.07** | **45.50** | **48.78** | **93.94%** | **89.86%** |

See [results/main.csv](results/main.csv) for all eight per-benchmark scores, and run `python -m evaluation.summarize` to recompute every aggregate metric from [results/depth.json](results/depth.json).

## ✨ How It Works <span id="how-it-works"></span>

1. **On-policy intermediate readouts.** During rollout, the [trainer](verl/trainer/ppo/ray_trainer.py) collects student-generated responses and freezes the student's top-16 candidate token IDs at the output and at each selected intermediate block, using native language-modeling heads without projection layers.
2. **Expertise-guided target fusion.** At each supervised depth and token, the [router](verl/utils/expertalign_router.py) compares each specialist's RL shift from the shared base (`z_T - z_B`) against its proposed update to the student (`z_T - z_S`) via a student-probability-weighted centered cosine, fusing specialists into a single intermediate target optimized by the [actor](verl/workers/actor/dp_actor.py) through the [intermediate distillation objective](verl/utils/layerwise_opd.py).
3. **Dynamic depth selection.** After each update, the [selector](verl/utils/layer_selector.py) updates each active block's exponential moving average (EMA) loss and visit count online with zero extra diagnostic passes, choosing one least-visited block and two highest-loss blocks for the next step.

<div align="center">
  <img src="assets/overview.png" width="100%" alt="Expertise-guided teacher fusion and dynamic depth selection in Depth-MOPD.">
  <p><em>Expertise-guided teacher fusion and dynamic depth selection in Depth-MOPD.</em></p>
</div>

## 🚀 Quick Start <span id="quick-start"></span>

### 1. Installation <span id="installation"></span>

All recipes target **Linux**, **Python 3.12**, **CUDA 12.8**, **PyTorch 2.8.0**, and **Transformers 4.57.6**, using single-node BF16 training on **4 × 96 GB GPUs** (1.5B) or **8 × 96 GB GPUs** (3B and 7B). Use the same virtual environment for the driver and Ray workers.

**Inference only**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 transformers==4.57.6 accelerate
```

**Full training and evaluation**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install flash-attn==2.8.3 --no-build-isolation
python -m pytest -q
python train.py 1.5b --dry-run
```

### 2. Data & Model Preparation <span id="data"></span>

#### Step 1. Build training prompt pools

Both Qwen scales share a 2,400-prompt pool (`qwen`), and SmolLM3 uses a 49,869-prompt pool (`smollm3`) with domain system messages:

```bash
# 2,400 prompts for 1.5B and 7B
python -m scripts.fetch_data train qwen
bash scripts/build_data.sh qwen

# 49,869 prompts for 3B
python -m scripts.fetch_data train smollm3
bash scripts/build_data.sh smollm3
```

#### Step 2. Download students and specialists

Download the initial student and the three domain specialists into `models/<scale>/{student,math,code,if}`:

```bash
python -m scripts.prepare 1.5b --models
python -m scripts.prepare 3b --models
python -m scripts.prepare 7b --models
```

**Students, specialists, and prompt sources**

| Scale | Initial Student | Math Teacher | Code Teacher | IF Teacher |
|---|---|---|---|---|
| 1.5B | [DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) | [JustRL-DeepSeek-1.5B](https://huggingface.co/hbx/JustRL-DeepSeek-1.5B) | [DeepCoder-1.5B-Preview](https://huggingface.co/agentica-org/DeepCoder-1.5B-Preview) | [Nemotron-Research-Reasoning-Qwen-1.5B](https://huggingface.co/nvidia/Nemotron-Research-Reasoning-Qwen-1.5B/tree/c62ac5e70bd578a9235aa9d8e11fff2f1f63d4a0) |
| 3B | [Open-MOPD-SmolLM3-3B-MixSFT](https://huggingface.co/BytedTsinghua-SIA/Open-MOPD-SmolLM3-3B-MixSFT) | [Open-MOPD-SmolLM3-3B-RL-Math](https://huggingface.co/BytedTsinghua-SIA/Open-MOPD-SmolLM3-3B-RL-Math) | [Open-MOPD-SmolLM3-3B-RL-Code](https://huggingface.co/BytedTsinghua-SIA/Open-MOPD-SmolLM3-3B-RL-Code) | [Open-MOPD-SmolLM3-3B-RL-IF](https://huggingface.co/BytedTsinghua-SIA/Open-MOPD-SmolLM3-3B-RL-IF) |
| 7B | [DeepSeek-R1-Distill-Qwen-7B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B) | [Skywork-OR1-Math-7B](https://huggingface.co/Skywork/Skywork-OR1-Math-7B) | [AceReason-Nemotron-7B](https://huggingface.co/nvidia/AceReason-Nemotron-7B) | [RAIF-DeepSeek-Qwen-7B](https://huggingface.co/yolay/RAIF-DeepSeek-Qwen-7B) |

Prompt datasets: [DAPO-Math-17k](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k) · [DeepCoder-Preview-Dataset](https://huggingface.co/datasets/agentica-org/DeepCoder-Preview-Dataset/tree/177913a7bd43791646ef6a43645caa3c871ab3db) · [Rubrics-To-Tokens](https://huggingface.co/datasets/TURLEing/Rubrics-To-Tokens) · [Open-MOPD-Data](https://huggingface.co/datasets/BytedTsinghua-SIA/Open-MOPD-Data).

Expected workspace layout after preparation:

```plaintext
Depth-MOPD/
  ├── data/
  │   ├── qwen.parquet
  │   └── smollm3.parquet
  ├── models/
  │   ├── 1.5b/{student,math,code,if}/
  │   ├── 3b/{student,math,code,if}/
  │   └── 7b/{student,math,code,if}/
  └── outputs/
```

> [!NOTE]
> Check upstream dataset licenses and terms before downloading. See [docs/reproduction.md#training-data](docs/reproduction.md#training-data) for `--exact` parquet verification and local HIR source placement if Hub access is unavailable.

### 3. Training & Baselines <span id="running"></span>

| Scale | Config | Steps | GPUs | Rollout / Minibatch | Released Checkpoint |
|---|---|---:|---:|---:|---|
| 1.5B | [configs/1.5b.json](configs/1.5b.json) | 150 | 4 | 16 / 8 | [Depth-MOPD-R1-Distill-Qwen-1.5B](https://huggingface.co/ModalityDance/Depth-MOPD-R1-Distill-Qwen-1.5B) |
| 3B | [configs/3b.json](configs/3b.json) | 150 | 8 | 128 / 64 | [Depth-MOPD-SmolLM3-3B](https://huggingface.co/ModalityDance/Depth-MOPD-SmolLM3-3B) |
| 7B | [configs/7b.json](configs/7b.json) | 100 | 8 | 128 / 64 | [Depth-MOPD-R1-Distill-Qwen-7B](https://huggingface.co/ModalityDance/Depth-MOPD-R1-Distill-Qwen-7B) |

Launch **Depth-MOPD** (default) or the two output-only baselines (`--method mopd` for domain-routed MOPD, `--method router` for MOPD-Router):

```bash
# Train Depth-MOPD at 1.5B, 3B, or 7B
python train.py 1.5b
python train.py 3b
python train.py 7b

# Optional output-only baselines (supported at every scale)
python train.py 7b --method mopd
python train.py 7b --method router
```

Training logs to the console and SwanLab; set `export SWANLAB_MODE=local` for offline tracking or run `swanlab login` beforehand. See [docs/reproduction.md#training](docs/reproduction.md#training) for custom paths (`--data`, `--models`, `--output`).

### 4. Evaluation <span id="evaluation"></span>

Recompute all aggregate metrics from the [saved percentages](results/depth.json) with Python alone:

```bash
python -m evaluation.summarize
```

To run fresh eight-benchmark generation and sandboxed grading across AIME 2024, AIME 2025, AIMO, LiveCodeBench v5, CodeContests, CodeElo, IFEval, and IFBench:

```bash
bash scripts/checkers.sh
python -m scripts.fetch_data eval qwen
python -m scripts.fetch_data eval smollm3

# Generate responses (example at 1.5B; also supports 3b and 7b)
python -m evaluation.generate 1.5b --out outputs/eval-1.5b \
  --model outputs/1.5b-depth/global_step_150/actor/huggingface

# Grade against an isolated SandboxFusion instance and summarize
export SANDBOX_URL=http://127.0.0.1:8080/run_code
python -m evaluation.grade outputs/eval-1.5b
python -m evaluation.summarize outputs/eval-1.5b/scores.json
```

See [docs/reproduction.md#evaluation](docs/reproduction.md#evaluation) for full 3B/7B evaluation commands, SandboxFusion isolation guidance, and metric definitions.

## 🧪 Usage Example <span id="usage-example"></span>

Run a quick prompt with [inference.py](inference.py) against a local Hugging Face directory (omit `--model` if you have Hub access):

```bash
python inference.py 1.5b "How many trailing zeros does 100! have?" --model /path/to/checkpoint
```

Or load the distilled student directly with `transformers` (only the student weights are needed at inference time):

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "ModalityDance/Depth-MOPD-R1-Distill-Qwen-1.5B"  # or local checkpoint path
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id, dtype="auto", device_map="auto"
).eval()

messages = [
    {"role": "user", "content": "How many trailing zeros does 100! have? Explain briefly."}
]
inputs = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    enable_thinking=True,
    return_tensors="pt",
    return_dict=True,
).to(model.device)

with torch.inference_mode():
    ids = model.generate(
        **inputs,
        max_new_tokens=2048,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )

print(tokenizer.decode(ids[0, inputs.input_ids.shape[-1]:], skip_special_tokens=True))
```

## 📁 Project Structure <span id="project-structure"></span>

```plaintext
Depth-MOPD/
├── assets/                       # Editorial banners, SVG cards, and method figures
├── configs/                      # Common, scale-specific (1.5b/3b/7b), anchor, and eval configs
├── docs/
│   └── reproduction.md           # Full reproduction guide, protocol notes, and grading details
├── evaluation/                   # Generation, grading, code execution, and metric summary
├── results/                      # Saved per-benchmark percentages (depth.json) and main.csv
├── scripts/                      # Data fetching, prompt pool builders, and model preparation
├── tests/                        # Unit tests for routing, dynamic layer selector, recipes, and grading
├── verl/                         # Bundled verl runtime with Depth-MOPD extensions:
│   ├── trainer/ppo/ray_trainer.py
│   ├── workers/actor/dp_actor.py
│   └── utils/
│       ├── expertalign_router.py # Probability-weighted centered cosine fusion
│       ├── layer_selector.py     # Online explore/exploit dynamic depth selector
│       └── layerwise_opd.py      # Intermediate prediction distillation loss
├── inference.py                  # Minimal CLI inference script
├── train.py                      # Single-node Depth-MOPD and baseline launcher
└── requirements.txt              # Python dependencies
```

## 🤝 Community <span id="community"></span>

We welcome bug reports, reproduction questions, and discussions around multi-teacher distillation. Please [open an issue](https://github.com/ModalityDance/Depth-MOPD/issues) with the model scale, environment details, and a minimal example.

> [!TIP]
> Looking for exact hyperparameters, dataset SHA-256 verification, or SandboxFusion grading details? Check the complete [Reproduction Guide](docs/reproduction.md).

## 🌱 Acknowledgements <span id="acknowledgements"></span>

Depth-MOPD builds upon open-source frameworks, datasets, and models from the LLM post-training community.

[![verl](https://img.shields.io/badge/GitHub-verl-black?logo=github)](https://github.com/verl-project/verl) [![OPD](https://img.shields.io/badge/GitHub-OPD-black?logo=github)](https://github.com/thunlp/OPD) [![OPRD](https://img.shields.io/badge/GitHub-OPRD-black?logo=github)](https://github.com/ShenzhiYang2000/OPRD) [![rLLM](https://img.shields.io/badge/GitHub-rLLM-black?logo=github)](https://github.com/agentica-project/rllm) [![PyTorch](https://img.shields.io/badge/PyTorch-2.8.0-red?logo=pytorch)](https://pytorch.org/) [![Transformers](https://img.shields.io/badge/Transformers-4.57.6-yellow?logo=huggingface)](https://github.com/huggingface/transformers)

This project is licensed under the [MIT License](LICENSE). Upstream `verl` notices and license terms are preserved in [third_party/verl/README.md](third_party/verl/README.md).

### 🔗 Related Projects <span id="related-projects"></span>

<div align="center">

<table>
<tr>
<td align="center">
  <b>🌟 LatentTTS</b><br/>
  <a href="https://github.com/ModalityDance/LatentTTS">GitHub Repo</a>
</td>
<td align="center">
  <b>🚀 EngramEdit</b><br/>
  <a href="https://github.com/ModalityDance/EngramEdit">GitHub Repo</a>
</td>
</tr>
</table>

</div>

## 📚 Citation <span id="citation"></span>

If you find Depth-MOPD useful in your research, please consider citing:

```bibtex
@unpublished{you2026depthmopd,
  title  = {A Fusion of Minds: Multi-Teacher On-Policy Distillation across Dynamic Depth},
  author = {You, Runyang and Liu, Zhiyuan and Yu, Tiezheng and Li, Yongqi and Li, Wenjie},
  year   = {2026},
  note   = {Manuscript}
}
```

<div align="center">
  <a href="https://github.com/ModalityDance/Depth-MOPD">
    <img src="https://img.shields.io/badge/Star%20us%20on%20GitHub-181717?style=for-the-badge&logo=github&logoColor=white" alt="Star Depth-MOPD on GitHub">
  </a>
  <a href="https://github.com/ModalityDance/Depth-MOPD/issues">
    <img src="https://img.shields.io/badge/Report%20Issues-e74c3c?style=for-the-badge&logo=github" alt="Report issues">
  </a>
</div>
