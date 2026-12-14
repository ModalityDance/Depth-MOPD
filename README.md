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
  <a href="docs/reproduction.md#training-data"><img src="assets/nav-data.svg" alt="Training data"></a>
  <a href="results/main.csv"><img src="assets/nav-results.svg" alt="Benchmark results"></a>
  <a href="#citation"><img src="assets/nav-cite.svg" alt="Citation"></a>
</p>

<p align="center">
  <strong>Depth-MOPD</strong> trains one student with math, coding and instruction-following specialists.<br>
  Across eight benchmarks, it closes <strong>about 90%</strong> of the gap between the base model and the specialists.
</p>

<p align="center">
  <a href="https://huggingface.co/ModalityDance/Depth-MOPD-R1-Distill-Qwen-1.5B"><img src="assets/result-15b.svg" width="248" alt="R1-Distill-Qwen 1.5B · 91.79% overall recovery · +14.50 pp vs. MOPD"></a>
  <a href="https://huggingface.co/ModalityDance/Depth-MOPD-SmolLM3-3B"><img src="assets/result-3b.svg" width="248" alt="SmolLM3 3B · 88.94% overall recovery · +8.17 pp vs. MOPD"></a>
  <a href="https://huggingface.co/ModalityDance/Depth-MOPD-R1-Distill-Qwen-7B"><img src="assets/result-7b.svg" width="248" alt="R1-Distill-Qwen 7B · 89.86% overall recovery · +11.75 pp vs. MOPD"></a>
  <br>
  <sub><a href="docs/reproduction.md#metrics">Overall recovery</a> · Gains in percentage points · Private checkpoints on Hugging Face</sub>
</p>

## How it works

The student generates its own responses. For each token, Depth-MOPD fuses the teachers’ predictions at the output and **three intermediate layers**. Each update selects one rarely visited layer and two with high recent losses.

<img src="assets/overview.png" alt="Teacher weights reflect how well each specialist’s expertise aligns with the correction the student needs. Recent losses and visit counts determine the next three layers." width="100%">

<p align="center">
  <a href="verl/utils/expertalign_router.py">Teacher fusion</a> ·
  <a href="verl/utils/layer_selector.py">Layer selection</a> ·
  <a href="verl/utils/layerwise_opd.py">Distillation loss</a>
</p>

## News

**2026.12** · Training recipes for [1.5B](configs/1.5b.json), [3B](configs/3b.json) and [7B](configs/7b.json) are available with the [evaluation suite](configs/evaluation.json).

## Quick start

Run [inference](inference.py) with a local checkpoint. Omit `--model` if you have Hub access.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 transformers==4.57.6 accelerate
python inference.py 1.5b "How many trailing zeros does 100! have?" --model /path/to/checkpoint
```

## Usage examples

<details>
<summary><strong>Train the 1.5B student</strong> · 4 × 96 GB GPUs</summary>

Follow the [environment setup](docs/reproduction.md#training-environment) and check [data access](docs/reproduction.md#training-data) first.

```bash
python -m scripts.fetch_data train qwen
bash scripts/build_data.sh qwen
python -m scripts.prepare 1.5b --models
python train.py 1.5b
```

[Students and teachers](docs/reproduction.md#students-and-teachers) · [All training recipes](docs/reproduction.md#training)

</details>

<details>
<summary><strong>Reproduce the main results</strong> · 8 benchmarks</summary>

Recompute all three models’ aggregate scores from the [saved percentages](results/depth.json) with Python alone.

```bash
python -m evaluation.summarize
```

For fresh predictions, follow the [benchmark setup and grading guide](docs/reproduction.md#evaluation).

</details>

<details>
<summary><strong>Model and data sources</strong> · Hugging Face</summary>

| Size | Initial student | Math | Code | Instruction following |
|---|---|---|---|---|
| 1.5B | [Distill-Qwen](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) | [JustRL](https://huggingface.co/hbx/JustRL-DeepSeek-1.5B) | [DeepCoder](https://huggingface.co/agentica-org/DeepCoder-1.5B-Preview) | [Nemotron ProRL v2](https://huggingface.co/nvidia/Nemotron-Research-Reasoning-Qwen-1.5B/tree/c62ac5e70bd578a9235aa9d8e11fff2f1f63d4a0) |
| 3B | [MixSFT](https://huggingface.co/BytedTsinghua-SIA/Open-MOPD-SmolLM3-3B-MixSFT) | [RL-Math](https://huggingface.co/BytedTsinghua-SIA/Open-MOPD-SmolLM3-3B-RL-Math) | [RL-Code](https://huggingface.co/BytedTsinghua-SIA/Open-MOPD-SmolLM3-3B-RL-Code) | [RL-IF](https://huggingface.co/BytedTsinghua-SIA/Open-MOPD-SmolLM3-3B-RL-IF) |
| 7B | [Distill-Qwen](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B) | [Skywork-OR1](https://huggingface.co/Skywork/Skywork-OR1-Math-7B) | [AceReason](https://huggingface.co/nvidia/AceReason-Nemotron-7B) | [RAIF](https://huggingface.co/yolay/RAIF-DeepSeek-Qwen-7B) |

[DAPO-Math-17k](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k) · [DeepCoder](https://huggingface.co/datasets/agentica-org/DeepCoder-Preview-Dataset/tree/177913a7bd43791646ef6a43645caa3c871ab3db) · [Rubrics-To-Tokens](https://huggingface.co/datasets/TURLEing/Rubrics-To-Tokens) · [SmolLM3 system prompts](https://huggingface.co/datasets/BytedTsinghua-SIA/Open-MOPD-Data)

</details>

## Community

[Open an issue](https://github.com/ModalityDance/Depth-MOPD/issues) with the model size, environment and a minimal example.

## Acknowledgements

Thanks to [verl](https://github.com/verl-project/verl), [OPD](https://github.com/thunlp/OPD), [OPRD](https://github.com/ShenzhiYang2000/OPRD), [rLLM](https://github.com/agentica-project/rllm) and the model and dataset authors.
[MIT license](LICENSE) · [Upstream notices](third_party/verl/README.md)

## Citation

<details>
<summary><strong>BibTeX</strong> · A Fusion of Minds</summary>

```bibtex
@unpublished{you2026depthmopd,
  title = {A Fusion of Minds: Multi-Teacher On-Policy Distillation across Dynamic Depth},
  author = {You, Runyang and Liu, Zhiyuan and Yu, Tiezheng and Li, Yongqi and Li, Wenjie},
  year = {2026},
  note = {Manuscript}
}
```

</details>
