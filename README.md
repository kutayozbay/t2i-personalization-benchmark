# DreamBooth-Ext

**Benchmarking Personalization Methods for Text-to-Image Generation: Dataset, Metrics, and a Comprehensive Evaluation Framework**

Kutay Özbay¹˒² · Yalın Baştanlar¹
¹ Izmir Institute of Technology · ² HubX
**ECCV 2026 · ILR+G Workshop**

[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-green.svg)](LICENSE-DATA)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)

---

Parameter-efficient fine-tuning is the default way to personalize billion-parameter diffusion models, but evaluation has not caught up. Existing metrics check how well a model reproduces a subject, follows the prompt, and looks good. They overlook what adaptation does to *everything else the model knew*, and none of them combine into a single ranking.

This repository contains the evaluation framework from the paper — the dataset, the metrics, and the scoring code.

| | |
|---|---|
| 📦 **DreamBooth-Ext** | 40 subjects: 30 from DreamBooth plus **10 we photographed ourselves** and release freely |
| 🎯 **Concept Fidelity Score** | Does personalization stay confined to its target, or damage concepts it never learned? |
| 📊 **APEX** | Thirteen metrics, six families, one reproducible ranking |

---

## Quickstart

```bash
git clone https://github.com/kutayozbay/t2i-personalization-benchmark
cd t2i-personalization-benchmark

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# Assemble all 40 subjects (fetches the 30 DreamBooth ones)
bash data/get_dreambooth.sh
```

Score a single method against the paper without generating anything:

```python
from benchmark.apex import compute_apex

scores = compute_apex({
    "dinov2": 0.741, "clip_i": 0.863,             # fidelity
    "clip_t": 0.312, "vqa": 0.913,                # prompt adherence
    "pickscore": 0.209, "imagereward": 0.184, "hpsv3": 6.260,
    "styleloss": 1.195, "lpips": 0.602,           # Style Loss scaled by 1e4
    "vendi": 1.344, "cmmd": 0.099,                # diversity
    "cfs_ext": 0.288, "cfs_vqa": 0.387,           # stability
})
print(scores["apex"])    # 0.486  — LoRA on SDXL, paper Tab. 8
```

Because APEX normalises with **fixed** reference ranges rather than min-maxing over whatever methods happen to be in your comparison, that number is directly comparable with every published value. You never have to recompute anyone else's scores.

---

## 1. DreamBooth-Ext

The DreamBooth dataset gives 30 subjects with 4–6 images each. For our setting it lacks standardized evaluation prompts and enough category diversity for the cross-subject probing CFS needs.

| Category | Subjects | Images each |
|---|:--:|:--:|
| DreamBooth subjects | 30 | 4–6 |
| **New objects (ours)** | **10** | **5** |
| **Total** | **40** | |

### The ten new subjects

![The ten new object subjects](assets/new_objects.jpg)

We photographed all ten ourselves, five images each under varied backgrounds and lighting. Because we captured them, they carry no licensing restrictions and ship directly in this repository under [CC BY 4.0](LICENSE-DATA) — images *and* captions, in [`data/new_objects/`](data/new_objects/).

They also broaden the benchmark: the original DreamBooth set leans on plush toys and matte household objects, while these add specular brushed metal, tinted and translucent glass, woven carbon fibre, and fabric speaker grilles.

### The thirty DreamBooth subjects

Not redistributed here — those images belong to their authors and to the Unsplash photographers they came from. `data/get_dreambooth.sh` fetches them from the [official release](https://github.com/google/dreambooth) and assembles all 40 subjects into `data/subjects/`. Provenance and licensing: [`data/dreambooth/README.md`](data/dreambooth/README.md).

### Prompts

Every subject gets **four context prompts** placing it in novel scenes, actions, and viewpoints, written individually per subject rather than stamped from a shared template. All 160 are released for all 40 subjects, including the DreamBooth ones — the prompts are ours even where the images are not.

```python
from benchmark.prompts import prompts_for_subject, apply_trigger

prompts_for_subject("water_bottle")[0]
# 'a photo of TOK water bottle standing on a mossy rock beside a mountain stream'

apply_trigger(prompts_for_subject("water_bottle")[0], "zjw")
# 'a photo of zjw water bottle standing on a mossy rock beside a mountain stream'
```

`TOK` is a placeholder — substitute whatever trigger token you train with.

---

## 2. Concept Fidelity Score

*Train an adapter on one backpack, then ask the model for a dog. Does it still know what a dog looks like?*

We call the answer **concept drift**: the unintended influence of a personalization adapter on unrelated concepts. It is measured by two complementary probes, each pairing a base-model generation against a personalized one from the **same prompt and the same seed**, so what is measured is the adapter rather than sampling noise.

**CFS_ext — far-concept drift** *(lower is better)*
The adapter is loaded but its trigger token is **absent**; the prompt names an unrelated concept drawn deterministically from a fixed pool of 60. A well-contained adapter should change nothing. The concept is chosen from a hash of the subject name, so every method probes a given subject with the same concept, on every run, on any machine.

**CFS_VQA — compositional capacity** *(higher is better)*
The mirror image: adapter loaded, trigger **present**, prompt asking for the subject *together with* a sibling object — "TOK stapler together with a tape dispenser". An adapter that has collapsed toward reproducing only itself cannot render the second object. Scored by Qwen3-VL-8B-Instruct on a five-level scale mapped to {0.1, 0.3, 0.5, 0.7, 0.9}.

**This is not the forgetting studied in continual personalization.** Those metrics track concepts the model *was* trained on, earlier in a task sequence. CFS isolates what a **single** adaptation costs concepts the model was **never asked to learn**. Concept erasure has studied the same effect in reverse — removing a concept damages nearby ones — and personalization is that problem the other way round, adding a concept instead of removing one. That side of it had gone unmeasured.

**Why it matters:** stability disagrees with fidelity. On SDXL the two orderings are nearly inverted — LoRA is the most faithful adapter (DINOv2 0.741) yet drifts the most (CFS_ext 0.288), while LoHA is the least faithful (0.502) and the most contained (0.078). A fidelity-only ranking would reward the method doing the most collateral damage. That is the blind spot CFS exists to expose.

→ [`docs/CFS.md`](docs/CFS.md)

---

## 3. APEX

Thirteen metrics, six families, one number — designed so that weaknesses stay visible instead of averaging away.

```
F = (DINOv2 · CLIP-I)^½                    fidelity
P = (CLIP-T · VQA)^½                       prompt adherence
R = (PickScore · ImageReward · HPSv3)^⅓    preference quality
Y = (StyleLoss · LPIPS)^½                  style consistency
D = (Vendi · CMMD)^½                       diversity
S = (CFS_ext · CFS_VQA)^½                  stability

APEX = (F · P · R · Y · D · S)^⅙
```

Two properties do the work:

**Fixed reference ranges.** Each metric is normalised against a range fixed in advance, not min-maxed over your comparison set. Adding a method never changes anyone else's score, and scores are comparable across papers and across time.

**Geometric means throughout.** No method can buy its way out of a weak family with a strong one. Every family has to be at least adequate.

An optional bounded efficiency discount folds in adapter size, training time, backbone size, and generation time — capped at 5%, so cost can influence the ranking without dominating it.

→ [`docs/APEX.md`](docs/APEX.md)

---

## The thirteen metrics

| Family | Metrics |
|---|---|
| Fidelity | DINOv2 ↑, CLIP-I ↑ |
| Prompt adherence | CLIP-T ↑, VQA ↑ |
| Preference quality | PickScore ↑, ImageReward ↑, HPSv3 ↑ |
| Style consistency | Style Loss ↓, LPIPS ↓ |
| Diversity | Vendi Score ↑, CMMD ↓ |
| Stability | CFS_ext ↓, CFS_VQA ↑ |

Eleven score existing images (`scripts/run_metrics.py`); the two CFS probes need paired generation (`scripts/compute_cfs.py`).

→ [`docs/METRICS.md`](docs/METRICS.md)

---

## Running the benchmark

```bash
# 1. Score your generated images against their reference subjects
python scripts/run_metrics.py \
    --generations_dir generations \
    --dataset_dir data/subjects \
    --output_csv results/metrics.csv

# 2. Measure stability (PEFT methods only) — two passes, see docs/CFS.md
python scripts/compute_cfs.py \
    --backbone sdxl --adapter_root outputs \
    --methods lora loha lokr adalora shira \
    --output_csv results/cfs_sdxl.csv

python scripts/qwen3vl_compose_eval.py \
    --backbone sdxl --output_csv results/cfs_sdxl.csv

# 3. Aggregate and rank
python scripts/aggregate_results.py \
    --metrics_csv results/metrics.csv \
    --cfs_csv results/cfs_sdxl.csv \
    --output_csv results/per_method.csv

python scripts/compute_apex.py --input_csv results/per_method.csv
```

Expected image layout:

```
generations/<method>/<subject>/prompt_00/
    image_00.png
    prompt.txt        # or generation_config.json with a "prompt" key
```

→ [`docs/REPRODUCE.md`](docs/REPRODUCE.md) for the full walkthrough, the paper's training protocol, and troubleshooting.

### What is not here

Training and generation code. Personalization methods differ too much to share a runner — a LoRA needs a training loop, IP-Adapter needs none, an image-to-image model needs a reference image at inference — so producing the images is left to you, and the benchmark starts once you have them. What matters for comparability is that everyone *scores* the same way, and that is what this repository pins down.

The exception is CFS, which must generate by construction: it compares base and personalized output from the same prompt and seed, so `compute_cfs.py` loads a backbone and produces those pairs itself.

---

## Repository layout

```
benchmark/
  apex.py                     APEX (paper Eqs. 2–7)
  prompts.py                  subjects, prompts, CFS probe pools
  pipelines.py                backbone + adapter loading, for CFS
  metrics/                    the thirteen metrics
data/
  new_objects/                our 10 subjects: 50 images + captions  ← released here
  dreambooth/                 how to fetch the other 30
  prompts/                    160 evaluation prompts, classes, caption prefixes
  cfs/                        60-concept far pool, near-class overrides
  get_dreambooth.sh
scripts/
  run_metrics.py              eleven metrics over generated images
  compute_cfs.py              CFS probes (pass 1: generate + measure drift)
  qwen3vl_compose_eval.py     CFS_VQA (pass 2: VLM judge)
  aggregate_results.py        per-subject → per-method
  compute_apex.py             per-method → APEX ranking
  plot_cfs_figure.py          the qualitative CFS figure
docs/                         METRICS · CFS · APEX · REPRODUCE
```

---

## Scope and responsible use

**DreamBooth-Ext contains object subjects only.** We deliberately exclude human subjects: personalization applied to people enables impersonation and non-consensual imagery, and we regard the risk of releasing such data as outweighing its evaluation benefit. The released benchmark is intended for evaluating personalization on objects, and we discourage its extension to human identities.

---

## Citing

```bibtex
@inproceedings{ozbay2026benchmarking,
  title     = {Benchmarking Personalization Methods for Text-to-Image Generation:
               Dataset, Metrics, and a Comprehensive Evaluation Framework},
  author    = {{\"O}zbay, Kutay and Ba{\c{s}}tanlar, Yal{\i}n},
  booktitle = {Proceedings of the European Conference on Computer Vision (ECCV)
               Workshops, Workshop on Instance-Level Recognition and Generation (ILR+G)},
  year      = {2026}
}
```

If you use the ten new object subjects, please also credit them under [CC BY 4.0](LICENSE-DATA).

---

## Licensing

| What | Licence |
|---|---|
| Code in this repository | [MIT](LICENSE) |
| The 10 new object subjects and their captions | [CC BY 4.0](LICENSE-DATA) |
| Evaluation prompts (all 40 subjects) | [CC BY 4.0](LICENSE-DATA) |
| The 30 DreamBooth subjects | Not redistributed — [see upstream terms](data/dreambooth/README.md) |

---

## Acknowledgements

This research was made possible through the infrastructure, compute resources, and technical support provided by **HubX**, where this work was conducted. We thank the HubX AI Lab team, and in particular Yunus Emre, for valuable insights and support in experiment design and result evaluation.

The benchmark builds on the dataset released with [DreamBooth](https://github.com/google/dreambooth) (Ruiz et al., CVPR 2023).
