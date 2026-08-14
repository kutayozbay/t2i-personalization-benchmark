# Running the benchmark end to end

What this repository does and does not cover, and how to get from your own
personalization method to an APEX score.

## Scope

This is the **evaluation** half of the paper. It ships the dataset, the prompts,
the thirteen metrics, CFS, and APEX.

It does **not** ship training or generation code. Personalization methods differ
too much to share a runner — a LoRA needs a training loop, IP-Adapter needs
none, and an image-to-image model needs a reference image at inference — so
producing the images is left to you, and the benchmark starts once you have
them. What matters is that everyone scores images the same way, which is what
this repo pins down.

The one exception is CFS, which *must* generate: it compares base-model and
personalized output from the same prompt and seed, so `scripts/compute_cfs.py`
loads a backbone and produces those pairs itself.

## 0. Install

```bash
git clone https://github.com/kutayozbay/t2i-personalization-benchmark
cd t2i-personalization-benchmark

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## 1. Get the dataset

```bash
bash data/get_dreambooth.sh
```

Assembles all 40 subjects into `data/subjects/` — the 10 we photographed (in
this repo) plus the 30 from Google's DreamBooth release (fetched). See
[`data/dreambooth/README.md`](../data/dreambooth/README.md).

## 2. Generate images with your method

Train or configure your method per subject, then generate **four images per
subject**, one for each context prompt in
[`data/prompts/eval_prompts.json`](../data/prompts/eval_prompts.json):

```python
from benchmark.prompts import apply_trigger, prompts_for_subject, subjects

for subject in subjects():                       # all 40
    for i, prompt in enumerate(prompts_for_subject(subject)):
        prompt = apply_trigger(prompt, "zjw")    # TOK -> your trigger token
        image = your_method.generate(subject, prompt, seed=42)
        image.save(f"generations/mymethod/{subject}/prompt_{i:02d}/image_00.png")
```

Write the prompt next to each image so the scorer can find it:

```
generations/<method>/<subject>/prompt_00/
    image_00.png
    prompt.txt                # or generation_config.json with a "prompt" key
```

Prompts in the JSON carry the literal placeholder `TOK` — substitute your own
trigger token. Do not assume `TOK` is what your adapter was trained with; ours
use `zjw`.

**Protocol used in the paper**, if you want comparable numbers: all PEFT methods
share one training budget rather than per-method schedules — 500 steps, batch
size 1, gradient clipping at norm 1.0, a constant learning rate, a
DreamBooth-style objective, and no prior-preservation loss — trained
independently per subject, with each method's hyperparameters taken from its own
paper or reference implementation and left untuned on this benchmark.
Inference-time adapters and image-to-image models use their standard generation
configurations. All runs on a single NVIDIA H100 80GB.

## 3. Score the images

```bash
python scripts/run_metrics.py \
    --generations_dir generations \
    --dataset_dir data/subjects \
    --output_csv results/metrics.csv
```

Eleven metrics, one CSV row per (method, subject, prompt). Each metric loads its
own model, so use `--metrics dinov2 clip_i clip_t` to keep a quick check quick.
Interrupted runs resume — existing rows are skipped.

## 4. Measure stability (PEFT methods only)

```bash
# Pass 1 — generate probe images, measure far-concept drift
python scripts/compute_cfs.py \
    --backbone sdxl --adapter_root outputs \
    --methods lora loha lokr adalora shira \
    --output_csv results/cfs_sdxl.csv

# Pass 2 — score compositional images (separate environment; see docs/CFS.md)
conda activate qwen3vl
python scripts/qwen3vl_compose_eval.py \
    --backbone sdxl --output_csv results/cfs_sdxl.csv
```

Skip this for training-free methods — they modify no weights, so there is
nothing to drift.

## 5. Aggregate and rank

```bash
python scripts/aggregate_results.py \
    --metrics_csv results/metrics.csv \
    --cfs_csv results/cfs_sdxl.csv \
    --output_csv results/per_method.csv

python scripts/compute_apex.py \
    --input_csv results/per_method.csv \
    --ideal-stability-for ip_adapter \
    --output_csv results/apex.csv
```

`aggregate_results.py` averages over subjects and applies the two unit
conventions (PickScore ÷ 100, Style Loss × 1e4) — do not do those by hand.

## 6. Figures, optionally

```bash
python scripts/plot_cfs_figure.py \
    --backbone sdxl \
    --overfit shira candle --healthy loha cat2 \
    --output figures/fig_cfs_sdxl.pdf
```

Pick the two adapters from your own `cfs_*.csv`: a high `cfs_ext` row and a low
one.

## Comparing against the paper

Published values are in Tabs. 3–8 of the paper. Because APEX uses fixed
reference ranges, **your APEX for a new method is directly comparable with the
published numbers** without recomputing theirs — that is the point of fixing the
ranges rather than min-maxing over the comparison set.

Two caveats when comparing metric-by-metric:

- Different backbone weights, schedulers, or step counts move the absolute
  numbers. The paper's setup is in step 2 above.
- Reward models are versioned. HPSv3, ImageReward and PickScore checkpoints
  change; pin the ones in `requirements.txt` if you need exact agreement.

## Troubleshooting

**`No image runs found under generations/`** — check the layout is
`<method>/<subject>/<prompt_run>/*.png`. A subject directory containing images
directly also works, and is reported as run `.`.

**`No reference images for subject 'x'`** — `--dataset_dir` should contain one
directory per subject, named exactly as in `eval_prompts.json`. Run
`data/get_dreambooth.sh` if you have not.

**Prompt metrics are all NaN** — no `prompt.txt` or `generation_config.json` was
found in the prompt run directory.

**`no adapter at .../<method>/<subject>`** — `compute_cfs.py` looks for
`adapter_model.safetensors`, `adapter_config.json` or
`pytorch_lora_weights.safetensors` under `<adapter_root>/<method>/<subject>/`,
including the `final_model/` and `final_model/adapter/` nestings.

**WaveFT adapters fail to load** — they need the Sparse_PEFT fork:
`git clone https://github.com/Bilican/Sparse_PEFT ~/Sparse_PEFT`.

**`vqa_cfs` is empty after `compute_cfs.py`** — expected. That column is filled
by `scripts/qwen3vl_compose_eval.py` in a second pass.
