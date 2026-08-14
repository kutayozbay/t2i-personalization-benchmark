# APEX — Aggregate Personalization Evaluation indeX

Thirteen metrics across six families, one number.

Ranking personalization methods across many unrelated metrics is awkward, and no
method leads on all of them at once. APEX gives one reproducible ranking without
hiding the trade-offs that produced it: the six family scores are reported
alongside the composite, so a high APEX built on a weak family is visible.

Two design decisions carry the whole idea.

## 1. Fixed reference ranges, not min-max over your comparison set

Every metric is normalised with a range fixed *a priori*, so a normalised value
is **absolute**. Adding a method to the comparison does not change anyone else's
score, and a score you compute today is comparable with one computed by someone
else next year.

```
                min( max( (x − ℓ) / (u − ℓ), ε ), 1 )     higher-is-better
x̃  =                                                                            (Eq. 2)
                min( max( (u − x) / (u − ℓ), ε ), 1 )     lower-is-better
```

with `ε = 0.01`. Lower-is-better metrics are inverted, so after normalisation
higher always means better.

| Metric | Range `[ℓ, u]` | Why |
|---|---|---|
| DINOv2, CLIP-I, CLIP-T, PickScore | `[0, 1]` | Cosine scores |
| VQA, LPIPS, CFS_ext, CFS_VQA | `[0, 1]` | Naturally bounded |
| Vendi | `[1, 4]` | Bounded by N = 4 generated images |
| CMMD | `[0, 2]` | Naturally bounded |
| HPSv3 | `[0, 15]` | Unbounded — fixed operating range |
| ImageReward | `[−2, 2]` | Unbounded — fixed operating range |
| Style Loss (×1e4) | `[0, 3]` | Unbounded — fixed operating range |

Lower-is-better: Style Loss, LPIPS, CMMD, CFS_ext.

These live in `benchmark.apex.REFERENCE_RANGES`. Change them and you are no
longer computing APEX.

## 2. Geometric means throughout

A method cannot buy its way out of a weak family with a strong one. Each family
is the unweighted geometric mean of its normalised metrics:

```
F = (DINOv2 · CLIP-I)^(1/2)              fidelity
P = (CLIP-T · VQA)^(1/2)                 prompt adherence
R = (PickScore · ImageReward · HPSv3)^(1/3)   preference quality
Y = (StyleLoss · LPIPS)^(1/2)            style consistency
D = (Vendi · CMMD)^(1/2)                 diversity
S = (CFS_ext · CFS_VQA)^(1/2)            stability
```

and APEX is the geometric mean of the six:

```
APEX = (F · P · R · Y · D · S)^(1/6)                                          (Eq. 3)
```

The floor `ε` exists so a single zero cannot annihilate the whole product.

All six families are weighted equally, through a plain geometric mean rather
than a fitted or hand-tuned weighting. That is a deliberate limitation, not an
oversight: in practice the resulting order tracks the per-metric tables rather
than producing surprising reversals.

## The efficiency discount

Four cost signals, spanning several orders of magnitude, so sizes and counts are
compressed with a logarithm and times with a square root:

```
x₁ = log(1 + s)      adapter size, MB
x₂ = √t_tr           training time per subject, seconds
x₃ = log(p_gen)      backbone parameter count
x₄ = √t_gen          generation time per image, seconds                       (Eq. 4)
```

Each is min–max normalised **independently** across the methods being compared
(Eq. 5), and the cost is their mean (Eq. 6):

```
c = ¼ Σ ν(xᵢ)   ∈ [0, 1]
```

Normalising each signal separately is essential — the four quantities are in
different units, and a single normalisation over their sum would let the
largest-scaled signal dominate.

The final score applies a **bounded** discount:

```
APEX_E = APEX · (1 − λc),   λ = 0.05                                          (Eq. 7)
```

So cost can influence the ranking by at most 5%, but never dominate it.

Note the asymmetry with APEX itself: APEX uses fixed ranges and is independent
of the comparison set, whereas `c` is min–max across the set by definition.
`compute_apex_table()` therefore scores the whole set together, and excludes
training-free rows from the cost range so they cannot shift it.

## Training-free methods

Inference-time adapters and image-to-image models modify no weights, so CFS is
undefined for them and APEX_E is meaningless. Two options:

**Rank them on what was measured.** Leave `cfs_ext`/`cfs_vqa` empty and the
stability family is dropped from the geometric mean:

```python
compute_apex({"dinov2": 0.705, ...})     # S is NaN, APEX uses the other five
```

**Reproduce the paper.** Grant them the ideal stability term:

```python
from benchmark.apex import IDEAL_STABILITY, compute_apex
compute_apex({**metrics, **IDEAL_STABILITY})
```

or on the command line, `--ideal-stability-for ip_adapter qwen_image_edit_2511`.

Either way, **those APEX values are upper bounds** and should be read as such;
the per-metric tables stay comparable across all methods regardless.

`IDEAL_STABILITY` exists because the correct values are easy to get wrong by
hand: `cfs_ext` measures drift and is lower-is-better, so its ideal raw value is
`0.0`, while `cfs_vqa` measures capacity and its ideal is `1.0`. Passing `1.0`
for both — the intuitive guess — floors the stability family at `ε` and drives
APEX *down* by roughly a third.

## Usage

```python
from benchmark.apex import compute_apex

scores = compute_apex({
    "dinov2": 0.741, "clip_i": 0.863,
    "clip_t": 0.312, "vqa": 0.913,
    "pickscore": 0.209, "imagereward": 0.184, "hpsv3": 6.260,
    "styleloss": 1.195, "lpips": 0.602,          # Style Loss scaled by 1e4
    "vendi": 1.344, "cmmd": 0.099,
    "cfs_ext": 0.288, "cfs_vqa": 0.387,
})
scores["apex"]   # 0.486
scores["F"]      # 0.800
```

From CSVs:

```bash
python scripts/aggregate_results.py \
    --metrics_csv results/metrics.csv \
    --cfs_csv results/cfs_sdxl.csv results/cfs_flux.csv \
    --output_csv results/per_method.csv

python scripts/compute_apex.py --input_csv results/per_method.csv
```

To include APEX_E, add these columns to `per_method.csv` — they are plain
numbers, measured however you like:

| Column | Unit |
|---|---|
| `adapter_size_mb` | MB on disk |
| `train_seconds` | seconds per subject |
| `backbone_params` | total parameter count |
| `gen_seconds` | seconds per image |

Rows with none of them get APEX only.

## Checking your setup

To confirm the pipeline is wired up correctly, take any method's per-metric
values from Tabs. 3–7 of the paper, pass them to `compute_apex`, and compare
against that method's row in Tab. 8. The family scores and APEX should match to
the three decimals the paper prints.
