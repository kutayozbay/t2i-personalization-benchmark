# The thirteen metrics

Personalized generation is multi-objective. A method has to preserve the
subject, follow the prompt, look good, stay stylistically consistent, produce
varied samples, and leave unrelated concepts alone. No single number captures
all six, so DreamBooth-Ext reports thirteen metrics in six families and combines
them with [APEX](APEX.md).

| Family | Metric | Direction | Backing model | Module |
|---|---|:--:|---|---|
| **Fidelity** | DINOv2 | ↑ | `facebook/dinov2-base` | `metrics/identity.py` |
| | CLIP-I | ↑ | `openai/clip-vit-base-patch32` | `metrics/identity.py` |
| **Prompt adherence** | CLIP-T | ↑ | `openai/clip-vit-base-patch32` | `metrics/prompt.py` |
| | VQA | ↑ | VQAScore | `metrics/reward_advanced.py` |
| **Preference quality** | PickScore | ↑ | PickScore v1 | `metrics/reward_advanced.py` |
| | ImageReward | ↑ | ImageReward v1.0 | `metrics/quality.py` |
| | HPSv3 | ↑ | HPSv3 | `metrics/reward_advanced.py` |
| **Style consistency** | Style Loss | ↓ | VGG19 Gram matrices | `metrics/style.py` |
| | LPIPS | ↓ | LPIPS (AlexNet) | `metrics/style.py` |
| **Diversity** | Vendi Score | ↑ | CLIP similarity kernel | `metrics/diversity.py` |
| | CMMD | ↓ | CLIP feature MMD | `metrics/distribution.py` |
| **Stability** | CFS_ext | ↓ | `facebook/dinov2-large` | [`CFS.md`](CFS.md) |
| | CFS_VQA | ↑ | Qwen3-VL-8B-Instruct | [`CFS.md`](CFS.md) |

Eleven of them score existing images and are computed by
`scripts/run_metrics.py`. The two CFS probes need paired base/adapter generation
and live in `scripts/compute_cfs.py`.

## What each one is for

**Fidelity — is it the right subject?**
DINOv2 is the primary fidelity signal: its self-supervised features encode
object structure and appearance without leaning on class labels. CLIP-I is
softer and more semantic, and is read alongside it rather than instead of it.
Both compare each generated image against the mean feature of the subject's
reference images.

Fidelity alone cannot rank personalization methods, and the benchmark makes that
concrete. IP-Adapter tops CLIP-I — but it copies features straight out of the
reference image, and an image-to-reference similarity score rewards that copying
even when almost nothing was re-rendered. The same method then collapses on
prompt adherence. Strong appearance fidelity is necessary, not sufficient.

**Prompt adherence — did it do what was asked?**
CLIP-T is the cosine similarity between image and prompt in CLIP space. VQA
verifies attributes and object relations explicitly. The two divide the labour:
CLIP-T saturates and barely separates methods, while VQA is what exposes
IP-Adapter's collapse. Report both.

All methods are evaluated with the same short, generic prompts rather than long
engineered ones. That is deliberate — detailed prompts would reward whichever
model has the strongest text encoder, and measure prompt engineering instead of
personalization.

**Preference quality — does it look good to people?**
ImageReward and PickScore are trained on large pools of human pairwise choices;
HPSv3 is a wide-spectrum human preference predictor. Three independent rewards
agreeing is stronger evidence than any one of them. In practice this family is
governed by the backbone rather than the adaptation method.

**Style consistency — does it match the subject's look?**
Style Loss is the distance between Gram matrices of VGG features, the classic
texture-and-colour statistic from neural style transfer. LPIPS is a learned
perceptual distance calibrated to human judgements. Lower is better for both.

**Diversity — is it varied, and is it realistic?**
Vendi Score is the effective number of distinct images in a generated set,
computed from the eigenvalues of a similarity kernel; a low value flags mode
collapse. CMMD is a maximum mean discrepancy between generated and reference
images in CLIP feature space. These two measure genuinely different things and
routinely disagree — high internal variety and closeness to the real
distribution are not the same property, which is exactly why collapsing them
into one number would mislead.

**Stability — what did adaptation cost everything else?**
The contribution of this benchmark. See [CFS.md](CFS.md).

## Units

Two metrics are reported on a different scale from the one the code emits, and
both conversions are applied by `scripts/aggregate_results.py`:

| Metric | Raw | Reported | Why |
|---|---|---|---|
| PickScore | ~21.8 | 0.218 | Divided by 100, onto its native cosine scale |
| Style Loss | 1.195e-4 | 1.195 | Multiplied by 1e4, matching the APEX reference range |

Getting either wrong silently shifts APEX, so do the conversion through
`aggregate_results.py` rather than by hand.

## How many images per prompt

Generate **four**, as in the paper. The diversity family needs more than one
sample to mean anything: Vendi is trivially 1.0 for a single image, and CMMD's
unbiased MMD estimator is undefined below two samples and returns NaN. The Vendi
reference range in APEX is `[1, N]` with N = 4, so a different count also shifts
its normalisation. `run_metrics.py` warns when a prompt run has fewer than two
images.

The other nine metrics are per-image averages and work with any count.

## Note on DINOv2 checkpoints

The fidelity metric uses `facebook/dinov2-base` (ViT-B/14, 768-d); the CFS
embedder uses `facebook/dinov2-large` (ViT-L/14, 1024-d), as specified in paper
Sec. 4.2. This is intentional, not a mismatch — but do not compare a CFS drift
value against a DINOv2 fidelity value as though they lived in the same space.

## Adding a metric

Implement a class exposing `evaluate(gen_images, ref_images, prompts=None) -> float`,
returning NaN when it cannot be computed. Register it in the `METRICS` dict of
`scripts/run_metrics.py`, then, if it should count toward APEX, add a fixed
reference range in `benchmark/apex.py` and place it in a family. Fixed ranges are
what make APEX comparable across papers — a min-max over your own comparison set
would not be.
