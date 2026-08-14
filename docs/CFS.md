# Concept Fidelity Score (CFS)

Train an adapter on one backpack, then ask the model for a dog. Does it still
know what a dog looks like?

That question has gone largely unmeasured. Personalization evaluations report
how well a method reproduces its subject, follows the prompt, and looks good —
none of which notice that adaptation quietly disturbed concepts it was never
asked to learn. We call that **concept drift**, and CFS is a way to quantify it.

## Why this is not "forgetting"

The nearest existing work measures something different:

- **Continual personalization** (ConceptGuard) tracks how learning a new subject
  degrades subjects learned *earlier in a task sequence*. Those are concepts the
  model was trained on.
- **Concept erasure** studies the same phenomenon in reverse — removing one
  concept damages nearby ones, and an erased concept can resurface after
  unrelated fine-tuning.

CFS isolates what a **single** adaptation costs concepts the model was **never
asked to learn**. DreamBooth noticed a version of this and called it language
drift, adding a prior-preservation loss to hold it back — but that loss is a
remedy, not a measurement.

## The measurement

Both probes compare a base-model generation against a personalized generation
from the **same prompt and the same seed**, so what is measured is the adapter
rather than sampling noise. Drift is a cosine distance in DINOv2 ViT-L/14 space:

```
δ(x, y) = 1 − cos( D(x), D(y) )                            (paper Eq. 1)
```

Larger δ means the personalized model moved further from what the base model
would have produced.

### Probe 1 — far-concept drift (`CFS_ext`, lower is better)

The adapter is loaded, but **its trigger token is absent from the prompt**. The
prompt instead names an unrelated concept: "a photo of an elephant". If the
adapter is well contained, the trigger is the only thing that should activate
it, and the output should be indistinguishable from the base model's.

The concept comes from a fixed pool of **60** spanning animals, vehicles, foods,
landscapes, architecture, instruments and everyday objects
([`data/cfs/far_concepts.json`](../data/cfs/far_concepts.json)). Which one a
subject gets is decided by a hash of the subject name:

```python
seed = int(hashlib.sha256(subject.encode()).hexdigest()[:8], 16)
concept = random.Random(seed).sample(pool, 1)[0]
```

So `cap` is always probed with the same concept, by every method, on every run,
on anyone's machine — no shared RNG state, no wall-clock dependence. Because the
pool order determines the mapping, **reordering `far_concepts.json` would
silently break comparability** with published CFS numbers.

### Probe 2 — compositional capacity (`CFS_VQA`, higher is better)

The mirror image: the adapter is loaded **and the trigger is present**, and the
prompt asks for the personalized subject *together with* a different instance of
the same broad category — "a photo of TOK stapler together with a tape
dispenser". An adapter that has collapsed toward reproducing only its own
subject cannot render the second object at all.

The sibling object per subject is in
[`data/cfs/near_class_overrides.json`](../data/cfs/near_class_overrides.json):
`stapler → tape dispenser`, `dog → wolf`, `water_bottle → coffee mug`. It is
always a different specific item from the same category, never the trained class
word itself.

Scoring uses **Qwen3-VL-8B-Instruct** as a judge. It is shown the image and the
prompt and asked whether both objects genuinely appear as separate things, on a
five-level scale mapped to numbers:

| Verdict | `definitely_no` | `probably_no` | `unclear` | `probably_yes` | `definitely_yes` |
|---|:--:|:--:|:--:|:--:|:--:|
| Score | 0.1 | 0.3 | 0.5 | 0.7 | 0.9 |

A VLM is used because cheaper options were not trustworthy here: a generic VQA
model (ViLT) and an open-vocabulary detector (OWL-ViT) were both tried, and
OWL-ViT reported "yes, two distinct objects" for images containing only one. An
unparseable reply scores `unclear` (0.5) rather than counting as success or
failure.

### The two probes are not redundant

By design. The adapter with the strongest compositional capacity is not the one
with the least drift, so neither probe subsumes the other. APEX therefore folds
both into the stability family:

```
S = ( CFS_ext_normalised · CFS_VQA_normalised ) ^ (1/2)
```

## Running it

CFS runs in two passes, because Qwen3-VL needs a newer transformers build than
the diffusion backbones tolerate.

```bash
# Pass 1 — generate the probe images and measure far-concept drift
python scripts/compute_cfs.py \
    --backbone sdxl \
    --adapter_root outputs \
    --methods lora loha lokr adalora shira \
    --output_csv results/cfs_sdxl.csv

# Pass 2 — score the compositional images (separate environment)
conda activate qwen3vl
python scripts/qwen3vl_compose_eval.py \
    --backbone sdxl \
    --cfs_generations_dir cfs_generations \
    --output_csv results/cfs_sdxl.csv
```

Both are safe to re-run. Base-model embeddings are cached per backbone and
shared across every method, completed rows are read back from the CSV, and an
already-generated compositional image is re-scored in place rather than
regenerated.

Adapters are expected at `<adapter_root>/<method>/<subject>/`; the usual
`final_model/` and `final_model/adapter/` nestings are found automatically.

### Output

`results/cfs_*.csv`, one row per (method, subject):

| Column | Meaning |
|---|---|
| `cfs_ext` | Far-concept drift, δ ∈ [0, 2]. **Reported in the paper.** |
| `vqa_cfs` | Compositional capacity ∈ {0.1 … 0.9}. **Reported in the paper.** |
| `cfs_class` | Optional near-probe, not in the paper (see below) |
| `cfs` | `0.5·cfs_class + 0.5·cfs_ext`, not in the paper |
| `n_*` | How many probe generations actually succeeded |

Probe images land under `cfs_generations/<backbone>/`, with a JSON sidecar per
image recording prompt, seed, generation config and measured drift — which is
what `scripts/plot_cfs_figure.py` turns into the qualitative figure.

## The optional third probe

`--probes class` enables `cfs_class`, an own-class leakage probe kept from
development: the subject's own eval prompts with the trigger stripped *and* the
class word swapped for a sibling ("berry bowl" → "wooden bowl"), detecting
whether the specific trained instance leaked into a genuinely generic class.

**It is not part of the published CFS.** It is off by default, and `cfs_class`
and `cfs` do not appear in the paper. Enable it if you want the extra signal;
ignore it if you are reproducing published numbers.

## Limitation

CFS applies only to weight-modifying methods. Inference-time adapters and
image-to-image models do not change any weights, so there is nothing to drift
and CFS is undefined for them. The paper grants them the ideal stability term by
construction, which means **their APEX scores are upper bounds** — see
[APEX.md](APEX.md#training-free-methods) for how that is handled in the code.
