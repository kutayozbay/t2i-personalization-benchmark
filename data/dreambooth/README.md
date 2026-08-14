# The 30 DreamBooth subjects (not redistributed here)

DreamBooth-Ext builds on the dataset released with

> **DreamBooth: Fine Tuning Text-to-Image Diffusion Models for Subject-Driven Generation.**
> Nataniel Ruiz, Yuanzhen Li, Varun Jampani, Yael Pritch, Michael Rubinstein, Kfir Aberman. CVPR 2023.

Those images belong to their authors and to the Unsplash photographers they were
sourced from, so this repository does **not** redistribute them. Fetch them from
the official release instead:

```bash
bash data/get_dreambooth.sh
```

That clones <https://github.com/google/dreambooth> and assembles all 40 subjects
— the 30 below plus the 10 in [`../new_objects/`](../new_objects/) — into
`data/subjects/`, which is the layout every script in this repo expects.

## Provenance and licensing

Ownership, per-image credits, and the applicable Unsplash licence are documented
in `references_and_licenses.txt` inside the upstream repository. Some images were
photographed by the DreamBooth authors; the rest come from Unsplash, credited
per subject. Consult that file before redistributing anything from this set —
the terms are theirs, not ours, and nothing in this repository's LICENSE or
LICENSE-DATA applies to it.

## The 30 subjects

9 live subjects and 21 objects, 4–6 images each.

| Live subjects | Objects |
|---|---|
| `cat`, `cat2` | `backpack`, `backpack_dog`, `bear_plushie`, `berry_bowl`, `can`, `candle` |
| `dog`, `dog2`, `dog3` | `clock`, `colorful_sneaker`, `duck_toy`, `fancy_boot` |
| `dog5`, `dog6`, `dog7`, `dog8` | `grey_sloth_plushie`, `monster_toy`, `pink_sunglasses`, `poop_emoji` |
| | `rc_car`, `red_cartoon`, `robot_toy`, `shiny_sneaker`, `teapot`, `vase`, `wolf_plushie` |

Their four evaluation context prompts each, and their class tokens, **are**
released here — see [`../prompts/eval_prompts.json`](../prompts/eval_prompts.json).
Prompts are ours; only the images are upstream.

## Expected layout

After running the fetch script:

```
data/subjects/
├── backpack/            # from DreamBooth
│   ├── 00.jpg
│   └── ...
├── cap/                 # from data/new_objects/
│   ├── IMG_2477.jpg
│   ├── ...
│   └── metadata.jsonl
└── ...                  # 40 subject directories in total
```

If you already have the DreamBooth images somewhere, point the scripts at your
own copy with `--dataset_dir` instead; the only requirement is one directory per
subject, named exactly as in `eval_prompts.json`.
