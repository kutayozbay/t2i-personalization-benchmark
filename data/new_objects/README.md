# The 10 new object subjects

These are the subjects we contributed to DreamBooth-Ext. We photographed all of
them ourselves, so unlike the DreamBooth half of the benchmark they carry no
licensing restrictions and ship directly in this repository under
[CC BY 4.0](../../LICENSE-DATA).

50 images: **10 subjects × 5 images**, ~15 MB.

| Subject | Class token | Near-class probe | What it looks like |
|---|---|---|---|
| `cap` | cap | beanie | Red baseball cap, embroidered prancing-horse emblem |
| `flashdrive` | USB flash drive | external hard drive | Small navy plastic drive, retractable connector |
| `ironman_lego` | lego figure | action figure | Red-and-gold LEGO helmet on a display stand |
| `mouse` | computer mouse | computer keyboard | Light blue wireless mouse, matte moulded plastic |
| `parfume` | perfume bottle | lotion bottle | Dark gradient glass bottle, ribbed black cap |
| `sneaker` | sneaker | leather boot | Mustard high-top sneakers, canvas and suede |
| `stapler` | stapler | tape dispenser | Translucent blue stapler over a steel mechanism |
| `stereo` | stereo speaker | desktop computer | Small red portable speaker, fabric grille and strap |
| `wallet` | wallet | handbag | Black card holder, woven carbon-fibre texture |
| `water_bottle` | water bottle | coffee mug | Matte black insulated flask, brushed steel cap |

![The ten new object subjects](../../assets/new_objects.jpg)

The near-class column is the sibling object the CFS compositional probe asks for
alongside the subject; see [`../cfs/near_class_overrides.json`](../cfs/near_class_overrides.json).

## Capture protocol

Five images per subject, each under a different background and lighting —
desks, staircases, fabric, kitchen counters, plain backdrops — so that subject
fidelity is not confounded with a single memorised background. Shot handheld on
a phone camera at the object's natural scale, no studio rig, no post-processing.

These ten broaden the texture and shape diversity of the original DreamBooth
set, which leans heavily on plush toys and matte household objects: they add
specular brushed metal, translucent and tinted glass, woven carbon-fibre
texture, fabric speaker grilles, and articulated moulded parts.

## Layout

```
data/new_objects/<subject>/
├── <image>.jpg          # 5 reference images
└── metadata.jsonl       # one caption per image
```

`metadata.jsonl` is one JSON object per line, in the format the diffusers
training scripts read directly:

```json
{"file_name": "IMG_2477.jpg", "prompt": "photo of TOK cap, A red baseball cap with a yellow and black emblem featuring a prancing horse is placed on a marble staircase"}
```

`TOK` is a placeholder for whatever trigger token you train with — substitute
your own via `benchmark.prompts.apply_trigger`. The captions describe both the
subject and its surroundings, so a caption-conditioned trainer can separate the
two.

## Evaluation prompts

The four context prompts used to evaluate each subject are **not** in
`metadata.jsonl` — those are training captions. Evaluation prompts live in
[`../prompts/eval_prompts.json`](../prompts/eval_prompts.json), for all 40
subjects.

## Scope

Object subjects only. DreamBooth-Ext deliberately excludes human subjects:
personalization applied to people enables impersonation and non-consensual
imagery, and we judge that risk to outweigh the evaluation benefit. Please do
not extend this benchmark to human identities.
