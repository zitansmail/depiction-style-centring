# Depiction Style Centring (DSC)

Code of the paper *Depiction Style Centring: Training-Free Reduction of Depiction Bias in Frozen Vision Embeddings
for Image Retrieval* (S. Zitane, I. Zeroual, S. Agoujil).

Frozen foundation models (DINOv2, CLIP, SigLIP 2) retrieve images **of the same depiction** rather than of the same
category when a collection mixes photographs, sketches, clip art and paintings. DSC removes most of this bias
**without training and without labels**:

1. SigLIP 2 names the depiction of each image with a fixed list of 13 generic words (photo, sketch, clipart, ...);
2. each named group is centred on its own mean (groups under 20 images are merged);
3. a gate leaves the collection unchanged when one group holds 2/3 of it or more (single-depiction collections).

It works on the frozen embedding of **any** descriptor, costs one subtraction per image, and leaves search time
unchanged.

## Use it on your images

```python
from dsc import DSC, load_siglip, word_embeddings
model, proc = load_siglip()
d = DSC().fit(x_db, siglip_db, word_embeddings(model, proc))   # x_db: your descriptors, siglip_db: SigLIP 2 embeddings
z_db = d.transform(x_db)                                       # search with the cosine of z_db
z_q = d.transform_queries(x_q, siglip_q)                       # new queries
```

Whole folder: `python examples/search_folder.py --images my_folder/ --query my_folder/some_sketch.png`

## Install

```bash
pip install -r requirements.txt        # Python 3.10+
python -m pytest -q tests              # CPU tests: metrics against brute force, properties of DSC
```

Docker: `make build-cpu && make test-cpu` (any machine, including Apple Silicon) or `make build` (GPU image,
Linux x86-64 with an NVIDIA driver and nvidia-container-toolkit).

## Reproduce the paper

```bash
python scripts/reproduce.py all --cap 2    # quick check of the whole pipeline (numbers meaningless)
python scripts/reproduce.py all            # every table (GPU; downloads about 25 GB of public datasets)
# with Docker: make build && make reproduce
```

| Stage | Output (in `results/`) | Paper |
|---|---|---|
| `main` | `T1_flaw.csv`, `T2_main.csv`, `T3_no_cost.csv` | depiction bias, main results, single-depiction collections |
| `literature` | `T4_literature.csv`, `T4_per_task.csv` | comparison with published methods, their protocol |
| `ablations` | `T5_ablations.csv`, `T5_renditions.csv` | k-means groups, minimum group size, gate, ImageNet-R |
| `cost` | `T6_cost.csv` | timings |
| `typical` | `typical_queries.csv`, `typical_queries.png` | typical Office-Home queries |

Collections: PACS, Office-Home, DomainNet (test split, 6 images per class and depiction), ImageNet-R (mixed);
Corel-1K, Corel-10K, Caltech-101 (no background), Caltech-256 (no clutter) (single depiction). All are downloaded
automatically from public sources. Protocol: leave-one-out on the whole collection, cosine, per-class averaging.

## Results of the paper

The exact files used in the paper are in `results/paper/`. Extract (from [`results/paper/T2_main.csv`](results/paper/T2_main.csv)):

| Collection | Descriptor | mAP raw → DSC | cross-depiction mAP raw → DSC |
|---|---|---|---|
| PACS | DINOv2 | 64.62 → 78.83 | 44.08 → 69.92 |
| PACS | SigLIP 2 | 59.88 → 88.75 | 33.65 → 84.18 |
| PACS | Fusion | 66.75 → 87.84 | 43.59 → 82.39 |
| Office-Home | DINOv2 | 54.05 → 58.13 | 44.93 → 50.57 |
| Office-Home | SigLIP 2 | 44.32 → 66.07 | 29.88 → 56.77 |
| Office-Home | Fusion | 54.28 → 64.57 | 42.61 → 56.22 |
| DomainNet | DINOv2 | 18.37 → 22.41 | 14.51 → 18.74 |
| DomainNet | SigLIP 2 | 15.16 → 27.43 | 10.33 → 23.03 |
| DomainNet | Fusion | 19.59 → 27.55 | 14.68 → 23.06 |
| ImageNet-R | DINOv2 | 31.30 → 35.77 | 26.21 → 30.95 |
| ImageNet-R | SigLIP 2 | 26.55 → 42.68 | 18.69 → 35.45 |
| ImageNet-R | Fusion | 31.78 → 41.12 | 24.82 → 34.99 |

Published methods under their own protocol (from [`results/paper/T4_literature.csv`](results/paper/T4_literature.csv)):

| Method | Office-Home P@1 | DomainNet P@50 |
|---|---|---|
| ProtoOT (trained, ResNet-50) | 48.61 | 68.68 |
| Caption-Matching (CLIP ViT-H + BLIP-2) | 80.30 | 80.70 |
| SigLIP 2, frozen | 78.25 | 74.75 |
| **SigLIP 2 + DSC** | 84.88 | 84.17 |

## Notebooks and the revision experiments

`notebooks/DSC_Paper.ipynb` computes every table of the submitted paper (`results/paper/`).
`notebooks/DSC_Revision.ipynb` computes the experiments added in the first review round (`results/revision/`); it
reuses the paper notebook's loaders, descriptors and metrics, and checks its new metric code against brute-force
loops before running. Both run on a Colab T4: open the notebook in Colab, choose a T4 GPU, Run all. Each finished
step is cached (by default in the Drive folder `hymam_cbir_results/`), so an interrupted session resumes where it
stopped.

A few labels inside the files of `results/paper/` are in French (kept as written by the code that produced the
paper): `brut` = raw, `DSC (nous)` = DSC (ours), `centrage global` = global centring, `groupes aléatoires` = random
groups, `prompts de style (Chuang)` = style prompts, `CLAIR-Ω adapté` = adapted CLAIR-Ω, `oracle centrage` /
`oracle sous-espace` = centring / subspace oracle, `M2 sans S1` = DSC without the gate, `seul` = alone,
`méthode` = method, `entraînée` = trained (`oui` / `non` = yes / no), `autre style` = cross-depiction, `tâche` = task,
`seuil S1` / `S1 actif` = gate threshold / gate open, `étape` / `temps` / `unité` = step / time / unit,
`mot M2 principal` / `% dans ce mot` = main depiction word / share in this word. The files of `results/revision/`
are in English.

Open in Colab:
[DSC_Paper](https://colab.research.google.com/github/zitansmail/depiction-style-centring/blob/main/notebooks/DSC_Paper.ipynb) ·
[DSC_Revision](https://colab.research.google.com/github/zitansmail/depiction-style-centring/blob/main/notebooks/DSC_Revision.ipynb) ·
[colab_reproduce](https://colab.research.google.com/github/zitansmail/depiction-style-centring/blob/main/notebooks/colab_reproduce.ipynb)

### Where each table and figure of the revised paper comes from

| Paper | Content | File | Notebook |
|---|---|---|---|
| Table 1 | Requirements of the closest families of methods | (no data) | |
| Table 2 | Depiction bias of frozen descriptors, raw → DSC | [`results/paper/T1_flaw.csv`](results/paper/T1_flaw.csv) | [DSC_Paper](notebooks/DSC_Paper.ipynb) |
| Table 3 | Main results: mAP and cross-depiction mAP, controls, baselines, oracles | [`results/paper/T2_main.csv`](results/paper/T2_main.csv), [`T2_main_std.csv`](results/paper/T2_main_std.csv), [`clair_check.csv`](results/paper/clair_check.csv) | [DSC_Paper](notebooks/DSC_Paper.ipynb) |
| Table 4 | Same for CLIP | [`results/paper/T2_main.csv`](results/paper/T2_main.csv) (CLIP rows) | [DSC_Paper](notebooks/DSC_Paper.ipynb) |
| Table 5 | Paired uncertainty: bootstrap over classes, drops per class and query | [`results/revision/R2_uncertainty.csv`](results/revision/R2_uncertainty.csv), [`R2_per_depiction.csv`](results/revision/R2_per_depiction.csv) | [DSC_Revision](notebooks/DSC_Revision.ipynb) |
| Table 6 | Top of the ranking: P@10, P@50, cross-depiction P@10 and P@50 | [`results/revision/R1_toprank.csv`](results/revision/R1_toprank.csv) | [DSC_Revision](notebooks/DSC_Revision.ipynb) |
| Table 7 | Single-depiction collections (gate) | [`results/paper/T3_no_cost.csv`](results/paper/T3_no_cost.csv) | [DSC_Paper](notebooks/DSC_Paper.ipynb) |
| Table 8 | Gallery-only (inductive) run, 20% queries, 3 splits | [`results/revision/R1_inductive.csv`](results/revision/R1_inductive.csv) | [DSC_Revision](notebooks/DSC_Revision.ipynb) |
| Table 9 | Published methods under their own protocol (+ inductive variant) | [`results/paper/T4_literature.csv`](results/paper/T4_literature.csv), [`results/revision/R1_lit_inductive.csv`](results/revision/R1_lit_inductive.csv) | both |
| Table 10 | Per-task results with query and gallery counts | [`results/revision/R1_lit_tasks.csv`](results/revision/R1_lit_tasks.csv) | [DSC_Revision](notebooks/DSC_Revision.ipynb) |
| Table 11 | Caption-Matching on the mixed galleries (BLIP-2 captions, SigLIP 2) | [`results/revision/R2_caption_matching.csv`](results/revision/R2_caption_matching.csv), [`captions_*.json`](results/revision/) | [DSC_Revision](notebooks/DSC_Revision.ipynb) |
| Table 12 | Second labeller (CLIP ViT-B/16) and prompt wording | [`results/revision/R2_labeller.csv`](results/revision/R2_labeller.csv) | [DSC_Revision](notebooks/DSC_Revision.ipynb) |
| Table 13 | Gate on controlled gallery subsamples (660 subsamples × 3 descriptors) | [`results/revision/R2_gate_sweep.csv`](results/revision/R2_gate_sweep.csv) | [DSC_Revision](notebooks/DSC_Revision.ipynb) |
| Sections 3.1, 5.3 | Bias measures on common support, capture edge cases | [`results/revision/R1_gap_common.csv`](results/revision/R1_gap_common.csv) | [DSC_Revision](notebooks/DSC_Revision.ipynb) |
| Section 5.8 | Ablations: k-means groups (without and with the gate), minimum group size, gate threshold | [`results/paper/T5_ablations.csv`](results/paper/T5_ablations.csv), [`T5_m1_gate.csv`](results/paper/T5_m1_gate.csv), [`T5_s1.csv`](results/paper/T5_s1.csv) | [DSC_Paper](notebooks/DSC_Paper.ipynb) |
| Section 5.10 | Collection update: frozen vs refitted statistics | [`results/revision/R2_update.csv`](results/revision/R2_update.csv) | [DSC_Revision](notebooks/DSC_Revision.ipynb) |
| Section 4 | Cost of each step | [`results/paper/T6_cost.csv`](results/paper/T6_cost.csv) | [DSC_Paper](notebooks/DSC_Paper.ipynb) |
| Figure 1 | Overview of DSC | (diagram) | |
| Figure 2 | Two typical Office-Home queries | [`results/paper/typical_queries.csv`](results/paper/typical_queries.csv) | [DSC_Paper](notebooks/DSC_Paper.ipynb) |
| Figure 3 | ImageNet-R (held out): gain per rendition | [`results/paper/T5_renditions_DINOv2.csv`](results/paper/T5_renditions_DINOv2.csv), [`T5_renditions_Fusion3.csv`](results/paper/T5_renditions_Fusion3.csv) | [DSC_Paper](notebooks/DSC_Paper.ipynb) |

`scripts/reproduce.py` (above) recomputes the tables of the submitted paper as a command-line pipeline; the
notebooks are the code that produced the files in `results/`.

Exact image lists and per-query results (`DSC_Revision`, step E10): [`results/revision/lists/`](results/revision/lists/) holds, for every collection, the evaluated images in the order of the descriptors (`images_<collection>.csv`: Hugging Face row or file, original file name when stored, class, depiction; the literature tasks are the depiction pairs of `images_officehome.csv` and `images_domainnet7.csv`), the per-query AP, cross- and within-depiction AP and P@10, raw and with DSC, for the four descriptors (`per_query_<collection>.csv.gz`), and their per-class means ([`per_class.csv`](results/revision/lists/per_class.csv)), whose averages give back the mAP of Tables 3 and 7.

Precision under the literature protocol (`pair_precision` in both notebooks): for a task with queries Q and relevant
gallery images R(q), P@k = 100 · Σ_q |top-k(q) ∩ R(q)| / Σ_q min(k, |R(q)|). Model, processor and dataset revisions:
`MODELS.md`.

## Run on Colab

Open `notebooks/colab_reproduce.ipynb` in Colab (T4 GPU): tests, quick check, full reproduction, comparison with
`results/paper/`.

## Datasets

All collections are public and downloaded automatically (no account needed). This repository contains no image.

| Collection | Source used by the code | Original reference |
|---|---|---|
| PACS | Hugging Face `flwrlabs/pacs` | Li et al., ICCV 2017 |
| Office-Home | Hugging Face `flwrlabs/office-home` | Venkateswara et al., CVPR 2017 |
| DomainNet | Hugging Face `wltjr1007/DomainNet` (test split, 6 images per class and depiction) | Peng et al., ICCV 2019 |
| ImageNet-R | Hugging Face `koorye/ImageNet-Rendition` | Hendrycks et al., ICCV 2021 |
| Corel-1K | Kaggle `ambarish/wangdataset` (Wang's 1,000 test images, `0.jpg` … `999.jpg`) | Wang et al., TPAMI 2001 |
| Corel-10K | Kaggle `michelwilson/corel10k` | Liu and Yang, Pattern Recognition 2013 |
| Caltech-101 | Hugging Face `flwrlabs/caltech101` (no background class) | Fei-Fei et al., CVPRW 2004 |
| Caltech-256 | Hugging Face `ilee0022/Caltech-256` (no clutter class) | Griffin et al., 2007 |

The images keep the licences and copyrights of their owners; several web-collected images (for example PACS
cartoons) carry stock-photo watermarks. Use them for research only and do not redistribute them.

## Citation

See `CITATION.cff`. Paper: S. Zitane, I. Zeroual, S. Agoujil, *Depiction Style Centring: Training-Free Reduction
of Depiction Bias in Frozen Vision Embeddings for Image Retrieval* (submitted).

## Licence

Code: MIT (see `LICENSE`). The datasets keep their own licences.
