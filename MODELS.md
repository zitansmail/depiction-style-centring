# Models and datasets

All models are frozen public checkpoints; nothing is trained. Revisions are the Hugging Face commits of each
repository; none of them changed after 2025-11-26, so they are the versions used for the runs of 2026-11.

| Role | Identifier | Revision |
|---|---|---|
| Descriptor | timm `vit_base_patch14_dinov2.lvd142m` | `4685c99dabffe5affac90bd99dbffd25801ae58d` |
| Descriptor | timm `vit_base_patch16_clip_224.openai` | `977e3dd0ec55ab8da155f2fbeb6b5f54948b6e3d` |
| Descriptor and depiction labeller (model and processor) | `google/siglip2-base-patch16-224` | `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2` |
| Second labeller (revision, Table 12) | `openai/clip-vit-base-patch16` | `57c216476eefef5ab752ec549e440a49ae4ae5f3` |
| Captioner for Caption-Matching (revision, Table 11) | `Salesforce/blip2-opt-2.7b` | `59a1ef6c1e5117b3f65523d1c6066825bcf315e3` |

| Collection | Source | Revision |
|---|---|---|
| PACS | `flwrlabs/pacs` | `394113073258ead631f617d2e13bb377c0715c4b` |
| Office-Home | `flwrlabs/office-home` | `d430d44779e929b335be368ab3456484e5de36bb` |
| DomainNet (test split; seven-class set: train + test) | `wltjr1007/DomainNet` | `ee20570ae7a29c51571e55a9a17983f7625295d6` |
| ImageNet-R | `koorye/ImageNet-Rendition` | `3f4f477344fc9de7a0bdf4bbcfba391eb729e551` |
| Caltech-101 (background class excluded) | `flwrlabs/caltech101` | `afb5a6ba4fe9311de42497984d33266bb86e2bb9` |
| Caltech-256 (clutter class excluded) | `ilee0022/Caltech-256` | `6adfe4dc6f57ba230aa1c23365dc1e1747b87295` |
| Corel-1K | Kaggle `ambarish/wangdataset` (folder `Images/`, class of image n = n // 100) | — |
| Corel-10K | Kaggle `michelwilson/corel10k` | — |

Depiction words, templates, minimum group size (20) and gate threshold (2/3): `dsc/method.py`.
Image selection: `dsc/data.py` (seeded; DomainNet: at most six images per class and depiction).
