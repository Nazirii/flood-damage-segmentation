# Flood damage segmentation from aerial photos

Labels every pixel of an aerial photo taken after a flood with one of 10 classes, so flooded buildings and roads can be told apart from dry ones.

**Competition:** Dolanan Data, NEXUS 2026

**Result:** Finalist

**Team:** Adib, Radistha and Andi, Universitas Gadjah Mada. We did the work together.

![An aerial photo of a flooded neighbourhood next to the same photo with every class marked](docs/images/banner.jpg)

<sub>One validation photo and its annotation. Photo and labels: [FloodNet](https://github.com/BinaLab/FloodNet-Supervised_v1.0), [CDLA-Permissive 1.0](https://cdla.io/permissive-1-0/).</sub>

## Problem

After a flood, responders need to know which buildings and roads are under water. Marking this by hand on aerial photos is slow.

The hard part is class imbalance. Across the 1,445 training masks:

| Class | Share of pixels |
|---|---|
| Grass | 56.4% |
| Tree | 17.5% |
| Water | 10.9% |
| Road flooded | 2.8% |
| Building flooded | 1.6% |
| Pool | 0.20% |
| Vehicle | 0.18% |

## How it works

```mermaid
flowchart LR
    A[Aerial photo 640x480] --> B[Pad to square and resize to 512x512]
    B --> C[Augmentation]
    C --> D[DeepLabV3+]
    D --> E[10-class map]
    E --> F[Run-length encoded submission]
```

| Challenge | What we did |
|---|---|
| Rare classes | Sampled images that contain them more often, and weighted vehicle and pool 12x in the loss (grass 0.2x) |
| Optimising for IoU | Weighted cross-entropy and Dice first, then fine-tuning with Lovasz-Softmax |
| Varied lighting and weather | Flips, rotations, colour changes, and synthetic fog, rain and shadow |
| Keeping the aspect ratio | Reflection padding before resizing |
| Comparing models | DeepLabV3+ with ResNet-101 and MiT-B3, PSPNet with ResNet-101 |
| Combining models | Weighted probabilities, best model per class, and class override |

## Results

mIoU is the average overlap between prediction and truth over the 10 classes (higher is better). The validation set has 450 photos.

| Model | Validation mIoU |
|---|---|
| DeepLabV3+ (MiT-B3) | **0.637** |
| DeepLabV3+ (ResNet-101) | 0.618 |
| DeepLabV3+ and PSPNet, weighted 0.7 / 0.3 | 0.618 |

The weighted ensemble did not improve on DeepLabV3+ alone, because PSPNet was much weaker (0.448 on its own validation split, so not directly comparable).

Per class, DeepLabV3+ (ResNet-101):

| Grass | Road, dry | Building, dry | Tree | Pool | Building flooded | Water | Vehicle | Road flooded | Background |
|---|---|---|---|---|---|---|---|---|---|
| 0.80 | 0.78 | 0.75 | 0.74 | 0.64 | 0.57 | 0.55 | 0.54 | 0.46 | 0.35 |

## Notebooks

| Notebook | Content |
|---|---|
| [01_eda_and_copy_paste](notebooks/01_eda_and_copy_paste.ipynb) | Class balance and copy-paste augmentation for rare objects (preliminary round) |
| [02_deeplabv3plus_resnet101](notebooks/02_deeplabv3plus_resnet101.ipynb) | Training, evaluation and submission |
| [03_deeplabv3plus_mit_b3](notebooks/03_deeplabv3plus_mit_b3.ipynb) | The same pipeline with a transformer encoder |
| [04_pspnet_resnet101](notebooks/04_pspnet_resnet101.ipynb) | Second model, split stratified by rare classes |
| [05_ensemble](notebooks/05_ensemble.ipynb) | Three ways to combine the models |

## Tech stack

PyTorch, segmentation-models-pytorch, Albumentations, OpenCV, NumPy, pandas.

## Run locally

The competition dataset is not included. Put it in `data/` with `train/`, `validation/` and `test/` folders (`img/` and `masks/` inside). Model files are written to `runs/`. A GPU is needed.

```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```

## Limitations

- The notebooks were not re-run after tidying. Scores come from the original training logs.
- Flooded roads (0.46) and background (0.35) are still weak.
- Scores are on the validation set; we did not keep a record of the leaderboard score.
- The MiT-B3 run stopped after its first training phase.
