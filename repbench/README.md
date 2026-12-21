# 360RepBench

The suite implements all 14 tracks. Track 10 requires separately supplied local data. Each command uses a frozen encoder. The three released ViT-L/16 encoders support all the tracks below.

| ID | Task | CLI option | Metrics |
|---|---|---|---|
| 1 | Semantic segmentation and bounded rotations | `--task segmentation --rotate` | Upright and rotated mIoU, relative drop |
| 2 | Depth | `--task depth` | δ₁, δ₂, δ₃, RMSE, MAE, AbsRel |
| 3 | Surface normals | `--task normal` | Mean, median and RMS angular error, accuracy below 11.25°, 22.5° and 30° |
| 4 | Room classification | `--task scene` | Top-1 |
| 5 | Deraining | `--task rain` | WS-PSNR, WS-SSIM, PSNR, SSIM |
| 6 | Dehazing | `--task fog` | Same as 5 |
| 7 | Camera denoising | `--task mixed_noise` | Same as 5 |
| 8 | Panoramic detection | `--task instances` | Circular Box AP, AP50, AP75 |
| 9 | Instance segmentation | `--task instances` | Mask AP, AP50, AP75 |
| 10 | 2D human pose with ground-truth boxes | `--task pose` | PCK@0.05 and PCK@0.10 |
| 11 | Polar semantic retention | `--task spherical` | Polar mIoU |
| 12 | Dense direction matching | `--task spherical` | Area-weighted median angular error |
| 13 | Heading recovery | `--task spherical` | Mean circular error, 90° view |
| 14 | Cross-camera room retrieval | `--task spherical` | Recall@1 |

## Protocol

- Tracks 1–4 train linear heads for eight epochs using AdamW, constant LR 0.001, weight decay 0.01 and seed 42. The final head is tested on Area 5. Room classification uses batch 16 and the other heads use batch 8.
- Tracks 5–7 train separate feature-only decoders on DINOv3-L layers 6, 12, 18 and 24. Each uses eight epochs, batch 16 and cosine decay from 0.0003 to 0.00003. The input and restored measurements use the same clean target. SSIM uses luminance. Allow about 28 GB for the RGB cache and 38 GB for the feature cache per task. The feature cache uses host memory if less than 55 GB of GPU memory is free, so such runs need at least 66 GB of host RAM in addition to the model.
- Tracks 8–9 share a periodic ViTDet Mask R-CNN head. Training runs for 40 epochs on one GPU, accumulating eight images per step. The 250-step warmup leads to a peak LR of 0.0001, with decays after steps 3,750 and 4,500. Validation runs every five epochs. The earliest head with maximum validation Mask AP is used for both test metrics. All three splits keep their cached token grids in host memory: about 13 GB for the 1,413 panoramas.
- Track 10 uses the [local pose inputs](../datasets/README.md#omniegopose-v5-indoor). Move the seam outside the person, pool the 32 × 64 feature grid to 4 × 4 inside the reference box and fit one centered ridge regressor per joint (α = 1). PCK uses the longer side of the box in pixels. The output reports fractions.
- Tracks 11–14 share 373 Area 5 panoramas. The spherical command fits the track 1 head for polar segmentation. The other three probes use only frozen features. The retrieval score uses 369 queries with at least one other view of the room.

## Output

Use a separate output directory per checkpoint. The full run writes `all.json` and the individual reports. Tracks 11–14 appear under `segmentation.metrics` in the full report. Tracks 8 and 9 appear under `instances.bbox` and `instances.segm`. Segmentation, room Top-1 and depth accuracies are fractions. Polar mIoU, Recall@1, normal accuracies and AP use a 0–100 scale. Angular errors are in degrees.
