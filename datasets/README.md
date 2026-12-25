# Data preparation

Run commands from the repository root. Use local copies of the source datasets. The scripts read the images in place.

## Pano85K

[85k.tsv](85k.tsv) fixes the selected images and their order before the training shuffle. Each row contains a relative source path and the SHA-256 of the original image bytes. The four directories below can be symlinks under `data/raw/`.

| Source | Count | Example path under the data root |
|---|---:|---|
| [Holo360D](https://huggingface.co/datasets/ouou123/Holo360D) training RGB | 35,437 | `Holo360D/Indoor_017/rgb/1753496346.541645.jpg` |
| [PanoDecouple SUN360](https://huggingface.co/datasets/zhengli1013/Pano_data) | 24,632 | `SUN360/train/018008.jpg` |
| [Structured3D](https://structured3d-dataset.org/) | 18,000 | `Structured3D/scene_02515/2D_rendering/225/panorama/full/rgb_rawlight.png` |
| [Matterport3D panoramas](https://researchdata.bath.ac.uk/1126/) | 6,931 | `matterport3d/vyrNrziPKCB/86eba2e0b139463d9dc419ea6b71af87_rgb.png` |

The TSV paths also support a layout with SUN360 files grouped by the first three digits and Structured3D rooms directly under each scene. Use the original Matterport3D RGB panoramas. Keep the top-level name `Holo360D` so that the loader reproduces the quality-95 JPEG student view. The high-resolution teacher reads the original image.

```bash
python datasets/prepare_85k.py --data-root data/raw --output data/train85k.txt
```

The command checks the inventory and all source hashes before writing the manifest. Use `--skip-hash` for a paths-only check. Paths are relative to the manifest when possible. On Windows, images on another drive or UNC share use absolute paths. Regenerate the manifest if those locations change. Keep all 85,000 rows in place. With seed 42 the training loader permutes them and uses the first 84,992 images in 2,656 updates.

## Stanford2D3D

Follow the [Stanford2D3D release](https://github.com/alexsax/2D-3D-Semantics) to obtain the panoramas, camera metadata and the instance ID lookup `semantic_labels.json`. Preserve the original directory layout under `data/stanford/area_*/pano/` including `rgb`, `semantic`, `depth`, `normal` and `pose`. Keep both `area_5a` and `area_5b`. Set up SphereUFormer as in the [evaluation instructions](../README.md#frozen-evaluation).

```bash
python datasets/prepare_eval.py --data data/stanford \
    --labels data/stanford/semantic_labels.json --output data/prepared
```

The default command builds yaw-aligned normal targets and seven-class instance annotations. Use `--task normal` or `--task instances` to build only one. The other Stanford probes read the original files. The script verifies the split file checksums and expects 46,706 / 1,840 / 10,733 instances across 1,000 / 40 / 373 train, validation and test images.

## PanoEnhance-10K

Download [PanoEnhance-10K](https://huggingface.co/datasets/Sofilyzia/PanoEnhance-10K) and extract the archives.

```bash
hf download Sofilyzia/PanoEnhance-10K --repo-type dataset --local-dir data/panoenhance
(
  cd data/panoenhance && sha256sum -c SHA256SUMS || exit 1
  for archive in archives/*.zip; do unzip -q "$archive" || exit 1; done
)
```

Keep the extracted release in `data/panoenhance/` with `train.jsonl`, `val.jsonl`, `test.jsonl` and the directories `clean`, `rain`, `fog` and `mixed_noise`. Preserve the relative paths recorded in each JSON line.

```bash
python datasets/prepare_eval.py --task weather --data data/panoenhance
```

This checks 8,000 / 1,000 / 1,000 distinct records and the four files for each. The restoration probes use training and test pairs only.

## OmniEgoPose V5 indoor

Track 10 uses two local directories supplied by the evaluator.

- `--pose-data` contains `dataset.json` and `sequences/<id>/` with `conversion.json`, `source_smplx.npz`, `rgb/`, `source_lens/` and `segmentation/`.
- `--pose-source` contains the corresponding `sequences/<id>/scene.json` files.

The probe uses seed 42 to choose 26 distinct scenes, with four frames per scene. It projects the joints and constructs the 64/16/24 split in memory. Only aggregate metrics are saved.

```bash
python evaluate.py --config configs/dino_p.yaml --checkpoint weights/360-jepa-p-dinov3-l.pth \
    --task pose --pose-data data/pose/erp --pose-source data/pose/source --output outputs/dino_p/pose
```

For all 14 tracks, append the same two path arguments to the `--task all` command.
