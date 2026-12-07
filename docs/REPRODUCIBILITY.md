# Reproducing EMVSNet

This note documents the public code release of EMVSNet (Grannemann and Mehltretter, [ISPRS Annals, 2026](https://isprs-annals.copernicus.org/articles/XI-2-2026/259/2026/)). It states the training configuration, the dataset layout and splits, and the commands that reproduce the numbers obtained from the released checkpoints.

## Released checkpoints

The weights distributed with this repository are on Hugging Face:

- [`best_model_64.ckpt`](https://huggingface.co/BuTTerK3ks/EMVSNet/resolve/main/best_model_64.ckpt)
- [`best_model_128.ckpt`](https://huggingface.co/BuTTerK3ks/EMVSNet/resolve/main/best_model_128.ckpt)

These are not the checkpoints used in the paper. The commands below report the metrics these files return.

The reference values are stored with the evaluation settings on every row:

- `docs/metrics/table1_depth.csv`
- `docs/metrics/table2_uncertainty.csv`
- `docs/metrics/figure3_samples.csv`

## Training configuration

| Setting | Value |
| --- | --- |
| Input views | 5 (`--view_num 5`) |
| Loss | Amini Student-t, `--evidential_method der`, `--weight_reg 0.1` |
| Optimizer | Adam, learning rate `1e-3`, cosine annealing to `2e-6` |
| 128 depth planes | `--interval_scale 1.59` (`128 × 1.59 = 203.52`) |
| 64 depth planes | `--interval_scale 3.18` (`64 × 3.18 = 203.52`) |
| Depth range | 425–935 mm, from Yao `depth_min = 425` and interval `2.5` |
| DTU light | 3 |
| Image scale | `0.25` (feature resolution 128×160 at a 512×640 limit) |

`scripts/train_dtu.sh` trains the 128-plane model. `scripts/train_dtu_ddp.sh` trains the 64-plane model. Both pass 5 views, the Amini loss, and `--weight_reg 0.1`. Validation in `train.py` also uses 5 views. Light 3 is the default for validation and test, and it is the light used for the 50 DTU samples in `lists/ood/dtu_test_50.txt` (`rect_{view+1:03d}_3_r5000.png`).

The measurements in `docs/metrics/` evaluate these 5-view checkpoints with `--view_num 7` at test time. That is the test setting of those commands, not the training setting.

The one-epoch command in the README exercises this configuration. It does not train the released checkpoints.

## DTU splits

`lists/dtu_emvs/` is the split used for the paper. Every scene in this split has per-view depth maps. The files in that directory are the lists used by the scripts. Scene numbers below are in ascending order.

| Split | Scenes | Scene numbers |
| --- | ---: | --- |
| Training | 72 | 2, 6–8, 14, 16, 19–20, 22, 30–31, 36, 39, 41–42, 44–47, 51–53, 55, 57–58, 60–61, 63–65, 68–72, 74, 76, 84–85, 87–101, 103–105, 107–109, 112–113, 115–116, 119, 121–122, 124–128 |
| Validation | 13 | 3, 5, 17, 21, 28, 35, 37–38, 40, 43, 56, 59, 66 |
| Test | 12 | 18, 50, 67, 82–83, 86, 102, 106, 111, 117, 120, 123 |

`lists/dtu_original/` is the Yao MVSNet split: 79 training scenes, 18 validation scenes, and the official 22-scan test set. The 97 scenes in `lists/dtu_emvs/` are that training list together with that validation list. The official test set is outside the paper split, because those scenes are absent from the Yao training depth-map tree used here.

| Yao split | Scenes | Scene numbers |
| --- | ---: | --- |
| Official test | 22 | 1, 4, 9–13, 15, 23–24, 29, 32–34, 48–49, 62, 75, 77, 110, 114, 118 |

## Tanks and Temples lists

Scene names are listed under `lists/tnt/`. `scripts/eval_tnt.sh` runs `eval.py` twice:

- `lists/tnt/tp_list_int_1024.txt`: Panther, Lighthouse, M60, at `max_h=544` and `max_w=1024`
- `lists/tnt/tp_list_int_960.txt`: Family, Francis, Horse, Playground, Train, at `max_h=544` and `max_w=960`

`lists/tnt/tp_list_int.txt` is the union of those two files. `lists/tnt/tp_list_adv.txt` is the advanced set: Temple, Auditorium, Ballroom, Courtroom, Museum, Palace, and Temple again. `lists/tnt/lighthouse_train_m60.txt` is Lighthouse, Train, and M60.

Reference and source views are taken from each scene’s `pair.txt`. For a reference view, `datasets/data_eval_transform_padding.py` keeps that reference and selects source views from both ends of the source list.

## Dataset preparation

This repository does not construct the datasets. `datasets/preprocess.py` resizes and center-crops images and cameras when a sample is loaded.

DTU training and the depth evaluation use the Yao preprocessing also used by AA-RMVSNet. Set `--trainpath` to that directory:

- `Cameras/pair.txt`
- `Cameras/train/{view:08d}_cam.txt`
- `Rectified/{scan}_train/rect_{view+1:03d}_{light}_r5000.png` (image indices are 1-based; pair-file indices are 0-based)
- `Depths/{scan}_train/depth_map_{view:04d}.pfm`

Tanks and Temples evaluation uses the AA-RMVSNet intermediate layout:

- `{scan}/pair.txt`
- `{scan}/images/{view:08d}.jpg`
- `{scan}/cams/{view:08d}_cam.txt`

This repository does not include a COLMAP conversion script. Prepare Tanks and Temples as for AA-RMVSNet, then set `TP_TESTING` in `env.sh` to that root. The loader fixes `depth_end` at 935 and shifts the principal point by 4 pixels.

## Out-of-distribution samples

The out-of-distribution ranking uses 50 DTU test samples and 50 Tanks and Temples samples. The rows are fixed in:

- `lists/ood/dtu_test_50.txt`, drawn from eleven of the twelve test scenes. `scan120` is not included.
- `lists/ood/tnt_50.txt`: Lighthouse (16), M60 (15), and Train (19).

Train belongs to the 960-wide list. Lighthouse and M60 belong to the 1024-wide list. Panther is not in this draw. The drawing seed was not retained; these two files are the sample record.

A DTU row is the scan and the 0-based reference view (`depth_map_{view:04d}.pfm`). A Tanks and Temples row is the scene and the reference frame (`images/{frame:08d}.jpg`). Source views still come from `pair.txt`.

## Evaluating the released checkpoints

`scikit-learn` is required for Table 2 and is listed in `requirements.txt`.

```bash
conda activate emvsnet
export TRAINPATH=/path/to/mvs_training/dtu
export TP_TESTING=/path/to/tanksandtemples
mkdir -p checkpoints
curl -L -o checkpoints/best_model_64.ckpt \
  https://huggingface.co/BuTTerK3ks/EMVSNet/resolve/main/best_model_64.ckpt
curl -L -o checkpoints/best_model_128.ckpt \
  https://huggingface.co/BuTTerK3ks/EMVSNet/resolve/main/best_model_128.ckpt
```

Run the commands from the repository root. Shared DTU settings are light 3, `--both False`, `image_scale 0.25`, `max_h 512`, `max_w 640`, and `inverse_depth False`. Each reference view is used once, so `lists/dtu_emvs/test.txt` contains 588 views. The test commands pass `--view_num 7`. The checkpoints were trained with 5 views.

Use `--numdepth 64 --interval_scale 3.18` with `best_model_64.ckpt`. Use `--numdepth 128 --interval_scale 1.59` with `best_model_128.ckpt`. The 128-plane interval is required for the 425–935 mm depth range.

### Depth

`scripts/run_eval_test_depth.sh` is the 64-plane command. Depth error is the probability-volume regression in `eval_test_depth.py`.

```bash
python eval_test_depth.py \
  --dataset=dtu_yao \
  --trainpath="$TRAINPATH" \
  --testlist=lists/dtu_emvs/test.txt \
  --batch_size=1 \
  --inverse_depth=False \
  --origin_size=False \
  --max_h=512 \
  --max_w=640 \
  --image_scale=0.25 \
  --light_idx=3 \
  --view_num=7 \
  --numdepth=64 \
  --interval_scale=3.18 \
  --loadckpt=./checkpoints/best_model_64.ckpt \
  --both=False \
  --outdir=./test_eval_results \
  --evidential_method=der
```

For `best_model_128.ckpt`, set `--numdepth=128`, `--interval_scale=1.59`, and `--loadckpt`.

| Checkpoint | MAE | >2 mm | >4 mm | >8 mm | >16 mm | >32 mm | Time per sample |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `best_model_128.ckpt` | 5.161 mm | 19.18% | 9.82% | 5.83% | 4.03% | 2.93% | 0.558 s |
| `best_model_64.ckpt` | 5.464 mm | 22.81% | 11.69% | 6.72% | 4.37% | 3.08% | 0.298 s |

The test used the Amini loss (`der`), 7 views, and light 3.

### Uncertainty

F1 and accuracy use a threshold selected to maximize F1 on `lists/dtu_emvs/val.txt`, then applied to the test split. Combined uncertainty is the square root of the sum of the aleatoric and epistemic variances. The script reports a ROC on all test pixels and the mean ROC within each image. Error maps use the evidential mean. The depth metrics above use the probability-volume regression. Values below are percent. Full precision is in `docs/metrics/table2_uncertainty.csv`. Epistemic and combined uncertainty give the same scores.

```bash
python evaluation/evaluate_uncertainty.py \
  --dataset=dtu_yao \
  --trainpath="$TRAINPATH" \
  --vallist=lists/dtu_emvs/val.txt \
  --testlist=lists/dtu_emvs/test.txt \
  --batch_size=1 \
  --inverse_depth=False \
  --origin_size=False \
  --max_h=512 \
  --max_w=640 \
  --image_scale=0.25 \
  --light_idx=3 \
  --view_num=7 \
  --numdepth=64 \
  --interval_scale=3.18 \
  --loadckpt=./checkpoints/best_model_64.ckpt \
  --both=False \
  --error_thresholds 2 4 8 \
  --outdir=./evaluation/results/table2_64 \
  --evidential_method=der
```

For `best_model_128.ckpt`, set `--numdepth=128`, `--interval_scale=1.59`, `--loadckpt`, and the output directory.

| Checkpoint | Threshold | Uncertainty | ROC | Within-image ROC | F1 | Accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| 64-plane | 2 mm | aleatoric | 69.76 | 68.48 | 45.01 | 72.29 |
| 64-plane | 2 mm | epistemic | 89.42 | 88.00 | 66.86 | 83.90 |
| 64-plane | 2 mm | combined | 89.42 | 88.00 | 66.86 | 83.90 |
| 64-plane | 4 mm | aleatoric | 79.70 | 79.27 | 50.21 | 89.29 |
| 64-plane | 4 mm | epistemic | 93.08 | 92.46 | 64.05 | 91.20 |
| 64-plane | 4 mm | combined | 93.08 | 92.46 | 64.05 | 91.20 |
| 64-plane | 8 mm | aleatoric | 84.22 | 84.73 | 52.50 | 94.11 |
| 64-plane | 8 mm | epistemic | 93.20 | 92.86 | 59.19 | 94.42 |
| 64-plane | 8 mm | combined | 93.20 | 92.86 | 59.19 | 94.42 |
| 128-plane | 2 mm | aleatoric | 86.88 | 85.69 | 59.59 | 81.93 |
| 128-plane | 2 mm | epistemic | 91.08 | 89.75 | 66.04 | 85.99 |
| 128-plane | 2 mm | combined | 91.08 | 89.75 | 66.04 | 85.99 |
| 128-plane | 4 mm | aleatoric | 90.10 | 89.34 | 52.85 | 88.42 |
| 128-plane | 4 mm | epistemic | 93.76 | 93.01 | 63.08 | 92.22 |
| 128-plane | 4 mm | combined | 93.76 | 93.01 | 63.08 | 92.22 |
| 128-plane | 8 mm | aleatoric | 90.61 | 90.08 | 46.05 | 91.75 |
| 128-plane | 8 mm | epistemic | 93.71 | 93.16 | 59.23 | 94.95 |
| 128-plane | 8 mm | combined | 93.71 | 93.16 | 59.23 | 94.95 |

### Out-of-distribution ranking

The figure ranks the mean epistemic uncertainty of the 100 samples in `lists/ood/`. Supplying those lists skips the random training subset and evaluates each DTU view once. Tanks and Temples inputs are fixed in the script at `max_h 544`, `max_w 1024`, `inverse_depth True`, and `interval_scale 1.0`. The depth count and the DTU interval are taken from the arguments and must match the checkpoint.

```bash
python evaluation/visualize_uncertainty_distribution.py \
  --trainpath "$TRAINPATH" \
  --tntpath "$TP_TESTING" \
  --dtu_test_list lists/dtu_emvs/test.txt \
  --tnt_list lists/tnt/lighthouse_train_m60.txt \
  --dtu_sample_list lists/ood/dtu_test_50.txt \
  --tnt_sample_list lists/ood/tnt_50.txt \
  --loadckpt ./checkpoints/best_model_64.ckpt \
  --view_num 7 \
  --numdepth 64 \
  --interval_scale 3.18 \
  --max_h 512 \
  --max_w 640 \
  --image_scale 0.25 \
  --light_idx 3 \
  --inverse_depth False \
  --uncertainty_type epistemic \
  --evidential_method der \
  --outdir ./evaluation/results/figure3_64
```

For `best_model_128.ckpt`, set `--numdepth 128`, `--interval_scale 1.59`, `--loadckpt`, and the output directory. Rank, half, scene, view or frame, and mean epistemic uncertainty for every sample are in `docs/metrics/figure3_samples.csv`.

- `best_model_64.ckpt`: the lower half contains 49 DTU samples and 1 Tanks and Temples frame (Train 160). The upper half contains 1 DTU view (`scan86`, view 29) and 49 Tanks and Temples frames.
- `best_model_128.ckpt`: the lower half contains 47 DTU samples and 3 Tanks and Temples frames (Train 160, M60 309, M60 201). The upper half contains 3 DTU views (`scan86` view 29, `scan102` view 18, `scan86` view 5) and 47 Tanks and Temples frames.

## Further evaluation scripts

The following scripts export depth maps. The tables in this note were not produced by them.

- DTU depth maps: `scripts/eval_dtu.sh`, `scripts/eval_dtu_ddp.sh`, and `eval.py`. `scripts/eval_dtu.sh` reads the depth folder written by `eval.py`.
- An alternative uncertainty-threshold entry point, at a 600×800 limit: `scripts/run_eval_uncertainty_thresholds.sh`.
- Tanks and Temples depth maps: `scripts/eval_tnt.sh`.
