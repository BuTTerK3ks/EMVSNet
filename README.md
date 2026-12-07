# EMVSNet

Code release of EMVSNet: Evidential Multi-View Stereo Reconstruction for Sampling-free Depth and Uncertainty Estimation.

---

> **News:** [EMVSNet](https://isprs-annals.copernicus.org/articles/XI-2-2026/259/2026/) has been presented at the ISPRS 2026 Toronto Congress.

---

<img src="doc/EMVSNetFlow.png" width="1200">

Training, the dataset splits, and evaluation of the released checkpoints are described in [Reproducing EMVSNet](docs/REPRODUCIBILITY.md).

## Installation

```bash
conda create -n emvsnet python=3.9 -y
conda activate emvsnet
pip install --upgrade pip
pip install -r requirements.txt
```

## Data

DTU training uses the Yao preprocessing also used by AA-RMVSNet. The directory contains `Cameras/`, `Rectified/`, and `Depths/`.

```bash
export TRAINPATH=/path/to/mvs_training/dtu
```

Paths used by the shell scripts can be set in `env.sh`.

## Checkpoints

Released weights are available from [Hugging Face](https://huggingface.co/BuTTerK3ks/EMVSNet): `best_model_64.ckpt` and `best_model_128.ckpt`. These are not the checkpoints used in the paper. The metrics obtained from them are reported in the reproducibility note.

## Training

The command below runs one epoch with the training configuration in the reproducibility note. It does not reproduce the released checkpoints.

```bash
python train.py \
  --dataset dtu_yao \
  --trainpath "$TRAINPATH" \
  --trainlist lists/dtu_emvs/train.txt \
  --vallist lists/dtu_emvs/val.txt \
  --testlist lists/dtu_emvs/test.txt \
  --batch_size 1 \
  --epochs 1 \
  --view_num 5 \
  --numdepth 128 \
  --interval_scale 1.59 \
  --image_scale 0.25 \
  --lr 0.001 \
  --optimizer adam \
  --evidential_method der \
  --weight_reg 0.1 \
  --logdir ./checkpoints/quickstart
```

Full training is started with `scripts/train_dtu.sh` on one GPU and `scripts/train_dtu_ddp.sh` on multiple GPUs.

## Inference

The following command writes depth and uncertainty maps. The protocol used to obtain the reported metrics is given in the reproducibility note.

```bash
python eval.py \
  --dataset data_eval_transform \
  --testpath "$TRAINPATH" \
  --testlist lists/dtu_emvs/test.txt \
  --batch_size 1 \
  --numdepth 256 \
  --interval_scale 1.0 \
  --image_scale 1.0 \
  --view_num 5 \
  --loadckpt /path/to/model.ckpt \
  --outdir ./outputs_dtu \
  --evidential_method der
```

DTU and Tanks and Temples export scripts are `scripts/eval_dtu.sh` and `scripts/eval_tnt.sh`.

## Citation

```bibtex
@inproceedings{grannemann2026emvsnet,
  title={EMVSNet: Evidential Multi-View Stereo Reconstruction for Sampling-free Depth and Uncertainty Estimation},
  author={Grannemann, Christian and Mehltretter, Max},
  journal={ISPRS Annals of the Photogrammetry, Remote Sensing and Spatial Information Sciences},
  volume={11},
  pages={259--267},
  year={2026},
  publisher={Copernicus GmbH}
}
```

## Acknowledgements

This repository builds on [AA-RMVSNet](https://github.com/qt-zhu/aa-rmvsnet). The evidential uncertainty formulation is informed by [ELFNet](https://github.com/jimmy19991222/ELFNet).

## License

Released under the MIT License. See `LICENSE`.
