# RHNet

RHNet is a low-light image enhancement network built on the BasicSR/Retinexformer training framework. The released code contains the RHNet architecture, training configurations, evaluation scripts, and pretrained weights for LOL-v1 and LOL-v2.

## Highlights

- Retinex-Haar low-light enhancement architecture: `RetinexHaarI0_RetinexOnly`
- Raw-gain supervision with Charbonnier and SSIM losses
- BasicSR-compatible training, validation, checkpointing, and metric evaluation
- Ready-to-use configs for LOL-v1, LOL-v2-real, LOL-v2-synthetic, SDSD-indoor, and SDSD-outdoor

## Repository Structure

```text
RHNet/
  basicsr/                  # BasicSR-based framework, models, losses, metrics
    models/archs/RGH_arch.py # RHNet architecture
    models/fdretinex_model.py
  Options/                  # Training and testing YAML configs
  Enhancement/              # Test and evaluation scripts
  pretrain/                 # Released pretrained checkpoints
```

## Installation

The project follows the Retinexformer/BasicSR environment. A tested setup is:

```bash
conda create -n rhnet python=3.7
conda activate rhnet
conda install pytorch=1.11 torchvision cudatoolkit=11.3 -c pytorch
pip install matplotlib scikit-learn scikit-image opencv-python yacs joblib natsort h5py tqdm tensorboard einops gdown addict future lmdb numpy pyyaml requests scipy yapf lpips
python setup.py develop --no_cuda_ext
```

## Data Preparation

Place datasets under `data/` using the paired low-light/normal-light layout expected by the configs:

```text
data/
  LOLv1/
    Train/input/
    Train/target/
    Test/input/
    Test/target/
  LOLv2/
    Real_captured/
      Train/Low/
      Train/Normal/
      Test/Low/
      Test/Normal/
    Synthetic/
      Train/Low/
      Train/Normal/
      Test/Low/
      Test/Normal/
```

If your dataset folder names differ, update `dataroot_lq` and `dataroot_gt` in the corresponding YAML file under `Options/`.

## Training

Train on LOL-v1:

```bash
python basicsr/train.py --opt Options/Exp4_5_Haar_RetinexI0_RetinexOnly_L3_LOL_v1.yml
```

Train on LOL-v2-real:

```bash
python basicsr/train.py --opt Options/Exp4_5_Haar_RetinexI0_RetinexOnly_L3_LOL_v2_real.yml
```

Train on LOL-v2-synthetic:

```bash
python basicsr/train.py --opt Options/Exp4_5_Haar_RetinexI0_RetinexOnly_L3_LOL_v2_synthetic.yml
```

## Evaluation

Example evaluation on LOL-v1:

```bash
python Enhancement/test_from_dataset.py \
  --opt Options/Exp4_5_Haar_RetinexI0_RetinexOnly_L3_LOL_v1.yml \
  --weights pretrain/v1_24.28_111000.pth \
  --dataset LOLv1
```

Example evaluation on LOL-v2-real:

```bash
python Enhancement/test_from_dataset.py \
  --opt Options/Exp4_5_Haar_RetinexI0_RetinexOnly_L3_LOL_v2_real.yml \
  --weights pretrain/v2-real.pth \
  --dataset LOLv2_real
```

Example evaluation on LOL-v2-synthetic:

```bash
python Enhancement/test_from_dataset.py \
  --opt Options/Exp4_5_Haar_RetinexI0_RetinexOnly_L3_LOL_v2_synthetic.yml \
  --weights pretrain/v2-sy_25.15_137000.pth \
  --dataset LOLv2_synthetic
```

## Pretrained Models

The repository includes:

| Dataset | Checkpoint |
| --- | --- |
| LOL-v1 | `pretrain/v1_24.28_111000.pth` |
| LOL-v2-real | `pretrain/v2-real.pth` |
| LOL-v2-synthetic | `pretrain/v2-sy_25.15_137000.pth` |

## Results

Enhanced results and comparison results with other methods are provided via Baidu Netdisk:

| Dataset | File | Link | Code |
| --- | --- | --- | --- |
| LOL-v1 | `LOLv1-withothers.zip` | https://pan.baidu.com/s/1KOJHZwB6dEjY8e7LKG8egQ | `wqsk` |
| LOL-v2 | `v2-withothers.zip` | https://pan.baidu.com/s/1edb5A-jeOwACZGGwiTIfGg | `mnng` |

## Acknowledgement

This codebase is developed on top of BasicSR and Retinexformer. We thank the authors for their open-source contributions to low-light image enhancement research.

## License

Please follow the licenses of BasicSR, Retinexformer, datasets, and any third-party dependencies used in this repository.

