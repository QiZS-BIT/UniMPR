# UniMPR: A Unified Framework for Multimodal Place Recognition with Heterogeneous Sensor Configurations

[Zhangshuo Qi](https://github.com/QiZS-BIT)<sup>1</sup>, [Jingyi Xu](https://github.com/BIT-XJY)<sup>2</sup>, [Luqi Cheng](https://github.com/ChengLuqi)<sup>1</sup>, Shichen Wen<sup>1</sup>, Yiming Ma<sup>3</sup>, [Guangming Xiong](https://ieeexplore.ieee.org/author/37286205000)<sup>1*</sup>

<sup>1</sup>Beijing Institute of Technology <sup>2</sup>Shanghai Jiao Tong University <sup>3</sup>University of New South Wales

[[arxiv]](https://arxiv.org/pdf/2512.18279) [[IEEE TASE]](https://doi.org/10.1109/TASE.2026.3744418)

![image](https://github.com/QiZS-BIT/UniMPR/blob/main/assets/intro.png)

**UniMPR is a unified multimodal place recognition framework.** Using a single trained model, it can adapt to heterogeneous modality input, including cameras (both single-view and multi-view), LiDAR, and radar (both single-chip and scanning radar), enabling plug-and-play deployment in different scenarios.

## Table of Contents

- [Installation](#installation)
- [Data Preparation](#data-preparation)
- [Training](#training)
- [Evaluation](#evaluation)
- [Download](#download)
- [TODO](#todo)
- [Citation](#citation)

## Installation

* Ubuntu 20.04 + Python 3.10
* CUDA 12.1 + Pytorch 2.1.0

```
git clone https://github.com/QiZS-BIT/UniMPR.git
cd UniMPR
conda create -n unimpr python=3.10
conda activate unimpr
pip install -r requirements.txt
pip install modules/diff-gaussian-rasterization
```

Camera training loads DINOv3 ViT-S/16 from the official repository [`facebookresearch/dinov3`](https://github.com/facebookresearch/dinov3) , so if you want to reproduce the entire training process, please equest access at the [DINOv3 download page](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/) first. 

## Data Preparation

Each dataset has a raw root and a preprocessed root.

| Variable | Meaning |
|----------|---------|
| `UNIMPR_<NAME>_RAW` | Official sensor data read by `gen_info.py` |
| `UNIMPR_<NAME>_DATA` | Preprocessed `info/`, `index/`, and `bev/` used by training and evaluation |
| `UNIMPR_OUTPUT_ROOT` | Checkpoints, logs, and caches. Default `./outputs` |

`<NAME>` is `NUSC`, `MULRAN`, `NCLT`, `OXFORD`, `BOREAS`, or `KITTI`. The default preprocessed root is `~/UniMPR_data/<name>/`.

```
<UNIMPR_*_DATA>/
├── info/
├── index/
└── bev/
    ├── lidar/
    └── radar/
```

`./scripts/prepare.sh` builds these files for every dataset, and `scripts/train.sh` calls it unless `SKIP_PREP=1`. To prepare one sequence, pass the dataset and the sequence name:

```bash
./scripts/prepare.sh mulran sejong
```

nuScenes Boston-Seaport database and query indexes are the AutoPlace files from the [index archive](https://drive.google.com/drive/folders/15PHPzwaj3_qNSJHcrVV6brslWH7dOTLJ?usp=sharing). Please put them in `<UNIMPR_NUSC_DATA>/index/` before generating BEVs.

Training sequences are fixed: nuScenes Boston-Seaport + Holland Village (`bev/bs_shv_bev`), MulRan Sejong + KAIST, NCLT 2012-02-04 + 2012-01-08, Oxford 2019-01-11-13-24-51 + 2019-01-11-14-37-14. Boreas and KITTI are left for out-of-domain evaluation only.

| Stage               | Datasets                       | Modalities             |
| ------------------- | ------------------------------ | ---------------------- |
| LiDAR Training      | nuScenes, MulRan, NCLT, Oxford | LiDAR                  |
| Radar Training      | nuScenes, MulRan, Oxford       | radar                  |
| Camera Training     | nuScenes, NCLT, Oxford         | camera                 |
| Multimodal Training | all four training datasets     | LiDAR + camera + radar |

## Training

We provide a script that runs preprocessing, training, and evaluation in a row:

```bash
UNIMPR_NUSC_RAW=/path/to/nuscenes \
UNIMPR_NUSC_DATA=/path/to/preprocessed/nusc \
UNIMPR_MULRAN_RAW=/path/to/mulran \
UNIMPR_MULRAN_DATA=/path/to/preprocessed/mulran \
UNIMPR_NCLT_RAW=/path/to/nclt \
UNIMPR_NCLT_DATA=/path/to/preprocessed/nclt \
UNIMPR_OXFORD_RAW=/path/to/oxford \
UNIMPR_OXFORD_DATA=/path/to/preprocessed/oxford \
UNIMPR_BOREAS_RAW=/path/to/boreas \
UNIMPR_BOREAS_DATA=/path/to/preprocessed/boreas \
UNIMPR_KITTI_RAW=/path/to/kitti \
UNIMPR_KITTI_DATA=/path/to/preprocessed/kitti \
./scripts/train.sh
```

The trained model is written to `$UNIMPR_OUTPUT_ROOT/unimpr.pth.tar`. 

| Variable | Effect |
|----------|--------|
| `SKIP_PREP=1` | Skip preprocessing |
| `SKIP_TRAIN=1` | Evaluation only |
| `SKIP_EVAL=1` | Stop after training |
| `UNIMPR_L_ENABLE=0` | Drop LiDAR at train and test time |
| `UNIMPR_C_ENABLE=0` | Drop camera |
| `UNIMPR_R_ENABLE=0` | Drop radar |
| `UNIMPR_RESUME=0` | Train from scratch. `train.sh` sets this for every stage |
| `UNIMPR_CHECKPOINT` | Weights used by the test scripts |

## Evaluation

Place the downloaded weights at `weights/pretrained.pth.tar`. After training, set `UNIMPR_CHECKPOINT` to `$UNIMPR_OUTPUT_ROOT/unimpr.pth.tar` to evaluate that model instead.

```bash
python test.py --dataset nusc
python test.py --dataset mulran --split riverside
python test.py --dataset kitti --split 02
```

Pass `--split` to select the sequence, or leave it out to use the default in the table. If that sequence has not been prepared, `test.py` builds it first; `--skip-prep` evaluates the files already on disk.

| Dataset | Default sequence | Other sequences |
|---------|------------------|-----------------|
| `nusc` | Boston-Seaport (`bs`) | Singapore-Onenorth (`son`), Singapore-Queenstown (`sq`) |
| `mulran` | Sejong (`sejong`) | Riverside (`riverside`), DCC (`dcc`) |
| `nclt` | `2012-02-04` | `2012-06-15`, `2012-09-28`, `2013-02-23`, `2013-04-05` |
| `oxford` | `2019-01-18-14-46-59` | `2019-01-16-14-15-33` |
| `boreas` | `2021-04-29-15-55` | `2021-09-14-20-00`, `2021-11-16-14-10`, `2021-01-26-11-22` |
| `kitti` | `00` | `02`, `05` |

On NCLT, `2012-02-04` is evaluated together with `2012-01-08`. On KITTI, a frame is matched against earlier frames of the same sequence.

`SKIP_TRAIN=1 ./scripts/train.sh` evaluates the six default sequences.

## Download

* Our pre-trained weights are available at this [link](https://drive.google.com/file/d/1sskIHSz-oA9K1k-ME7yGFDsLTnCF0G2p/view?usp=sharing).

## TODO

- [x] Release the [paper](https://doi.org/10.1109/TASE.2026.3744418)
- [x] Release the evaluation code and pretrained model
- [x] Release the training scripts, along with evaluation code for other datasets

## Citation

If you find this project useful for your research, we would appreciate it if you could cite our paper:

```
@article{qi2026unimpr,
  author={Qi, Zhangshuo and Xu, Jingyi and Cheng, Luqi and Wen, Shichen and Ma, Yiming and Xiong, Guangming},
  journal={IEEE Transactions on Automation Science and Engineering},
  title={UniMPR: A Unified Framework for Multimodal Place Recognition With Heterogeneous Sensor Configurations},
  year={2026},
  volume={23},
  pages={18710-18727},
  doi={10.1109/TASE.2026.3744418}
}
```
