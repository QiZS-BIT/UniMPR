#!/usr/bin/env bash
# Preprocess, then LiDAR (4) -> radar (11) -> camera (6) -> multimodal (8) -> eval.
# Epoch counts are fixed in scripts/registry.py. This script does not override them.
#
#   UNIMPR_NUSC_RAW=/path/to/nuscenes UNIMPR_NUSC_DATA=/path/to/nusc ./scripts/train.sh
#
#   SKIP_PREP=1   skip gen_info / gen_index / gen_bev
#   SKIP_TRAIN=1  evaluation only
#   SKIP_EVAL=1   stop after training
#   UNIMPR_SMOKE_STEPS=1  one optimizer step per stage; epoch counts stay 4/11/6/8
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export UNIMPR_NUSC_RAW="${UNIMPR_NUSC_RAW:-/path/to/nuscenes}"
export UNIMPR_MULRAN_RAW="${UNIMPR_MULRAN_RAW:-/path/to/mulran}"
export UNIMPR_NCLT_RAW="${UNIMPR_NCLT_RAW:-/path/to/nclt}"
export UNIMPR_OXFORD_RAW="${UNIMPR_OXFORD_RAW:-/path/to/oxford}"
export UNIMPR_BOREAS_RAW="${UNIMPR_BOREAS_RAW:-/path/to/boreas}"
export UNIMPR_KITTI_RAW="${UNIMPR_KITTI_RAW:-/path/to/kitti}"

export UNIMPR_NUSC_DATA="${UNIMPR_NUSC_DATA:-$HOME/UniMPR_data/nusc}"
export UNIMPR_MULRAN_DATA="${UNIMPR_MULRAN_DATA:-$HOME/UniMPR_data/mulran}"
export UNIMPR_NCLT_DATA="${UNIMPR_NCLT_DATA:-$HOME/UniMPR_data/nclt}"
export UNIMPR_OXFORD_DATA="${UNIMPR_OXFORD_DATA:-$HOME/UniMPR_data/oxford}"
export UNIMPR_BOREAS_DATA="${UNIMPR_BOREAS_DATA:-$HOME/UniMPR_data/boreas}"
export UNIMPR_KITTI_DATA="${UNIMPR_KITTI_DATA:-$HOME/UniMPR_data/kitti}"

export UNIMPR_NUSC_TEST_SPLIT="${UNIMPR_NUSC_TEST_SPLIT:-bs}"
export UNIMPR_MULRAN_TEST_SPLIT="${UNIMPR_MULRAN_TEST_SPLIT:-sejong}"
export UNIMPR_NCLT_TEST_SPLIT="${UNIMPR_NCLT_TEST_SPLIT:-2012-02-04}"
export UNIMPR_OXFORD_TEST_SPLIT="${UNIMPR_OXFORD_TEST_SPLIT:-2019-01-18-14-46-59}"
export UNIMPR_BOREAS_TEST_SPLIT="${UNIMPR_BOREAS_TEST_SPLIT:-2021-04-29-15-55}"
export UNIMPR_KITTI_TEST_SPLIT="${UNIMPR_KITTI_TEST_SPLIT:-00}"

LIDAR_EPOCHS=4
RADAR_EPOCHS=11
CAMERA_EPOCHS=6
MULTIMODAL_EPOCHS=8

OUT="${UNIMPR_OUTPUT_ROOT:-./outputs}"
LIDAR_ROOT="$OUT/lidar"
RADAR_ROOT="$OUT/radar"
CAMERA_ROOT="$OUT/camera"
MULTIMODAL_ROOT="$OUT/multimodal"

stage_checkpoint() {
  local epochs="$1"
  local dir="$2"
  if [[ "${UNIMPR_SMOKE_STEPS:-0}" != "0" ]]; then
    echo "$dir/weights/1.pth.tar"
  else
    echo "$dir/weights/${epochs}.pth.tar"
  fi
}

if [[ "${SKIP_PREP:-0}" != "1" ]]; then
  echo "=== preprocess ==="
  bash "$ROOT/scripts/prepare.sh"
fi

if [[ "${SKIP_TRAIN:-0}" != "1" ]]; then
  echo "=== LiDAR unimodal (${LIDAR_EPOCHS} epochs) ==="
  export UNIMPR_TRAINING_ROOT="$LIDAR_ROOT" UNIMPR_RESUME=0
  python train.py --stage l

  echo "=== radar unimodal (${RADAR_EPOCHS} epochs) ==="
  export UNIMPR_TRAINING_ROOT="$RADAR_ROOT" UNIMPR_RESUME=0
  python train.py --stage r

  echo "=== camera unimodal (${CAMERA_EPOCHS} epochs) ==="
  export UNIMPR_TRAINING_ROOT="$CAMERA_ROOT" UNIMPR_RESUME=0
  python train.py --stage c

  echo "=== multimodal (${MULTIMODAL_EPOCHS} epochs) ==="
  export UNIMPR_TRAINING_ROOT="$MULTIMODAL_ROOT" UNIMPR_RESUME=0
  export UNIMPR_PRETRAIN_L="$(stage_checkpoint "$LIDAR_EPOCHS" "$LIDAR_ROOT")"
  export UNIMPR_PRETRAIN_R="$(stage_checkpoint "$RADAR_EPOCHS" "$RADAR_ROOT")"
  export UNIMPR_PRETRAIN_C="$(stage_checkpoint "$CAMERA_EPOCHS" "$CAMERA_ROOT")"
  python train.py --stage mm
fi

if [[ "${SKIP_EVAL:-0}" != "1" ]]; then
  echo "=== eval ==="
  if [[ "${SKIP_TRAIN:-0}" == "1" ]]; then
    export UNIMPR_CHECKPOINT="${UNIMPR_CHECKPOINT:-${ROOT}/weights/pretrained.pth.tar}"
  else
    export UNIMPR_CHECKPOINT="$OUT/unimpr.pth.tar"
  fi
  export UNIMPR_RESUME=1
  python test.py --dataset nusc
  python test.py --dataset mulran
  python test.py --dataset nclt
  python test.py --dataset oxford
  python test.py --dataset boreas
  python test.py --dataset kitti
fi
