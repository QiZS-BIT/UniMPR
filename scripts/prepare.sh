#!/usr/bin/env bash
# Build info/, index/, and bev/.
#
#   ./scripts/prepare.sh
#   ./scripts/prepare.sh mulran
#   ./scripts/prepare.sh mulran sejong
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

DATASET="${1:-all}"
SPLIT="${2:-}"

if [[ "$DATASET" == "all" ]]; then
  unset UNIMPR_PREP_SPLIT || true
elif [[ -n "$SPLIT" ]]; then
  export UNIMPR_PREP_SPLIT="$SPLIT"
else
  unset UNIMPR_PREP_SPLIT || true
fi

nusc() {
  python dataset/NuScenes/gen_info.py
  python dataset/NuScenes/gen_index.py
  python dataset/NuScenes/gen_bev.py
}

mulran() {
  if [[ -z "${UNIMPR_PREP_SPLIT:-}" ]]; then
    python dataset/MulRan/unimodal/gen_info.py
    python dataset/MulRan/unimodal/gen_index.py
    python dataset/MulRan/unimodal/gen_bev.py
  fi
  python dataset/MulRan/multimodal/gen_info.py
  python dataset/MulRan/multimodal/gen_index.py
  python dataset/MulRan/multimodal/gen_bev.py
}

nclt() {
  if [[ -z "${UNIMPR_PREP_SPLIT:-}" ]]; then
    python dataset/NCLT/unimodal/gen_info.py
    python dataset/NCLT/unimodal/gen_index.py
    python dataset/NCLT/unimodal/gen_bev.py
  fi
  python dataset/NCLT/multimodal/gen_info.py
  python dataset/NCLT/multimodal/gen_index.py
  python dataset/NCLT/multimodal/gen_bev.py
}

oxford() {
  if [[ -z "${UNIMPR_PREP_SPLIT:-}" ]]; then
    python dataset/OxfordRadar/unimodal/gen_info.py
    python dataset/OxfordRadar/unimodal/gen_index.py
    python dataset/OxfordRadar/unimodal/gen_bev.py
  fi
  python dataset/OxfordRadar/multimodal/gen_info.py
  python dataset/OxfordRadar/multimodal/gen_index.py
  python dataset/OxfordRadar/multimodal/gen_bev.py
}

boreas() {
  python dataset/Boreas/gen_info.py
  python dataset/Boreas/gen_index.py
  python dataset/Boreas/gen_bev.py
}

kitti() {
  python dataset/KITTI/gen_info.py
  python dataset/KITTI/gen_index.py
  python dataset/KITTI/gen_bev.py
}

echo "=== prepare ${DATASET}${SPLIT:+ $SPLIT} ==="
case "$DATASET" in
  all)
    nusc
    mulran
    nclt
    oxford
    boreas
    kitti
    ;;
  nusc) nusc ;;
  mulran) mulran ;;
  nclt) nclt ;;
  oxford) oxford ;;
  boreas) boreas ;;
  kitti) kitti ;;
  *)
    echo "Unknown dataset '${DATASET}'. Use all, nusc, mulran, nclt, oxford, boreas, or kitti." >&2
    exit 1
    ;;
esac
