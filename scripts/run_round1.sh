#!/usr/bin/env bash
# Round 1 on the H200: refresh suspects (CPU), then variants a and b, six folds in parallel each.
set -uo pipefail
export PATH=$PATH:/root/.local/bin PYTHONPATH=/mnt/scratch/winter_review_v1/code ROTATE_VAL=1 CACHE=none LOADERS=8
W=/mnt/scratch/winter_round1_work; mkdir -p $W; cd $W; cp --update=none /mnt/scratch/winter_baseline_v1/w/yolo11s.pt .
UV="uv run --no-project --offline --with torch --with torchvision --with numpy --with opencv-python-headless --with pillow --with scikit-learn --with ultralytics --with transformers --with huggingface_hub --with accelerate python3"
SITES="Airfield Baker Carnation FHL Karen MtErie"
echo "$(date -u +%FT%TZ) suspects"; BASELINE_OUT=/mnt/scratch/winter_baseline_v1 ROTATE_VAL=0 $UV -m winter.review.suspects > suspects.out 2>&1
for V in a b; do
  export VARIANT=$V BASELINE_OUT=/mnt/scratch/winter_round1$V
  echo "$(date -u +%FT%TZ) prep $V"
  for S in $SITES; do $UV -m winter.review.round1 prep $S > prep_${V}_$S.log 2>&1 & done; wait
  echo "$(date -u +%FT%TZ) train $V"
  for S in $SITES; do ( $UV -m winter.review.round1 train $S && $UV -m winter.review.round1 score $S ) > ${V}_$S.log 2>&1 & done; wait
  ROUND=round1$V $UV -m winter.review.score > score_$V.out 2>&1
  echo "$(date -u +%FT%TZ) done $V"
done
echo "$(date -u +%FT%TZ) ALL DONE"
