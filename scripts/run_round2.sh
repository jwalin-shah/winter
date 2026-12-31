#!/usr/bin/env bash
# Round 2: resolution. Same data as 1a; fixed 30 epochs; final weights scored. Waits for Round 1 to finish.
set -uo pipefail
export PATH=$PATH:/root/.local/bin PYTHONPATH=/mnt/scratch/winter_review_v1/code ROTATE_VAL=1 CACHE=none LOADERS=8 VARIANT=a EPOCHS=30 PATIENCE=100 SCORE_WEIGHTS=last SEED=${SEED:-0}
W=/mnt/scratch/winter_round2_work; mkdir -p $W; cd $W; cp --update=none /mnt/scratch/winter_baseline_v1/w/yolo11s.pt .
until grep -q "ALL DONE" /mnt/scratch/winter_round1_work/run.log; do sleep 60; done
UV="uv run --no-project --offline --with torch --with torchvision --with numpy --with opencv-python-headless --with pillow --with scikit-learn --with ultralytics --with transformers --with huggingface_hub --with accelerate python3"
SITES="Airfield Baker Carnation FHL Karen MtErie"
for SZ in 960 1280; do
  export IMGSZ=$SZ BASELINE_OUT=/mnt/scratch/winter_round2_s${SZ}_seed$SEED BATCH=$([ $SZ = 1280 ] && echo 24 || echo 32)
  echo "$(date -u +%FT%TZ) prep $SZ"
  for S in $SITES; do $UV -m winter.review.round1 prep $S > prep_${SZ}_$S.log 2>&1 & done; wait
  echo "$(date -u +%FT%TZ) train $SZ"
  for S in $SITES; do ( $UV -m winter.review.round1 train $S && $UV -m winter.review.round1 score $S ) > ${SZ}_$S.log 2>&1 & done; wait
  ROUND=round2_s${SZ}_seed$SEED $UV -m winter.review.score > score_$SZ.out 2>&1
  echo "$(date -u +%FT%TZ) done $SZ"
done
echo "$(date -u +%FT%TZ) ALL DONE"
