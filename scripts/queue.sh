#!/usr/bin/env bash
# Experiment queue on the H200. Each line of $Q/queue.txt: NAME KEY=VAL ... (blank lines and # comments ignored).
# Runs the six leave-one-site-out folds in parallel, scores them, appends a leaderboard line, then takes the next
# line not yet in done.txt. New lines may be appended at any time. Stops starting new work after STOP_AT (UTC).
set -uo pipefail
Q=/mnt/scratch/winter_queue; mkdir -p $Q; cd $Q
export PATH=$PATH:/root/.local/bin PYTHONPATH=/mnt/scratch/winter_review_v1/code
STOP_AT=${STOP_AT:-2027-01-03T08:00:00Z}
UV="uv run --no-project --with torch --with torchvision --with numpy --with opencv-python-headless --with pillow --with scikit-learn --with ultralytics --with transformers --with huggingface_hub --with accelerate --with rfdetr[train,loggers] python3"
SITES="Airfield Baker Carnation FHL Karen MtErie"
touch queue.txt done.txt
[ -s leaderboard.tsv ] || printf "name\tap50_mean\tap50_worst\tsites\tdeploy_recall\tdeploy_empty_alert\t%s\n" "$(echo $SITES | tr ' ' '\t')" > leaderboard.tsv
cp --update=none /mnt/scratch/winter_baseline_v1/w/yolo11s.pt .
while true; do
  [ "$(date -u +%s)" -ge "$(date -u -d "$STOP_AT" +%s)" ] && { echo "$(date -u +%FT%TZ) STOP_AT reached"; break; }
  line=$(grep -v '^\s*#' queue.txt | grep -v '^\s*$' | while read -r n rest; do grep -qx "$n" done.txt || { echo "$n $rest"; break; }; done)
  [ -z "$line" ] && { sleep 120; continue; }
  read -r NAME ARGS <<< "$line"
  echo "$(date -u +%FT%TZ) start $NAME $ARGS"
  (
    export ROTATE_VAL=1 CACHE=none LOADERS=8 VARIANT=a EPOCHS=12 PATIENCE=100 SCORE_WEIGHTS=last SEED=0 IMGSZ=1280 BATCH=16 MODEL=yolo11s.pt
    for kv in $ARGS; do export "$kv"; done
    export BASELINE_OUT=/mnt/scratch/winter_q/$NAME
    mkdir -p $BASELINE_OUT logs
    for S in $SITES; do $UV -m winter.review.round1 prep $S > logs/${NAME}_prep_$S.log 2>&1 & done; wait
    for S in $SITES; do ( $UV -m winter.review.round1 train $S && $UV -m winter.review.round1 score $S ) > logs/${NAME}_$S.log 2>&1 & done; wait
    for S in $SITES; do [ -f $BASELINE_OUT/$S/score.json ] || { echo "$(date -u +%FT%TZ) retry $NAME $S alone"; ( $UV -m winter.review.round1 train $S && $UV -m winter.review.round1 score $S ) > logs/${NAME}_${S}_retry.log 2>&1; }; done
    ROUND=q_$NAME $UV -m winter.review.score > logs/${NAME}_score.out 2>&1
    $UV -m winter.review.leader $NAME /mnt/scratch/winter_review_v1/q_${NAME}_decisions.json >> leaderboard.tsv 2>> logs/${NAME}_score.out
  )
  echo "$NAME" >> done.txt
  echo "$(date -u +%FT%TZ) done $NAME"
done
