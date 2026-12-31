#!/bin/bash
# Runs the 6 flat-policy jobs (plan items 4 and 5, see REVIEWS_AND_PLAN.md) in order on 3 slots (1 on GPU 0, 2 on GPU 1).
# Each slot takes the next job from the list when it is free and its GPU has >= 9.5 GB free
# (GPU 1 is shared with other users). Logs: output/camera_ready/logs/<job>.log, queue.log
#   nohup bash scripts/fencing/camera_ready/queue_flat.sh &      (all jobs resume if rerun)
cd /pub0/johnliao/SMPLOlympics-cr
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1 PATH=/pub0/johnliao/miniconda3/envs/isaac/bin:$PATH
mkdir -p /tmp/j73liao output/camera_ready/logs
L=output/camera_ready/logs; Q=$L/queue_flat.jobs; LOCK=$L/queue_flat.lock
cat > $Q <<'JOBS'
flatoc_s0 train_baseline.sh 0 original_bc
flatoc_s1 train_baseline.sh 1 original_bc
flatoc_s2 train_baseline.sh 2 original_bc
JOBS
# 2026-12-26..28: flato_s{0,1,2} (original, pelvis-gap contact rule only) -- done; superseded by flatoc (ENV_AUDIT E11)
# item 4 (match) jobs on hold 2026-12-26: smoke test stalled to 100% timeouts, 0 touches
#   flatm_s{0,1,2} train_baseline.sh {0,1,2} match
pop() { flock $LOCK bash -c "head -1 $Q; sed -i 1d $Q"; }
worker() {
  local gpu=$1
  while true; do
    local job; job=$(pop); [[ -z "$job" ]] && break
    set -- $job; local name=$1; shift
    while [ "$(nvidia-smi --id=$gpu --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 9500 ]; do sleep 120; done
    echo "$(date) GPU $gpu start $name" >> $L/queue.log
    CUDA_VISIBLE_DEVICES=$gpu bash scripts/fencing/camera_ready/"$@" > $L/$name.log 2>&1
    echo "$(date) GPU $gpu end $name (exit $?)" >> $L/queue.log
    sleep 30
  done
}
worker 0 & sleep 90; worker 1 & sleep 90; worker 1 & wait
echo "$(date) queue empty" >> $L/queue.log
