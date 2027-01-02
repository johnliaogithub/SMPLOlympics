#!/bin/bash
# Camera-ready evaluation queue (h2h grid, split runs, motion metrics); jobs in eval_jobs_bc.txt.
# Each slot takes the next job from the list when it is free and its GPU has >= 5 GB free
# (GPU 1 is shared with other users). Logs: output/camera_ready/logs/<job>.log, queue.log
#   nohup bash scripts/fencing/camera_ready/queue_evalbc.sh &      (all jobs resume if rerun)
cd /pub0/johnliao/SMPLOlympics-cr
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1 PATH=/pub0/johnliao/miniconda3/envs/isaac/bin:$PATH
mkdir -p /tmp/j73liao output/camera_ready/logs
L=output/camera_ready/logs; Q=$L/queue_evalbc.jobs; LOCK=$L/queue_evalbc.lock
cp scripts/fencing/camera_ready/eval_jobs_bc.txt $Q
pop() { flock $LOCK bash -c "head -1 $Q; sed -i 1d $Q"; }
worker() {
  local gpu=$1
  while true; do
    local job; job=$(pop); [[ -z "$job" ]] && break
    set -- $job; local name=$1; shift
    while [ "$(nvidia-smi --id=$gpu --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 5000 ]; do sleep 120; done
    echo "$(date) GPU $gpu start $name" >> $L/queue.log
    CUDA_VISIBLE_DEVICES=$gpu bash scripts/fencing/camera_ready/"$@" > $L/$name.log 2>&1
    echo "$(date) GPU $gpu end $name (exit $?)" >> $L/queue.log
    sleep 30
  done
}
worker 0 & sleep 90; worker 1 & sleep 90; worker 1 & wait
echo "$(date) queue empty" >> $L/queue.log
