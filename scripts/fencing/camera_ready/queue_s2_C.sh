#!/bin/bash
# Waits until camera-ready seeds 0 and 1 (phase A) have exited, then starts seed 2 phase C on GPU 1
# once it has >= 9 GB free. Log: output/camera_ready/logs/queue_s2_C.log
cd /pub0/johnliao/SMPLOlympics-cr
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1 PATH=/pub0/johnliao/miniconda3/envs/isaac/bin:$PATH
echo "$(date) waiting for cr_drills_s0 / cr_drills_s1 to exit"
while pgrep -f "exp_name=cr_drills_s[01] " >/dev/null; do sleep 60; done
echo "$(date) seeds 0 and 1 exited; waiting for 9 GB free on GPU 1"
while [ "$(nvidia-smi --id=1 --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 9000 ]; do sleep 60; done
if pgrep -f "exp_name=cr_drills_s2 " >/dev/null; then echo "$(date) seed 2 already running; nothing to do"; exit 0; fi
echo "$(date) starting seed 2 phase C on GPU 1"
CUDA_VISIBLE_DEVICES=1 bash scripts/fencing/camera_ready/train_drills.sh 2 C > output/camera_ready/logs/drills_s2_C.log 2>&1
echo "$(date) seed 2 phase C exited with code $?"
