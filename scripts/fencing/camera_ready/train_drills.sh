#!/bin/bash
# Camera-ready: drills-v24 recipe trained FROM SCRATCH on a fixed curriculum schedule, 3 seeds.
#   phase A: epochs 0 -> 10000      all drills except dodge (equal weights), no live dodger
#   phase C: epochs 10000 -> 29300  dodge-focused weights (paper recipe), live dodger in 75% of lunges
# 29300 epochs x 8192 steps = 2.4e8 environment steps. E10 fix on (game_state_fresh).
#   bash scripts/fencing/camera_ready/train_drills.sh <seed> A     # stops at 10000 for review
#   bash scripts/fencing/camera_ready/train_drills.sh <seed> C     # resumes from the latest checkpoint
# Rerunning the same command resumes; it never restarts from scratch once a checkpoint exists.
cd /pub0/johnliao/SMPLOlympics-cr
SEED="${1:?usage: $0 <seed> A|C}"; PHASE="${2:?phase A or C}"
RECIPE=(seed=${SEED} +env.lunge_guard_prob=0.5 '+env.lunge_guard_steps=[10,40]' +env.game_state_fresh=True)
case "$PHASE" in
  A) EXP_NAME_OVERRIDE=cr_drills_s${SEED} bash scripts/fencing/train_fencing_drills.sh A \
       "${RECIPE[@]}" ++env.lunge_vs_dodge_prob=0.0 learning.params.config.max_epochs=10000 "${@:3}" ;;
  C) EXP_NAME_OVERRIDE=cr_drills_s${SEED} bash scripts/fencing/train_fencing_drills.sh C \
       "${RECIPE[@]}" learning.params.config.max_epochs=29300 "${@:3}" ;;
  *) echo "phase must be A or C"; exit 1 ;;
esac
