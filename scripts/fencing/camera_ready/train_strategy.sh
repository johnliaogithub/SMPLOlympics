#!/bin/bash
# Camera-ready strategy: the paper recipe (scripts/fencing/paper/train_strategy.sh) on top of a frozen
# camera-ready drills checkpoint, with the ENV_AUDIT E10 fix. 730 iterations x ~123k steps = 0.9e8 steps,
# so drills (2.4e8) + strategy (0.9e8) = 3.3e8 = the baseline's 40000 epochs.
#   bash scripts/fencing/camera_ready/train_strategy.sh <seed> [drills ckpt=Humanoid.pth] [iters=730] [tag]
#   side splits (total still 3.3e8): bash ... 2 Humanoid_00014000.pth 1752 split14k   (1.15e8 + 2.15e8)
#                                    bash ... 2 Humanoid_00022000.pth 1200 split22k   (1.80e8 + 1.47e8)
# Win-rule ramp (1 -> 2 frames) shortened from 300k to 110k physics steps so it ends at the same 31% of
# training as in the paper (300k of its 2000 x 480 steps); 730 iters x 480 = 350k steps.
# Rerun the same command to resume.
SEED="${1:?usage: $0 <seed> [drills ckpt] [iters] [tag]}"
CK="${2:-Humanoid.pth}"; ITERS="${3:-730}"; TAG="${4:+_$4}"
cd /pub0/johnliao/SMPLOlympics-cr
LOW=output/HumanoidIm/cr_drills_s${SEED}/${CK}
[[ -f "$LOW" ]] || { echo "[error] drills checkpoint not found: $LOW"; exit 1; }
# reuse the paper launcher with the drills path, ramp length and experiment name substituted
sed -e "s#^LOW_LEVEL=.*#LOW_LEVEL=${LOW}#" -e "s#win_frame_hit_ramp_steps=300000#win_frame_hit_ramp_steps=\$((110000 * ITERS / 730))#" -e "s#exp_name=paper_strategy_s\${SEED}#exp_name=cr_strategy_s\${SEED}${TAG}#" \
    scripts/fencing/paper/train_strategy.sh > /tmp/j73liao/cr_strategy_s${SEED}${TAG}.sh
bash /tmp/j73liao/cr_strategy_s${SEED}${TAG}.sh "$SEED" "$ITERS" +env.game_state_fresh=True "${@:5}"
