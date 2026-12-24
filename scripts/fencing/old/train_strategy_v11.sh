#!/bin/bash
# strategy-v11: strategy net on the drills-v31 low-level (chain mode), same reward/hit/fall rules as the paper runs.
#   - stand comes from the frozen v24 stand (paper_drills_s1 @ 150000), as in drills v29-v31 (stopgap; v32 should drop it)
#   - step_left / step_right are masked out (dropped in drills v31)
#   - logs drill usage, which drill follows a lunge, and sampled drill sequences (W&B table + drill_sequences.txt)
#   bash scripts/fencing/old/train_strategy_v11.sh [iters=2000] [hydra overrides]
export LD_LIBRARY_PATH=/pub0/johnliao/miniconda3/envs/isaac/lib:$LD_LIBRARY_PATH
cd /pub0/johnliao/SMPLOlympics
mkdir -p /tmp/j73liao
ITERS="${1:-2000}"
EXP_NAME="${EXP_NAME:-fencing_strategy_v11}"
LOW_LEVEL="${LOW_LEVEL:-output/HumanoidIm/fencing_drills_v31/Humanoid.pth}"
STAND="${STAND:-output/HumanoidIm/paper_drills_s1/Humanoid_00150000.pth}"
for f in "$LOW_LEVEL" "$STAND"; do [[ -f "$f" ]] || { echo "[error] checkpoint not found: $f"; exit 1; }; done
python phc/train_fencing_strategy.py \
    project_name=SMPLOlympics \
    num_agents=2 \
    learning=amp_z_self_play_no_disc \
    exp_name=${EXP_NAME} \
    env=env_amp_z \
    env.num_envs=${NUM_ENVS:-256} \
    env.task=HumanoidFencingStrategyZ \
    env.enableTaskObs=True \
    env.stateInit=Start \
    robot=smpl_humanoid_fencing \
    '+env.models=[output/HumanoidIm/pulse_vae_iclr/Humanoid.pth]' \
    env.motion_file=./sample_data/amass_isaac_standing_upright_slim.pkl \
    headless=True \
    env.episode_length=175 \
    "+env.low_level_checkpoint=${LOW_LEVEL}" \
    "+env.frozen_stand_checkpoint=${STAND}" \
    '+strategy.masked_drills=[step_left,step_right]' \
    +env.macro_K=15 \
    +strategy.dense_mix=0.05 \
    +strategy.iters=${ITERS} \
    +strategy.resume=True \
    +env.time_pen_w=0.005 \
    +env.offense_only_dense=True \
    +env.win_frame_hit=2 \
    +env.win_frame_hit_start=1 \
    +env.win_frame_hit_ramp_steps=300000 \
    +env.fall_termination=True \
    +env.fall_head_height=0.5 \
    +env.strike_spawn_half_dist=1.0 \
    +env.dodge_spawn_jitter=0.2 \
    +env.lateral_spawn_jitter=0.5 \
    +env.heading_spawn_jitter=0.3 \
    +env.hit_use_blade=False \
    +env.hit_dist=0.15 \
    +env.tip_lead_margin=0.06 \
    +env.hit_swept=True \
    "${@:2}"
