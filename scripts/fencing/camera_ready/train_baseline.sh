#!/bin/bash
# Camera-ready flat baseline, from scratch, 40000 epochs (3.3e8 environment steps), per seed.
# Differences from scripts/fencing/paper/train_flat_baseline.sh (the paper's baseline):
#   - same self-play scheme as the drills: one learner (agent 0) trains every epoch against a snapshot
#     of itself refreshed every 500 epochs. The paper's baseline alternated two networks every 500
#     epochs, so each network trained for only ~20k of its 40k epochs.
#   - 2-frame win rule (was the SMPLOlympics default of 45 frames in total).
#   - ENV_AUDIT E10 fix (game_state_fresh).
#   bash scripts/fencing/camera_ready/train_baseline.sh <seed>     # rerun to resume
export LD_LIBRARY_PATH=/pub0/johnliao/miniconda3/envs/isaac/lib:$LD_LIBRARY_PATH
cd /pub0/johnliao/SMPLOlympics-cr
mkdir -p /tmp/j73liao
SEED="${1:?usage: $0 <seed>}"
EXP_NAME=cr_flat_s${SEED}
OUT=output/HumanoidIm/${EXP_NAME}
LATEST=$(ls ${OUT}/Humanoid_[0-9]*.pth 2>/dev/null | grep -v "_op\.pth" | sort -V | tail -1)
if [[ -n "$LATEST" ]]; then N=$(basename "$LATEST" .pth | sed 's/Humanoid_//'); CK="epoch=$((10#$N))"; echo "[resume] $LATEST"; else CK="epoch=0"; fi
python phc/run_hydra.py \
    project_name=SMPLOlympics \
    num_agents=2 \
    learning=amp_z_self_play_no_disc \
    exp_name=${EXP_NAME} \
    env=env_amp_z \
    env.num_envs=256 \
    env.task=HumanoidFencingZ \
    env.enableTaskObs=True \
    env.stateInit=Start \
    robot=smpl_humanoid_fencing \
    '+env.models=[output/HumanoidIm/pulse_vae_iclr/Humanoid.pth]' \
    env.motion_file=./sample_data/amass_isaac_standing_upright_slim.pkl \
    headless=True \
    env.episode_length=175 \
    +env.curriculum_config=v2 \
    +env.fall_termination=True \
    +env.fall_head_height=0.5 \
    +env.lateral_spawn_jitter=0.5 \
    +env.heading_spawn_jitter=0.3 \
    +env.hit_use_blade=False \
    +env.hit_dist=0.15 \
    +env.tip_lead_margin=0.06 \
    +env.hit_swept=True \
    +env.win_frame_hit=2 \
    +env.game_state_fresh=True \
    learning.params.config.switch_frequency=1000000000 \
    +learning.params.config.opponent_sync_frequency=500 \
    learning.params.config.task_reward_w=1.0 \
    learning.params.config.disc_reward_w=0.0 \
    learning.params.config.disc_coef=0.0 \
    learning.params.config.max_epochs=40000 \
    seed=${SEED} \
    ${CK} \
    "${@:2}"
