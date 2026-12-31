#!/bin/bash
# Camera-ready flat baseline, from scratch, 40000 epochs (3.3e8 environment steps), per seed.
# Differences from scripts/fencing/paper/train_flat_baseline.sh (the paper's baseline):
#   - same self-play scheme as the drills: one learner (agent 0) trains every epoch against a snapshot
#     of itself refreshed every 500 epochs. The paper's baseline alternated two networks every 500
#     epochs, so each network trained for only ~20k of its 40k epochs.
#   - 2-frame win rule (was the SMPLOlympics default of 45 frames in total).
#   - ENV_AUDIT E10 fix (game_state_fresh).
#   - the strategy env's bout rules and reward (env.bout_rules, see humanoid_fencing.py): body contact
#     ends the bout, +-1 touch outcome, -1 for contact / own out-of-bounds / own fall, soft contact and
#     time penalties, 0.05 x offense-only dense reward. The first camera-ready baseline (cr_flat_s0,
#     original SMPLOlympics reward) learned to shove for the strike term instead of fencing.
#   bash scripts/fencing/camera_ready/train_baseline.sh <seed> [match|original|original_bc]     # rerun to resume
export LD_LIBRARY_PATH=/pub0/johnliao/miniconda3/envs/isaac/lib:$LD_LIBRARY_PATH
cd /pub0/johnliao/SMPLOlympics-cr
mkdir -p /tmp/j73liao
SEED="${1:?usage: $0 <seed> [match|original|original_bc]}"
VARIANT="${2:-match}"
case "$VARIANT" in
  # plan item 4 (R3 (c)): our match reward + the shaping every drill shares (posture, free arm back)
  match)    EXP_NAME=${EXP_NAME_OVERRIDE:-cr_flatm_s${SEED}}
            VAR_ARGS=(+env.bout_reward=match +env.bout_posture_w=0.15 +env.bout_arm_back_w=0.5) ;;
  # plan item 5 (R3 (b)): SMPLOlympics reward unchanged, our bout rules
  original) EXP_NAME=${EXP_NAME_OVERRIDE:-cr_flato_s${SEED}}
            VAR_ARGS=(+env.bout_reward=original) ;;
  # item 5 rerun (2026-12-31): same, plus real body contact (ENV_AUDIT E11) ends the bout
  original_bc) EXP_NAME=${EXP_NAME_OVERRIDE:-cr_flatoc_s${SEED}}
            VAR_ARGS=(+env.bout_reward=original +env.body_contact_term=True) ;;
  *) echo "variant must be match, original or original_bc"; exit 1 ;;
esac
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
    +env.bout_rules=True \
    learning.params.config.switch_frequency=1000000000 \
    +learning.params.config.opponent_sync_frequency=500 \
    learning.params.config.task_reward_w=1.0 \
    learning.params.config.disc_reward_w=0.0 \
    learning.params.config.disc_coef=0.0 \
    learning.params.config.max_epochs=40000 \
    seed=${SEED} \
    ${CK} \
    "${VAR_ARGS[@]}" \
    "${@:3}"
