#!/bin/bash
# Render all 6 drills into one labeled mp4 using the trained low-level policy.
#
# Usage:
#   bash scripts/fencing/visualize_drills.sh [low_level_checkpoint]
#
# Output: output/renderings/drills/drill_viz_<version>.mp4 (e.g. drill_viz_v26.mp4; re-runs add _2, _3, ...)

export LD_LIBRARY_PATH=/pub0/johnliao/miniconda3/envs/isaac/lib:$LD_LIBRARY_PATH
cd /pub0/johnliao/SMPLOlympics

# smpl_local_robot writes the generated humanoid XML to /tmp/j73liao (hardcoded in
# humanoid.py); a tmp-cleaner wipes it between runs -> FileNotFoundError on env creation. Recreate it.
mkdir -p /tmp/j73liao

LOW_LEVEL="${1:-output/HumanoidIm/fencing_drills_v30/Humanoid.pth}"
if [[ ! -f "${LOW_LEVEL}" ]]; then
    echo "[error] low-level checkpoint not found: ${LOW_LEVEL}"
    echo "        (has that version finished training? its first checkpoint saves after 2000 epochs)"
    echo "        available final checkpoints:"
    ls -1t output/HumanoidIm/fencing_drills_v*/Humanoid.pth 2>/dev/null | head -5 | sed 's/^/          /'
    echo "        usage: bash $0 <path/to/Humanoid.pth>"
    exit 1
fi
[[ $# -gt 0 ]] && shift   # consume the checkpoint arg so it isn't re-passed to hydra via "$@"
echo "[viz] low-level policy: ${LOW_LEVEL}"

# Exchange settings follow the version that trained the checkpoint (override: RECIPE=24..33).
#   v24 (paper runs): no exchange lead-in.  v25: 20-40 step en-garde lead-in.  v26: 30-40 steps, closer spawns.
#   v27: v25 + chained exchanges (dodge eval then records whole chained bouts).  v28: + lunger stands down after 15 steps.  v29: + frozen v24 stand.  v30+: lunge ends on front-foot landing; exchange gap EXCH_DIST (default 2.0, fixed).
if [[ -z "$RECIPE" ]]; then
    case "${LOW_LEVEL}" in
        *paper_drills_s*) RECIPE=24 ;;
        *fencing_drills_v*) RECIPE=$(echo "${LOW_LEVEL}" | sed -E 's|.*fencing_drills_v([0-9]+)/.*|\1|') ;;
        *) RECIPE=30 ;;
    esac
fi
if   (( RECIPE <= 24 )); then EXCH_ARGS=""
elif (( RECIPE == 25 )); then EXCH_ARGS="+env.exchange_guard_prob=1.0 +env.exchange_guard_steps=[20,40]"
elif (( RECIPE == 26 )); then EXCH_ARGS="+env.exchange_guard_prob=1.0 +env.exchange_guard_steps=[30,40] +env.exchange_spawn_half_dist=[0.6,0.75]"
elif (( RECIPE == 27 )); then EXCH_ARGS="+env.exchange_guard_prob=1.0 +env.exchange_guard_steps=[20,40] +env.chain_exchanges=True +env.chain_mid_steps=[30,45]"
elif (( RECIPE == 28 )); then EXCH_ARGS="+env.exchange_guard_prob=1.0 +env.exchange_guard_steps=[20,40] +env.chain_exchanges=True +env.chain_mid_steps=[30,45] +env.exch_lunge_max_steps=15"
elif (( RECIPE == 29 )); then EXCH_ARGS="+env.exchange_guard_prob=1.0 +env.exchange_guard_steps=[20,40] +env.chain_exchanges=True +env.chain_mid_steps=[30,45] +env.exch_lunge_max_steps=15 +env.frozen_stand_checkpoint=output/HumanoidIm/paper_drills_s1/Humanoid_00150000.pth"
elif (( RECIPE >= 32 )); then
    # v32: single drills as in its rehearsal episodes (no chained exchange, stand trained again: no frozen stand), 1.8 m
    EXCH_ARGS="+env.exchange_guard_prob=1.0 +env.exchange_guard_steps=[20,40] +env.lunge_guard_prob=0.5 +env.lunge_guard_steps=[10,40] +env.dodge_guard_w=0.15 +env.lunge_end_on_land=True +env.lunge_land_grace=2 +env.lunge_lift_deadline=15 +env.lunge_lift_height=0.08 +env.exch_dist_curriculum=True +env.exch_dist_init=${EXCH_DIST:-1.8} +env.exch_dist_step=0 +env.exch_dist_jitter=0.15"
else EXCH_ARGS="+env.exchange_guard_prob=1.0 +env.exchange_guard_steps=[20,40] +env.chain_exchanges=True +env.chain_mid_steps=[30,45] +env.frozen_stand_checkpoint=output/HumanoidIm/paper_drills_s1/Humanoid_00150000.pth +env.lunge_end_on_land=True +env.lunge_land_grace=2 +env.lunge_lift_deadline=15 +env.lunge_lift_height=0.08 +env.exch_dist_curriculum=True +env.exch_dist_init=${EXCH_DIST:-2.0} +env.exch_dist_step=0"
fi
# v33+: the dodger holds en garde for a fixed delay (v33 ended at ~4.9 steps; override DODGE_DELAY)
(( RECIPE >= 33 )) && EXCH_ARGS="${EXCH_ARGS} +env.dodge_delay_init=${DODGE_DELAY:-4.9}"
echo "[record] exchange recipe: v${RECIPE} ${EXCH_ARGS}"

python phc/visualize_drills.py \
    project_name=SMPLOlympics \
    num_agents=2 \
    learning=amp_z_self_play_no_disc \
    exp_name=drill_viz \
    env=env_amp_z \
    env.num_envs=1 \
    env.task=HumanoidFencingDrillsZ \
    env.enableTaskObs=True \
    env.stateInit=Start \
    robot=smpl_humanoid_fencing \
    '+env.models=[output/HumanoidIm/pulse_vae_iclr/Humanoid.pth]' \
    env.motion_file=./sample_data/amass_isaac_standing_upright_slim.pkl \
    headless=True \
    +record_video=True \
    env.episode_length=175 \
    +env.strike_episode_length=70 \
    +env.exchange_episode_length=28 \
    +env.strike_spawn_half_dist=1.0 \
    +env.dodge_duel=False \
    +env.dodge_pure=True \
    +env.dodge_evade_w=1.0 \
    +env.dodge_evade_gate=1.5 \
    +env.dodge_footback_w=0.5 \
    +env.lateral_spawn_jitter=0.5 \
    +env.heading_spawn_jitter=0.3 \
    +env.hit_use_blade=False \
    +env.hit_dist=0.15 \
    +env.tip_lead_margin=0.06 \
    +env.hit_swept=True \
    +env.frozen_opp_policy=stand \
    +env.footwork_episode_length=90 \
    +env.fall_termination=True \
    +env.lunge_recover_as_stand=True \
    ${EXCH_ARGS} \
    "+env.low_level_checkpoint=${LOW_LEVEL}" \
    +env.clip_len=120 \
    "$@"
