#!/bin/bash
# Diagnostic: 10 dodge bouts with randomized spawns (same jitter as training), 5 vs an UPPER
# lunge + 5 vs GROIN, recorded back-to-back (no end pause). Prints the learner's net lateral
# shift per bout so you can see whether every dodge goes the same direction.
#   bash scripts/fencing/record_dodge_eval.sh [low_level_checkpoint]

export LD_LIBRARY_PATH=/pub0/johnliao/miniconda3/envs/isaac/lib:$LD_LIBRARY_PATH
cd /pub0/johnliao/SMPLOlympics
mkdir -p /tmp/j73liao   # smpl_local_robot writes the humanoid XML here (hardcoded)

if [[ -z "$CUDA_VISIBLE_DEVICES" ]]; then
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.free \
        --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1 | tr -d ' ')
fi

LOW_LEVEL="${1:-output/HumanoidIm/fencing_drills_v31/Humanoid.pth}"
if [[ ! -f "${LOW_LEVEL}" ]]; then
    echo "[error] low-level checkpoint not found: ${LOW_LEVEL}"
    echo "        (has that version finished training? its first checkpoint saves after 2000 epochs)"
    echo "        available final checkpoints:"
    ls -1t output/HumanoidIm/fencing_drills_v*/Humanoid.pth 2>/dev/null | head -5 | sed 's/^/          /'
    echo "        usage: bash $0 <path/to/Humanoid.pth>"
    exit 1
fi
[[ $# -gt 0 ]] && shift
echo "[dodge-eval] low-level: ${LOW_LEVEL}"

# Exchange settings follow the version that trained the checkpoint (override: RECIPE=24..33).
#   v24 (paper runs): no exchange lead-in.  v25: 20-40 step en-garde lead-in.  v26: 30-40 steps, closer spawns.
#   v27: v25 + chained exchanges (dodge eval then records whole chained bouts).  v28: + lunger stands down after 15 steps.  v29: + frozen v24 stand.  v30+: lunge ends on front-foot landing; exchange gap EXCH_DIST (default 2.0, fixed).
if [[ -z "$RECIPE" ]]; then
    case "${LOW_LEVEL}" in
        *paper_drills_s*) RECIPE=24 ;;
        *fencing_drills_v*) RECIPE=$(echo "${LOW_LEVEL}" | sed -E 's|.*fencing_drills_v([0-9]+)/.*|\1|') ;;
        *) RECIPE=31 ;;
    esac
fi
if   (( RECIPE <= 24 )); then EXCH_ARGS=""
elif (( RECIPE == 25 )); then EXCH_ARGS="+env.exchange_guard_prob=1.0 +env.exchange_guard_steps=[20,40]"
elif (( RECIPE == 26 )); then EXCH_ARGS="+env.exchange_guard_prob=1.0 +env.exchange_guard_steps=[30,40] +env.exchange_spawn_half_dist=[0.6,0.75]"
elif (( RECIPE == 27 )); then EXCH_ARGS="+env.exchange_guard_prob=1.0 +env.exchange_guard_steps=[20,40] +env.chain_exchanges=True +env.chain_mid_steps=[30,45]"
elif (( RECIPE == 28 )); then EXCH_ARGS="+env.exchange_guard_prob=1.0 +env.exchange_guard_steps=[20,40] +env.chain_exchanges=True +env.chain_mid_steps=[30,45] +env.exch_lunge_max_steps=15"
elif (( RECIPE == 29 )); then EXCH_ARGS="+env.exchange_guard_prob=1.0 +env.exchange_guard_steps=[20,40] +env.chain_exchanges=True +env.chain_mid_steps=[30,45] +env.exch_lunge_max_steps=15 +env.frozen_stand_checkpoint=output/HumanoidIm/paper_drills_s1/Humanoid_00150000.pth"
elif (( RECIPE == 30 )); then EXCH_ARGS="+env.exchange_guard_prob=1.0 +env.exchange_guard_steps=[20,40] +env.chain_exchanges=True +env.chain_mid_steps=[30,45] +env.frozen_stand_checkpoint=output/HumanoidIm/paper_drills_s1/Humanoid_00150000.pth +env.lunge_end_on_land=True +env.lunge_land_grace=2 +env.lunge_lift_deadline=15 +env.lunge_lift_height=0.08 +env.exch_dist_curriculum=True +env.exch_dist_init=${EXCH_DIST:-2.0} +env.exch_dist_step=0"
fi
if (( RECIPE >= 31 )); then
    # v31+: every bout is a chain; the recorder cycles templates A C D E, the eval-only counter-lunge, lunge/lunge, random
    EXCH_ARGS="+env.chain_mode=True +env.chain_lead_steps=[20,40] +env.chain_stand_steps=[20,45] +env.chain_footwork_steps=[15,45] +env.frozen_stand_checkpoint=output/HumanoidIm/paper_drills_s1/Humanoid_00150000.pth +env.lunge_end_on_land=True +env.lunge_land_grace=2 +env.lunge_lift_deadline=15 +env.lunge_lift_height=0.08 +env.exch_dist_curriculum=True +env.exch_dist_init=${EXCH_DIST:-1.7} +env.exch_dist_step=0 +env.exch_dist_jitter=0.15"
    EPLEN=300; FOOTWORK_EPLEN=0; RECOVER_AS_STAND=False
    if (( RECIPE >= 32 )); then   # v32: stand trained again (no frozen stand), fixed 1.8 m
        EXCH_ARGS="${EXCH_ARGS/+env.frozen_stand_checkpoint=output\/HumanoidIm\/paper_drills_s1\/Humanoid_00150000.pth /}"
        EXCH_ARGS="${EXCH_ARGS/exch_dist_init=${EXCH_DIST:-1.7}/exch_dist_init=${EXCH_DIST:-1.8}}"
    fi
fi
# v33+: the dodger holds en garde for a fixed delay (v33 ended at ~4.9 steps; override DODGE_DELAY)
# v34: counter-hit riposte rule on (a survived dodge is followed by the dodger's riposte); v34 ended at delay ~2.7
if (( RECIPE >= 34 )); then
    EXCH_ARGS="${EXCH_ARGS} +env.counter_riposte=True +env.counter_hit_bonus=15.0 +env.dodge_delay_init=${DODGE_DELAY:-2.7}"
elif (( RECIPE >= 33 )); then
    EXCH_ARGS="${EXCH_ARGS} +env.dodge_delay_init=${DODGE_DELAY:-4.9}"
fi
echo "[record] exchange recipe: v${RECIPE} ${EXCH_ARGS}"

python phc/visualize_dodge_eval.py \
    project_name=SMPLOlympics \
    num_agents=2 \
    learning=amp_z_self_play_no_disc \
    exp_name=dodge_eval \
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
    env.episode_length=${EPLEN:-175} \
    +env.strike_episode_length=70 \
    +env.exchange_episode_length=28 \
    +env.strike_spawn_half_dist=1.0 \
    +env.dodge_duel=False \
    +env.dodge_pure=True \
    +env.dodge_evade_w=1.0 \
    +env.dodge_evade_gate=1.5 \
    +env.dodge_footback_w=0.5 \
    +env.dodge_spawn_jitter=0.2 \
    +env.lateral_spawn_jitter=0.5 \
    +env.heading_spawn_jitter=0.3 \
    +env.hit_use_blade=False \
    +env.hit_dist=0.15 \
    +env.tip_lead_margin=0.06 \
    +env.hit_swept=True \
    +env.frozen_opp_policy=stand \
    +env.footwork_episode_length=${FOOTWORK_EPLEN:-90} \
    +env.fall_termination=True \
    +env.lunge_recover_as_stand=${RECOVER_AS_STAND:-True} \
    ${EXCH_ARGS} \
    +env.n_eval_bouts=10 \
    "+env.low_level_checkpoint=${LOW_LEVEL}" \
    "$@"
