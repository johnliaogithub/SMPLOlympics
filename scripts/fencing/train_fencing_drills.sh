#!/bin/bash
# Train drill-conditioned fencing skills (low level of the HRL stack).
#
# Usage:
#   bash train_fencing_drills.sh [phase] [+epochs] [extra hydra args...]
#
#   [+epochs] (optional bare integer, e.g. 6000): train this many epochs ON TOP OF
#   the resumed checkpoint, i.e. stop at max_epochs = resume_epoch + N. Omit to run
#   to the 10M default (until you kill it). Ignored if you pass max_epochs= yourself.
#
# phase (optional, default: A):
#   A     — drills 0-4 only (advance, retreat, stand, lunge_upper, lunge_groin),
#           all against a frozen opponent. Start here.
#   B     — all six drills including dodge. Resume from a phase A checkpoint so
#           the snapshot opponent already knows how to lunge.
#   C     — DODGE-focused: heavily upweight dodge, keep lunges (so the snapshot
#           opponent stays a real threat) + a little basics for retention.
#   fresh — phase A from scratch, ignoring existing checkpoints.
#
# NOTE: sitch_frequency is set astronomically high on purpose. Agent 0 is always
# the learner; agent 1 is frozen (its Z-actions are overridden), so its recorded
# experience must never be used for updates.

export LD_LIBRARY_PATH=/pub0/johnliao/miniconda3/envs/isaac/lib:$LD_LIBRARY_PATH
cd /pub0/johnliao/SMPLOlympics

# smpl_local_robot writes the generated humanoid XML to /tmp/j73liao (hardcoded in
# humanoid.py); a tmp-cleaner wipes it between runs -> FileNotFoundError on env creation. Recreate it.
mkdir -p /tmp/j73liao

# Shared box: auto-pick the GPU with the most free memory (override by setting
# CUDA_VISIBLE_DEVICES yourself before calling this script).
if [[ -z "$CUDA_VISIBLE_DEVICES" ]]; then
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.free \
        --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1 | tr -d ' ')
    echo "[GPU] auto-selected GPU ${CUDA_VISIBLE_DEVICES} (most free memory)"
fi

# Drill order: advance retreat stand lunge_upper lunge_groin dodge step_left step_right
PHASE="${1:-A}"
if [[ "$PHASE" =~ ^[ABCDLabcdl]$ ]] || [[ "$PHASE" == "fresh" ]]; then
    shift
else
    PHASE="A"
fi

# Optional bare-integer epoch INCREMENT (e.g. `... C 6000`): trains +N epochs on top
# of whatever checkpoint we resume from. Consumed here so it isn't passed to hydra.
INCREMENT=""
if [[ "$1" =~ ^[0-9]+$ ]]; then
    INCREMENT="$1"; shift
fi

# Lunge-only diagnostic gets its OWN experiment dir so it never touches v4.
case "$PHASE" in
  L|l) EXP_NAME=fencing_lunge_only ;;
  *)   EXP_NAME=${EXP_NAME_OVERRIDE:-fencing_drills_v35} ;;
esac
# v24+ additions apply to the main line only; the paper runs set EXP_NAME_OVERRIDE and pass their own recipe.
# v27 = v25's exchange setup (spawn gap, 20-40 lead-in) + chained exchanges + gap hold + v26's dodge guard term.
V25_ARGS=""
# v28 = v27 + lunger stands down after its touch or 15 steps in an exchange + en-garde form for advance/retreat
#       (advance stops at 2 m); warm-started from v25 @ 154000 (before v25's late stand-sword collapse).
# v29 = v24 seed 1 (warm start AND frozen stand for both fencers) + v25 lead-ins + v26 dodge guard + v27 chain
#       + v28 lunge cap / footwork form (now gated on moving) + no reward after a missed (capped) exchange lunge;
#       standalone stand drill off (stand no longer trains). No gap-hold term (stand reward no longer trains).
# v30 = v29 with: the exchange lunge ends when the front foot lands (+2 steps; no lift by step 10 = miss; the fixed
#       15-step cap is gone); an exchange-distance curriculum (start 2.0 m, 1.6-2.4, +/-5 mm per epoch toward a 50%
#       exchange-1 hit rate over the last 100 exchanges, +/-0.15 m jitter); advance/retreat target 1.0 m/s, sharper.
# v31 = every bout is a chain of paired-drill segments (templates A/C/D/E + random chains, 70% -> 50% templated
#       over 3000 epochs), lunge/lunge ends the bout, end line = being hit, 300-step episodes; footwork target
#       0.8 m/s (k=8) both ways, no advance stop; steps dropped (not in any chain); v30 warm-start.
# v32 = v31 chains + 30% rehearsal episodes (single isolated drills, v30-style lead-ins) + stand TRAINED again
#       (no frozen stand) with a KL anchor to v24's stand on stand samples + fixed 1.8 m (+/-0.15) exchange
#       distance (curriculum step 0); v30 warm-start.
EPLEN=175; RECOVER_AS_STAND=True; FOOTWORK_EPLEN=90
# v33 = v32 + delayed dodger: in each lunge-vs-dodge exchange the dodger holds en garde for d steps, then dodges;
#       d starts at 6 (43% lunge hit rate in the probe) and moves 0.05 per epoch toward a 40% first-exchange hit
#       rate, within [0, 15]. v32 warm-start.
# v34 = v33 + counter-hit: in chains a survived dodge is followed at once by the dodger's riposte (no delayed
#       dodger in it); a riposte that touches pays the riposting fencer +15 on top of the lunge reward. Survive bonus
#       20 -> 5 (so 5 + 15 = the old 20 when the counter lands). Delay curriculum kept, starting at v33's final 4.9.
#       v33 warm start (168000).
# v35 = v34 + anti-shuffle: the stand's 'planted' term pays only for a foot on the ground that isn't sliding
#       (planted_slip_v=0.1 m/s), and the dodge pays a slip cost (dodge_slip_w=0.2). Delay curriculum starts at v34's
#       final 2.7. v34 warm start (174000).
SURVIVE_BONUS=20.0
if [[ -z "$EXP_NAME_OVERRIDE" ]] && [[ "$EXP_NAME" == fencing_drills_v35 ]]; then
    EXP_NAME=fencing_drills_v32 V33=1 V34=1 V35=1
fi
if [[ -z "$EXP_NAME_OVERRIDE" ]] && [[ "$EXP_NAME" == fencing_drills_v34 ]]; then
    EXP_NAME=fencing_drills_v32 V33=1 V34=1
fi
if [[ -z "$EXP_NAME_OVERRIDE" ]] && [[ "$EXP_NAME" == fencing_drills_v33 ]]; then
    EXP_NAME=fencing_drills_v32 V33=1
fi
if [[ -z "$EXP_NAME_OVERRIDE" ]] && [[ "$EXP_NAME" == fencing_drills_v32 ]]; then
    EPLEN=300; RECOVER_AS_STAND=True; FOOTWORK_EPLEN=90   # the last two only apply to rehearsal episodes
    V25_ARGS="+env.chain_mode=True +env.chain_single_p=${SINGLE_P:-0.3} +env.chain_template_p=[0.7,0.5] +env.chain_template_anneal_epochs=3000 +env.chain_lead_steps=[20,40] +env.chain_stand_steps=[20,45] +env.chain_footwork_steps=[15,45] +env.lunge_guard_prob=0.5 +env.lunge_guard_steps=[10,40] +env.exchange_guard_prob=1.0 +env.exchange_guard_steps=[20,40] +env.dodge_guard_w=0.15 +env.exch_lunge_miss_zero=True +env.footwork_form_w=0.4 +env.footwork_speed=0.8 +env.footwork_speed_k=8.0 +env.advance_stop_gap=0.0 +env.footwork_form_mode=gated +env.stand_anchor_checkpoint=output/HumanoidIm/paper_drills_s1/Humanoid_00150000.pth +env.stand_anchor_w=${ANCHOR_W:-1.0} +env.lunge_end_on_land=True +env.lunge_land_grace=2 +env.lunge_lift_deadline=15 +env.lunge_lift_height=0.08 +env.exch_dist_curriculum=True +env.exch_dist_init=1.8 +env.exch_dist_bounds=[1.6,2.4] +env.exch_dist_step=0 +env.exch_dist_window=100 +env.exch_dist_target=0.5 +env.exch_dist_jitter=0.15"
    if [[ "$V33" == 1 ]]; then
        EXP_NAME=fencing_drills_v33
        V25_ARGS="$V25_ARGS +env.dodge_delay_curriculum=True +env.dodge_delay_init=${DODGE_DELAY:-6.0} +env.dodge_delay_step=0.05 +env.dodge_delay_bounds=[0.0,15.0] +env.dodge_delay_target=0.4"
        if [[ "$V34" == 1 ]]; then
            EXP_NAME=fencing_drills_v34
            V25_ARGS="${V25_ARGS/dodge_delay_init=${DODGE_DELAY:-6.0}/dodge_delay_init=${DODGE_DELAY:-4.9}} +env.counter_riposte=True +env.counter_hit_bonus=15.0"
            SURVIVE_BONUS=5.0
            if [[ "$V35" == 1 ]]; then
                EXP_NAME=fencing_drills_v35
                V25_ARGS="${V25_ARGS/dodge_delay_init=${DODGE_DELAY:-4.9}/dodge_delay_init=${DODGE_DELAY:-2.7}} +env.planted_slip_v=0.1 +env.dodge_slip_w=0.2"
            fi
        fi
    fi
fi
if [[ -z "$EXP_NAME_OVERRIDE" ]] && [[ "$EXP_NAME" == fencing_drills_v31 ]]; then
    EPLEN=300; RECOVER_AS_STAND=False; FOOTWORK_EPLEN=0
    V25_ARGS="+env.chain_mode=True +env.chain_template_p=[0.7,0.5] +env.chain_template_anneal_epochs=3000 +env.chain_lead_steps=[20,40] +env.chain_stand_steps=[20,45] +env.chain_footwork_steps=[15,45] +env.dodge_guard_w=0.15 +env.exch_lunge_miss_zero=True +env.footwork_form_w=0.4 +env.footwork_speed=0.8 +env.footwork_speed_k=8.0 +env.advance_stop_gap=0.0 +env.footwork_form_mode=gated +env.frozen_stand_checkpoint=output/HumanoidIm/paper_drills_s1/Humanoid_00150000.pth +env.lunge_end_on_land=True +env.lunge_land_grace=2 +env.lunge_lift_deadline=15 +env.lunge_lift_height=0.08 +env.exch_dist_curriculum=True +env.exch_dist_init=1.7 +env.exch_dist_bounds=[1.6,2.4] +env.exch_dist_step=0.005 +env.exch_dist_window=100 +env.exch_dist_target=0.5 +env.exch_dist_jitter=0.15"
fi
if [[ -z "$EXP_NAME_OVERRIDE" ]] && [[ "$EXP_NAME" == fencing_drills_v30 ]]; then
    V25_ARGS="+env.lunge_guard_prob=0.5 +env.lunge_guard_steps=[10,40] +env.exchange_guard_prob=1.0 +env.exchange_guard_steps=[20,40] +env.dodge_guard_w=0.15 +env.chain_exchanges=True +env.chain_mid_steps=[30,45] +env.exch_lunge_miss_zero=True +env.footwork_form_w=0.4 +env.footwork_speed=1.0 +env.footwork_speed_k=12.0 +env.advance_stop_gap=2.0 +env.footwork_form_mode=gated +env.frozen_stand_checkpoint=output/HumanoidIm/paper_drills_s1/Humanoid_00150000.pth +env.lunge_end_on_land=True +env.lunge_land_grace=2 +env.lunge_lift_deadline=15 +env.lunge_lift_height=0.08 +env.exch_dist_curriculum=True +env.exch_dist_init=2.0 +env.exch_dist_bounds=[1.6,2.4] +env.exch_dist_step=0.005 +env.exch_dist_window=100 +env.exch_dist_target=0.5 +env.exch_dist_jitter=0.15"
fi
if [[ -z "$EXP_NAME_OVERRIDE" ]] && [[ "$EXP_NAME" == fencing_drills_v29 ]]; then
    V25_ARGS="+env.lunge_guard_prob=0.5 +env.lunge_guard_steps=[10,40] +env.exchange_guard_prob=1.0 +env.exchange_guard_steps=[20,40] +env.dodge_guard_w=0.15 +env.chain_exchanges=True +env.chain_mid_steps=[30,45] +env.exch_lunge_max_steps=15 +env.exch_lunge_miss_zero=True +env.footwork_form_w=0.4 +env.footwork_speed=0.7 +env.advance_stop_gap=2.0 +env.footwork_form_mode=gated +env.frozen_stand_checkpoint=output/HumanoidIm/paper_drills_s1/Humanoid_00150000.pth"
fi
if [[ -z "$EXP_NAME_OVERRIDE" ]] && [[ "$EXP_NAME" == fencing_drills_v28 ]]; then
    V25_ARGS="+env.lunge_guard_prob=0.5 +env.lunge_guard_steps=[10,40] +env.exchange_guard_prob=1.0 +env.exchange_guard_steps=[20,40] +env.dodge_guard_w=0.15 +env.chain_exchanges=True +env.chain_mid_steps=[30,45] +env.stand_gap_w=0.3 +env.stand_gap_band=[1.9,2.4] +env.exch_lunge_max_steps=15 +env.footwork_form_w=0.4 +env.footwork_speed=0.7 +env.advance_stop_gap=2.0"
fi
# EXP_TAG=_x: run a recipe variant in its own folder (e.g. EXP_TAG=_noanchor ANCHOR_W=0 for v35 without the stand anchor)
EXP_NAME=${EXP_NAME}${EXP_TAG}
OUTPUT_DIR=output/HumanoidIm/${EXP_NAME}
# Code provenance: save the commit and any uncommitted changes with the run (W&B only records the commit).
mkdir -p ${OUTPUT_DIR}
STAMP=$(date +%Y%m%d_%H%M%S)
git rev-parse HEAD > ${OUTPUT_DIR}/git_commit_${STAMP}.txt
git diff HEAD > ${OUTPUT_DIR}/git_diff_${STAMP}.patch
if [[ -s ${OUTPUT_DIR}/git_diff_${STAMP}.patch ]]; then
    echo "[git] WARNING: launching with uncommitted changes (saved to ${OUTPUT_DIR}/git_diff_${STAMP}.patch). Commit first."
else
    echo "[git] code = commit $(git rev-parse --short HEAD)"
fi

case "$PHASE" in
  B|b)
    echo "[Phase] B: all drills incl. dodge (vs lunging opponent)"
    DRILL_ARGS="+env.drill_probs=[1,1,1,1,1,1,1,1]"
    ;;
  C|c)
    echo "[Phase] C: DODGE-focused (dodge upweighted; lunges kept as the threat)"
    # dodge (idx 5) dominant; lunges (idx 3,4) kept high so the snapshot opponent
    # remains a real lunging threat; basics/lateral low but nonzero for retention.
    # v21: stand (idx 2) raised 0.4 -> 1.0 so the new en-garde stance gets enough practice.
    DRILL_ARGS="+env.drill_probs=[0.4,0.4,1.0,0.6,0.6,2.0,0.4,0.4]"
    # v29: stand is frozen (v24's), so the standalone stand drill teaches nothing -> off.
    [[ -z "$EXP_NAME_OVERRIDE" ]] && [[ "$EXP_NAME" == fencing_drills_v29 || "$EXP_NAME" == fencing_drills_v30 ]] && DRILL_ARGS="+env.drill_probs=[0.4,0.4,0.0,0.6,0.6,2.0,0.4,0.4]"
    # v32: rehearsal episodes only (chains set their own drills); stand trains again, steps dropped
    [[ -z "$EXP_NAME_OVERRIDE" ]] && [[ "$EXP_NAME" == fencing_drills_v32 || "$EXP_NAME" == fencing_drills_v33 || "$EXP_NAME" == fencing_drills_v34 || "$EXP_NAME" == fencing_drills_v35 ]] && DRILL_ARGS="+env.drill_probs=[0.4,0.4,1.0,0.6,0.6,2.0,0.0,0.0]"
    ;;
  D|d)
    echo "[Phase] D: emphasize the new/lunge drills (warm-started net)"
    # upweight lunges + lateral footwork; keep a little of the basics for retention
    DRILL_ARGS="+env.drill_probs=[0.3,0.3,0.3,1,1,0.5,1,1]"
    ;;
  L|l)
    echo "[Phase] L: LUNGE ONLY (diagnostic: is an upright lunge reachable in PULSE?)"
    DRILL_ARGS="+env.drill_probs=[0,0,0,1,1,0,0,0]"
    ;;
  *)
    echo "[Phase] A: locomotion + lunge drills + lateral footwork, no dodge"
    DRILL_ARGS="+env.drill_probs=[1,1,1,1,1,0,1,1]"
    ;;
esac

# Training resume is controlled by epoch= (NOT +checkpoint=, which only works in
# test mode). epoch=N loads Humanoid_<N>.pth; epoch=-1 loads best Humanoid.pth;
# epoch=0 starts fresh.
CHECKPOINT_ARG="epoch=0"
RESUME_EPOCH=0        # numeric epoch we resume from (for the +epochs feature)
RESUME_UNKNOWN=0     # 1 when resuming from best Humanoid.pth (epoch not knowable here)
if [[ "$PHASE" != "fresh" ]]; then
    LATEST_NUMBERED=$(ls ${OUTPUT_DIR}/Humanoid_[0-9]*.pth 2>/dev/null | grep -v "_op\.pth" | sort -V | tail -1)
    if [[ -n "$LATEST_NUMBERED" ]]; then
        N=$(basename "$LATEST_NUMBERED" .pth | sed 's/Humanoid_//')
        N=$((10#$N))   # strip leading zeros
        CHECKPOINT_ARG="epoch=${N}"
        RESUME_EPOCH=${N}
        echo "[Checkpoint] Resuming from epoch ${N}: ${LATEST_NUMBERED}"
    elif [[ -f "${OUTPUT_DIR}/Humanoid.pth" ]]; then
        CHECKPOINT_ARG="epoch=-1"
        RESUME_UNKNOWN=1
        echo "[Checkpoint] Resuming from best: ${OUTPUT_DIR}/Humanoid.pth"
    else
        echo "[Checkpoint] No checkpoint found — starting fresh."
    fi
else
    echo "[Checkpoint] Fresh start (no checkpoint loaded)."
fi

# Translate the optional +epochs increment into the real (nested) hydra key.
MAX_EPOCHS_ARG=""
if [[ -n "$INCREMENT" ]]; then
    if [[ "$*" == *max_epochs* ]]; then
        echo "[Epochs] max_epochs passed explicitly; ignoring +${INCREMENT} increment."
    elif [[ "$RESUME_UNKNOWN" == "1" ]]; then
        echo "[Epochs] WARN: resuming from best (epoch unknown); cannot add +${INCREMENT}. Pass learning.params.config.max_epochs=<total> yourself."
    else
        TARGET=$((RESUME_EPOCH + INCREMENT))
        MAX_EPOCHS_ARG="learning.params.config.max_epochs=${TARGET}"
        echo "[Epochs] Training +${INCREMENT} from epoch ${RESUME_EPOCH} => stop at max_epochs=${TARGET}."
    fi
fi

echo ""

python phc/run_hydra.py \
    project_name=SMPLOlympics \
    num_agents=2 \
    learning=amp_z_self_play_no_disc \
    exp_name=${EXP_NAME} \
    env=env_amp_z \
    env.num_envs=256 \
    env.task=HumanoidFencingDrillsZ \
    env.enableTaskObs=True \
    env.stateInit=Start \
    robot=smpl_humanoid_fencing \
    '+env.models=[output/HumanoidIm/pulse_vae_iclr/Humanoid.pth]' \
    env.motion_file=./sample_data/amass_isaac_standing_upright_slim.pkl \
    headless=True \
    env.episode_length=${EPLEN} \
    +env.strike_episode_length=70 \
    +env.exchange_episode_length=28 \
    +env.stand_engarde=True \
    +env.engarde_split_shape=tri \
    '+env.engarde_weights={planted:0.20,split:0.35,sword:0.25,still:0.10,facing:0.10}' \
    +env.lunge_recover_as_stand=${RECOVER_AS_STAND} \
    +env.engarde_lfoot_fwd_w=0.15 \
    +env.frozen_opp_policy=stand \
    +env.footwork_episode_length=${FOOTWORK_EPLEN} \
    +env.fall_termination=True \
    +env.fall_head_height=0.5 \
    +env.strike_spawn_half_dist=1.0 \
    '+env.lunge_weights={posture:0.30}' \
    +env.arm_back_pen=0.5 \
    +env.dodge_duel=False \
    +env.dodge_pure=False \
    +env.dodge_offline=True \
    +env.dodge_evade_w=0.2 \
    +env.dodge_far_value=0.5 \
    +env.dodge_evade_gate=1.5 \
    +env.dodge_footback_w=0.0 \
    +env.dodge_imhit_w=20.0 \
    +env.dodge_survive_bonus=${SURVIVE_BONUS} \
    +env.lunge_vs_dodge_prob=0.75 \
    +env.dodge_spawn_jitter=0.2 \
    +env.lateral_spawn_jitter=0.5 \
    +env.heading_spawn_jitter=0.3 \
    +env.hit_use_blade=False \
    +env.hit_dist=0.15 \
    +env.tip_lead_margin=0.06 \
    +env.hit_swept=True \
    learning.params.config.switch_frequency=1000000000 \
    +learning.params.config.opponent_sync_frequency=500 \
    learning.params.config.task_reward_w=1.0 \
    learning.params.config.disc_reward_w=0.0 \
    learning.params.config.disc_coef=0.0 \
    ${V25_ARGS} \
    ${DRILL_ARGS} \
    ${CHECKPOINT_ARG} \
    ${MAX_EPOCHS_ARG} \
    "$@"
