# Drill-conditioned fencing task for hierarchical RL.
#
# A single policy is conditioned on a one-hot drill ID (appended to the task obs)
# and trained on isolated fencing skills. Agent 0 is always the learner; agent 1
# is the opponent. The opponent is frozen (Z-actions overridden to 0, which with
# the PULSE VAE prior decodes to neutral idle motion) for all drills except
# "dodge", where the opponent executes a lunge drill via its own one-hot.
#
# IMPORTANT (training setup): the self-play algo only uses the *updating* agent's
# experience, and the opponent runs a snapshot model. Train with
# learning.params.config.switch_frequency set very large so only agent 0 is ever
# updated — agent 1's recorded actions are overridden when frozen and must never
# be used for gradient updates. For the dodge drill, resume from a checkpoint
# where the lunge drills are already trained so the snapshot opponent can lunge
# (phase A: drills 0-4, phase B: add dodge).
#
# Drill switching mid-episode is intentionally supported by design: rewards and
# observations are computed from the live drill_ids tensors every step, so
# sequencing drills within an episode only requires resampling drill_ids at a
# chosen step (see _resample_drills).

import torch
import torch.nn.functional as F

from isaacgym.torch_utils import *

import phc.env.tasks.humanoid_amp as humanoid_amp
from phc.env.tasks.humanoid_fencing import (
    HumanoidFencing,
    compute_humanoid_reset,
    compute_humanoid_reset_z,
)
from phc.utils import torch_utils
from phc.utils.flags import flags

# New drills are appended (never inserted) so indices 0-5 stay fixed — this lets
# an old 6-drill checkpoint be warm-started into the 8-drill net (see
# scripts/fencing/expand_drills_checkpoint.py).
DRILL_NAMES = ["advance", "retreat", "stand", "lunge_upper", "lunge_groin", "dodge",
               "step_left", "step_right"]
NUM_DRILLS = len(DRILL_NAMES)
(D_ADVANCE, D_RETREAT, D_STAND, D_LUNGE_UPPER, D_LUNGE_GROIN, D_DODGE,
 D_STEP_LEFT, D_STEP_RIGHT) = range(NUM_DRILLS)

# v31 chained bouts: a bout is a chain of segments, each a (learner drill, opponent drill) pair.
SEG_S, SEG_AR, SEG_RA, SEG_LD, SEG_DL, SEG_LL = range(6)   # stand/stand, advance/retreat, retreat/advance,
SEG_NAMES = ["S", "AR", "RA", "LD", "DL", "LL"]              # lunge/dodge, dodge/lunge, lunge/lunge
SEG_MIRROR = {SEG_S: SEG_S, SEG_AR: SEG_RA, SEG_RA: SEG_AR, SEG_LD: SEG_DL, SEG_DL: SEG_LD, SEG_LL: SEG_LL}
CHAIN_TEMPLATES = {                  # learner's view; each is mirrored (roles swapped) half the time
    "A": [SEG_S, SEG_LD, SEG_S, SEG_DL],                                   # exchange pair with recovery
    "C": [SEG_S, SEG_RA, SEG_LD, SEG_S],                                   # opponent presses, learner counter-attacks
    "D": [SEG_S, SEG_LD, SEG_S, SEG_DL, SEG_S, SEG_LD, SEG_S, SEG_DL],     # two exchange pairs
    "E": [SEG_AR, SEG_RA, SEG_S, SEG_LD],                                  # footwork, then attack
}
CHAIN_EVAL_TEMPLATES = {"counter": [SEG_S, SEG_LD, SEG_DL, SEG_S],         # eval only: lunge -> immediate counter-lunge
                        "LL": [SEG_S, SEG_LL]}
CHAIN_TEMPLATE_CODES = ["A", "C", "D", "E", "random", "counter", "LL"]
# random chains: allowed next segment given the current one (uniform, LL at half weight). LL ends the chain.
CHAIN_NEXT = {SEG_S: [SEG_AR, SEG_RA, SEG_LD, SEG_DL, SEG_LL],
              SEG_AR: [SEG_AR, SEG_RA, SEG_S, SEG_LD, SEG_DL, SEG_LL],
              SEG_RA: [SEG_AR, SEG_RA, SEG_S, SEG_LD, SEG_DL, SEG_LL],
              SEG_LD: [SEG_S, SEG_DL],     # recover, or the opponent counter-lunges immediately
              SEG_DL: [SEG_S, SEG_LD]}
CHAIN_MAX_SEGS = 12   # v34: room for inserted ripostes (template D has 8 segments)

# All lunge reward weights in one place. Override any subset from the CLI, e.g.
#   +env.lunge_weights="{posture:0.3,split:0.5}"
# (unspecified keys keep these defaults). 'time'/'low_sword' are subtracted (penalties).
DEFAULT_LUNGE_WEIGHTS = {
    "approach": 0.40,    # potential-based tip->target progress
    "explosive": 0.30,   # fast tip speed toward target (gated near target)
    "thrust_align": 0.15,# blade stays on the captured thrust line (gated to closing)
    "aim": 0.10,         # point the blade at the target (first sword_ref_step steps)
    "posture": 0.20,     # upright spine (anti-hunch)
    "split": 0.40,       # right foot ahead of left (correct lunge stance)
    "hit": 5.0,          # terminal: land the strike (force-scaled)
    "time": 0.20,        # PENALTY per step (urgency / explosiveness)
    "low_sword": 0.40,   # PENALTY scale for the tip dropping below 0.5 m (anti strut-hack)
}


class HumanoidFencingDrills(HumanoidFencing):

    def __init__(self, cfg, sim_params, physics_engine, device_type, device_id, headless):
        super().__init__(cfg=cfg, sim_params=sim_params, physics_engine=physics_engine,
                         device_type=device_type, device_id=device_id, headless=headless)
        assert self.num_agents == 2, "Drills require exactly 2 agents (learner + opponent)"

        self._head_id = self._build_key_body_ids_tensor(["Head"])
        self._upper_target_ids = self._build_key_body_ids_tensor(["Chest", "Neck", "Head"])
        self._groin_target_ids = self._build_key_body_ids_tensor(["Pelvis"])
        self._right_foot_id = self._build_key_body_ids_tensor(["R_Ankle"])  # front/lunging foot
        self._left_foot_id = self._build_key_body_ids_tensor(["L_Ankle"])   # rear/planted foot
        # Pelvis->Chest vector is the "spine" direction, used for the upright posture term.
        self._pelvis_id = self._build_key_body_ids_tensor(["Pelvis"])
        self._chest_id = self._build_key_body_ids_tensor(["Chest"])
        # EN GARDE (v21): repurpose the 'stand' drill slot as a real ready stance (drill count unchanged,
        # so checkpoints stay compatible). The old stand reward (stillness/facing/head stability) let the
        # fencer stand feet-together leaning on its sword; a 2026-10-20 survey found 0 of 76,800 frames
        # in any drill with both feet planted + feet split + sword up and aimed + still.
        self.stand_engarde = cfg["env"].get("stand_engarde", False)
        self.engarde_split = cfg["env"].get("engarde_split", 0.45)      # m: front (right) foot ahead of rear foot
        self.engarde_tip_z = cfg["env"].get("engarde_tip_z", 1.1)       # m: sword tip height
        self._lfoot_ids = self._build_key_body_ids_tensor(["L_Ankle", "L_Toe"])
        self._rfoot_ids = self._build_key_body_ids_tensor(["R_Ankle", "R_Toe"])
        # v22: the v21 split Gaussian (sigma 0.15 m around 0.45 m) is ~0 at feet-together, so it gave no
        # gradient out of the spawn pose (split stayed ~0.00 m all bout). "ramp" pays split/0.45 linearly
        # up to the target and keeps the Gaussian taper beyond it. "gauss" = v21.
        # "tri" (v23): the ramp up to the target, then a linear fall to 0 at 2x the target, so a deep
        # 0.85 m lunge stance still has a gradient back toward guard (the Gaussian is ~0 there).
        self.engarde_split_shape = cfg["env"].get("engarde_split_shape", "gauss")
        # en-garde term weights; v23 makes stepping cheaper (split up, planted/still down)
        self.engarde_w = {**{"planted": 0.25, "split": 0.25, "sword": 0.25, "still": 0.15, "facing": 0.10},
                          **cfg["env"].get("engarde_weights", {})}
        # v23: when a lunge lands against a still opponent, the bout's drill becomes `stand` for the rest
        # of the bout (observation one-hot and reward), so recovery to guard is learned by the stand drill
        # instead of the lunge's own recovery reward. Lunges against a live dodger keep the old behavior.
        self.lunge_recover_as_stand = cfg["env"].get("lunge_recover_as_stand", False)
        # v24: lunges only ever started from the spawn pose, and a lunge launched after holding en garde
        # landed 18% (vs 98% from spawn, v23). With this probability a lunge bout against a still opponent
        # first holds the stand drill for a random lunge_guard_steps=[lo, hi] steps, then switches to the
        # lunge. Timeouts and the thrust-line capture count from the switch. 0 = off.
        self.lunge_guard_prob = cfg["env"].get("lunge_guard_prob", 0.0)
        self.lunge_guard_steps = cfg["env"].get("lunge_guard_steps", [10, 40])
        self._guard_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._guard_drill = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._guard_opp = torch.full((self.num_envs,), D_STAND, dtype=torch.long, device=self.device)
        # v25: exchanges (dodge bouts, lunges against a live dodger) begin in en garde. With this probability
        # BOTH fencers hold the stand drill for a random exchange_guard_steps=[lo, hi] steps, then switch on
        # the same step to their exchange drills. The exchange window counts from the switch. 0 = off.
        self.exchange_guard_prob = cfg["env"].get("exchange_guard_prob", 0.0)
        self.exchange_guard_steps = cfg["env"].get("exchange_guard_steps", [20, 40])
        # v26: exchange bouts spawn at a random half-distance in [lo, hi] instead of strike_spawn_half_dist
        # (v25 survived 94% by walking back from ~2 m). Stationary lunges keep theirs. Empty = off.
        self.exchange_spawn_half_dist = cfg["env"].get("exchange_spawn_half_dist", [])
        # v26: the dodge also pays for keeping its guard: sword term of the en-garde reward, and the right
        # foot staying ahead (v25 dropped the sword and walked back crossing its feet). 0 = off.
        self.dodge_guard_w = cfg["env"].get("dodge_guard_w", 0.0)
        # v27: chained exchanges. Every exchange bout runs: en-garde lead-in -> exchange 1 -> both stand for
        # chain_mid_steps=[lo, hi] -> roles swap (lunger dodges, dodger lunges) -> exchange 2. Touches in
        # exchange 1 are scored but do not end the bout; exchange 2 ends as before. Each fencer's touch
        # counts once per exchange (the dodger's -imhit penalty and survive bonus use a latch). Needs
        # exchange_guard_prob=1 and lunge_two_phase. False = off.
        self.chain_exchanges = cfg["env"].get("chain_exchanges", False)
        self.chain_mid_steps = cfg["env"].get("chain_mid_steps", [30, 45])
        self._chain_phase = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._exch_bout = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._touched = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)  # [:, i]: agent i hit this exchange
        # v27: during an exchange bout's stand lead-ins, pay for holding a fencing distance (root-to-root,
        # stand_gap_band=[lo, hi] m, the v25 gap at the switch). v26 walked in to ~1 m. 0 = off.
        self.stand_gap_w = cfg["env"].get("stand_gap_w", 0.0)
        self.stand_gap_band = cfg["env"].get("stand_gap_band", [1.3, 1.8])
        # v28: in an exchange, the lunger's drill becomes `stand` once it touches or after exch_lunge_max_steps
        # steps (v27's missed lunges kept reaching for the whole 28-step window). The switch is in the drill
        # one-hot, so the policy can see it. 0 = off.
        self.exch_lunge_max_steps = cfg["env"].get("exch_lunge_max_steps", 0)
        self._exch_active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)  # inside an exchange window
        # v28: advance/retreat in en-garde form. footwork_form_w blends in 0.5*split + 0.5*sword (the stand's
        # en-garde terms) minus the rear-foot-ahead penalty (feet crossing); the speed target becomes
        # footwork_speed. The advance stops paying for speed inside advance_stop_gap m (stillness instead),
        # so it no longer walks into the opponent. 0 = off.
        self.footwork_form_w = cfg["env"].get("footwork_form_w", 0.0)
        self.footwork_speed = cfg["env"].get("footwork_speed", 1.0)
        self.advance_stop_gap = cfg["env"].get("advance_stop_gap", 0.0)
        # v29: "gated" = form only pays while moving: 0.8*speed*(0.5 + 0.5*form) + 0.2*facing (standing still in
        # form earned 0.4*form under v28's additive blend, so advance/retreat stopped moving). "add" = v28.
        self.footwork_form_mode = cfg["env"].get("footwork_form_mode", "add")
        # v29: an exchange lunger that reaches exch_lunge_max_steps WITHOUT touching gets 0 reward for the rest
        # of the exchange (in v28 it was switched to stand and paid ~1/step, more than lunging).
        self.exch_lunge_miss_zero = cfg["env"].get("exch_lunge_miss_zero", False)
        self._lunge_missed = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)
        # v29: frozen stand. Path to a drills checkpoint; whenever a fencer's drill is `stand` (lead-ins, between
        # exchanges, after a lunge, standalone), its action comes from that checkpoint's stand drill instead of
        # the learner/opponent network. The learner's own stand output then has no effect. "" = off.
        self.frozen_stand_checkpoint = cfg["env"].get("frozen_stand_checkpoint", "")
        self._frozen_stand = None
        # v30: in an exchange, the lunge ends when the lunger's FRONT (right) foot lands after leaving the floor,
        # plus lunge_land_grace steps for the blade to arrive (an early tap of the foot counts: that is on the
        # lunger). It also ends on a touch, or if the foot never lifts by lunge_lift_deadline. A lunge that ends
        # without a touch is a miss (see exch_lunge_miss_zero). Replaces the fixed exch_lunge_max_steps cap.
        self.lunge_end_on_land = cfg["env"].get("lunge_end_on_land", False)
        self.lunge_land_grace = cfg["env"].get("lunge_land_grace", 2)
        self.lunge_lift_deadline = cfg["env"].get("lunge_lift_deadline", 10)
        # the foot counts as lifted only once the right toe is lunge_lift_height m above its height at the start of
        # the exchange: contact force alone flickers (v24: 85 "landings" by step 6 with a 9 mm median toe rise).
        self.lunge_lift_height = cfg["env"].get("lunge_lift_height", 0.08)
        self._rf_z0 = torch.zeros(self.num_envs, 2, device=self.device)
        self._rf_lifted = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)
        self._lunge_land_t = torch.full((self.num_envs, 2), -1, dtype=torch.long, device=self.device)
        # v30: exchange-distance curriculum. Exchange bouts spawn at gap exch_dist + U(-jitter, jitter); every ~epoch
        # (32 reward steps) exch_dist moves exch_dist_step m up if the exchange-1 lunge hit rate over the last
        # exch_dist_window exchanges is above exch_dist_target, down otherwise, within exch_dist_bounds.
        self.exch_dist_curriculum = cfg["env"].get("exch_dist_curriculum", False)
        self.exch_dist = float(cfg["env"].get("exch_dist_init", 2.0))
        self.exch_dist_bounds = cfg["env"].get("exch_dist_bounds", [1.6, 2.4])
        self.exch_dist_step = cfg["env"].get("exch_dist_step", 0.005)
        self.exch_dist_window = int(cfg["env"].get("exch_dist_window", 100))
        self.exch_dist_target = cfg["env"].get("exch_dist_target", 0.5)
        self.exch_dist_jitter = cfg["env"].get("exch_dist_jitter", 0.15)
        self._exch_outcomes = torch.full((self.exch_dist_window,), -1.0, device=self.device)   # -1 = empty
        self._exch_ptr = 0
        self._curr_n = 0
        self._lunger_is_learner = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._lunge_hit = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)  # touched DURING its lunge
        self._lstat = torch.zeros(5, device=self.device)   # land_sum, land_n, no_lift, touch, ended (on-GPU, no sync)
        # v30: sharper speed shaping for advance/retreat when footwork form is on: exp(-k * shortfall^2), was k=4.
        self.footwork_speed_k = cfg["env"].get("footwork_speed_k", 4.0)
        # v31: every bout is a chain of paired-drill segments (see CHAIN_TEMPLATES / CHAIN_NEXT). Scripted templates
        # with probability chain_template_p, annealed linearly from chain_template_p[0] to [1] over
        # chain_template_anneal_epochs; otherwise a random chain of 3-6 segments starting from stand/stand.
        # Segment lengths: lead-in stand chain_lead_steps, later stands chain_stand_steps, footwork chain_footwork_steps;
        # an exchange (lunge/dodge) ends when the lunge ends (front-foot landing + grace, touch, or no lift) or at
        # exchange_episode_length. Touches are scored and the bout continues, except lunge/lunge: the first touch ends
        # the bout (touched fencer -dodge_imhit_w), and it also ends when both lunges are over. Crossing an END line
        # of the strip = -dodge_imhit_w and ends the bout; a side line just ends it. The dodge's survive bonus is paid
        # when the lunge ends without touching it. Only exchanges entered straight from stand/stand feed the distance
        # curriculum. Bouts spawn at the curriculum distance in the middle of the strip. False = off (older recipes).
        self.chain_mode = cfg["env"].get("chain_mode", False)
        self.chain_template_p = cfg["env"].get("chain_template_p", [0.7, 0.5])
        self.chain_template_anneal_epochs = cfg["env"].get("chain_template_anneal_epochs", 3000)
        self.chain_lead_steps = cfg["env"].get("chain_lead_steps", [20, 40])
        self.chain_stand_steps = cfg["env"].get("chain_stand_steps", [20, 45])
        self.chain_footwork_steps = cfg["env"].get("chain_footwork_steps", [15, 45])
        self.chain_force_template = cfg["env"].get("chain_force_template", "")   # eval: a CHAIN_TEMPLATE_CODES name
        # v32 rehearsal: in chain mode, this fraction of episodes is a single isolated drill instead (the pre-chain
        # episode types: drill_probs, en-garde lead-ins, frozen-stand opponent or a live dodger/lunger), so chain
        # training doesn't erode the individual drills. Chain-only rules (segments, lunge/lunge, end-line penalty,
        # survive-at-lunge-end) skip these envs; they end by the old per-drill rules.
        self.chain_single_p = float(cfg["env"].get("chain_single_p", 0.0))
        # v33: delayed dodger. In every lunge-vs-dodge exchange (chains and rehearsal) the dodger holds en garde (stand
        # drill, stand reward) for the first d steps of the lunge, then dodges. d is sampled per exchange from
        # dodge_delay by stochastic rounding. With dodge_delay_curriculum, d moves dodge_delay_step per ~epoch toward
        # a dodge_delay_target first-exchange lunge hit rate (same 100-exchange window as the distance curriculum):
        # lunge hitting too often -> earlier dodge, too rarely -> later dodge. Needs exch_dist_curriculum on (it owns
        # the outcome window); a step of 0 keeps d fixed (eval).
        self.dodge_delay = float(cfg["env"].get("dodge_delay_init", 0.0))
        self.dodge_delay_curriculum = cfg["env"].get("dodge_delay_curriculum", False)
        self.dodge_delay_step = float(cfg["env"].get("dodge_delay_step", 0.05))
        self.dodge_delay_bounds = cfg["env"].get("dodge_delay_bounds", [0.0, 15.0])
        self.dodge_delay_target = float(cfg["env"].get("dodge_delay_target", 0.4))
        self._dodge_hold = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)      # steps this exchange
        self._dodge_held = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)   # agent i is holding
        # v34: counter-hit (riposte). In chains, when a dodge survives (the lunge ended without touching the dodger),
        # the next segment is the dodger's riposte: roles swap at once (inserted into the chain, or the next segment
        # already is that counter-lunge), with no delayed dodger. If the riposte touches, the riposting fencer (the
        # earlier dodger) gets counter_hit_bonus on top of the usual lunge reward. A riposte that is itself dodged
        # does not trigger another one. Survive bonus stays (dodge_survive_bonus, lowered in the v34 recipe).
        self.counter_riposte = cfg["env"].get("counter_riposte", False)
        self.counter_hit_bonus = float(cfg["env"].get("counter_hit_bonus", 0.0))
        self._riposte = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)          # current seg is a riposte
        self._riposte_pending = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)  # next seg will be one
        self._is_single = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._chain_rng = __import__("random").Random(int(cfg.get("seed", 0)) + 1234)
        self._seg = torch.zeros(self.num_envs, CHAIN_MAX_SEGS, dtype=torch.long, device=self.device)
        self._seg_len = torch.zeros(self.num_envs, CHAIN_MAX_SEGS, dtype=torch.long, device=self.device)
        self._seg_n = torch.ones(self.num_envs, dtype=torch.long, device=self.device)
        self._seg_idx = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._seg_tmpl = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._chain_done = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._exch_from_stand = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._pair_gap0 = torch.zeros(self.num_envs, device=self.device)
        self._endline_pen = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)  # end-line -20 paid once
        self._chain_calls = 0
        self._chain_flush_n = 0
        # W&B accumulators (on GPU): see _chain_flush
        self._cstat = {k: torch.zeros((), device=self.device) for k in (
            "done", "fall_S", "fall_foot", "fall_exch", "oob_end", "oob_side",
            "ll_n", "ll_learner_hit", "ll_opp_hit", "ll_double", "ll_none",
            "gap_n", "gap0_sum", "gap1_sum", "survive_paid",
            "rip_n", "rip_hit", "rip_opp_n", "rip_opp_hit", "surv_opp")}
        self._cstat_t = torch.zeros(len(CHAIN_TEMPLATE_CODES), 3, device=self.device)  # per template: started, exch ended, lunger hit
        # v22: penalty for the rear (left) foot ahead of the front foot, full at 0.2 m (0 = off).
        self.engarde_lfoot_fwd_w = cfg["env"].get("engarde_lfoot_fwd_w", 0.0)
        # v35: anti-shuffle. planted_slip_v > 0: the en-garde 'planted' term pays for a foot on the ground only while
        # it isn't sliding: contact (> 50 N) * exp(-(slip / planted_slip_v)^2), slip = fastest horizontal speed of that
        # foot's ankle/toe bodies that touch the ground (> 25 N). Before, contact alone paid, so scooting a foot along
        # the floor kept full credit while a real step lost it (probe: ~60% of stand foot motion was slip/micro-hops).
        # dodge_slip_w: per-step dodge cost = w * mean over feet of clamp(slip / 0.3 m/s, 0, 1). 0 = off (old).
        self.planted_slip_v = float(cfg["env"].get("planted_slip_v", 0.0))
        self.dodge_slip_w = float(cfg["env"].get("dodge_slip_w", 0.0))
        # v22: what a non-live ("frozen") opponent does. "zero" = Z=0, the PULSE prior mean (v21 and
        # earlier); it topples in ~55% of jittered 175-step bouts (ENV_AUDIT E8). "stand" = let the synced
        # snapshot of the learner act with the stand (en garde) drill, which it is already conditioned on.
        self.frozen_opp_policy = cfg["env"].get("frozen_opp_policy", "zero")
        assert self.frozen_opp_policy in ("zero", "stand")
        # v22: shorter timeout for advance / retreat / stand (0 = use episode_length). They are just
        # walking; a 175-step advance also walks into (and can knock over) the opponent.
        self.footwork_episode_length = cfg["env"].get("footwork_episode_length", 0)
        # v22: end the bout when either fencer's head drops below fall_head_height, after warmup and in test
        # too (ENV_AUDIT E4). Not the upstream any-body < 0.15 m rule: with v21 that ended 209 of 216 bouts
        # with both heads above 0.6 m (a lunging knee or the free hand near the floor), which in a dodge bout
        # would also cost the dodger its survive bonus for the lunger's knee.
        self.fall_termination = cfg["env"].get("fall_termination", False)
        self.fall_head_height = cfg["env"].get("fall_head_height", 0.5)
        # Non-sword arm chain (sword is on R_Hand). Penalize ANY of shoulder/elbow/hand coming
        # forward, so the agent can't game a hand-only penalty by tucking the hand into the armpit
        # while the elbow still juts forward. In fencing the whole free arm stays behind.
        self._left_arm_ids = self._build_key_body_ids_tensor(["L_Shoulder", "L_Elbow", "L_Hand"])
        self.arm_back_w = cfg["env"].get("arm_back_pen", 0.0)

        # Per-env drill assignment. Agent 0 = learner drill, agent 1 = opponent drill.
        self.drill_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.opp_drill_ids = torch.full((self.num_envs,), D_STAND, dtype=torch.long, device=self.device)
        self.opp_frozen = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        # Two-phase lunge: True once the learner's lunge has landed this episode. After
        # that the lunge env switches from the strike reward to a recovery/stand reward
        # (return to a balanced en-garde) — which only a real foot-forward lunge can do,
        # so requiring recovery pressures the agent off the hand-reach-and-topple.
        self._lunge_landed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # Sampling distribution over drills, e.g. +env.drill_probs=[1,1,1,1,1,0] for phase A (no dodge)
        drill_probs = cfg["env"].get("drill_probs", [1.0] * NUM_DRILLS)
        self.drill_probs = torch.tensor(drill_probs, dtype=torch.float, device=self.device)
        assert len(drill_probs) == NUM_DRILLS

        # Phase C: resample each env's drill every N steps WITHIN an episode (0 = off).
        # Forces the policy to chain skills (e.g. advance -> stand) without losing
        # balance at the transition, and pre-trains for the strategy net's switches.
        self.drill_switch_interval = cfg["env"].get("drill_switch_interval", 0)

        # The lunge "thrust line" is captured this many steps into the episode, so
        # the agent has time to orient/choose a target before the reference is set
        # (agents spawn with the sword pointing at the ground).
        self.sword_ref_step = cfg["env"].get("sword_ref_step", 15)

        # Optional shorter episode cap for the strike drills (lunge_upper/groin/dodge).
        # 0 => use the global episode length. e.g. +env.strike_episode_length=50 makes
        # lunge envs time out fast so the agent must commit to a lunge instead of a
        # slow walk-in. This is per-env in the SHARED net — no separate training run.
        self.strike_episode_length = cfg["env"].get("strike_episode_length", 0)
        # Exchange window (v20): dodge bouts and lunge-vs-live-dodger bouts end after this many steps
        # instead of strike_episode_length. Short enough that the dodger can only take ~one explosive
        # step (it walked back 2.7 m in 70 steps), long enough that a full-speed lunge on a still
        # target lands (99.9% by step 28). Stationary lunges keep strike_episode_length (recovery).
        # 0 = off (use strike_episode_length for all strike drills).
        self.exchange_episode_length = cfg["env"].get("exchange_episode_length", 0)
        # Spawn half-distance for strike drills (each agent at +/- this along y).
        # 0.875 => 1.75 m apart, ~lunge range. Tune together with strike_episode_length:
        # closer spawn + shorter episode forces a pure lunge.
        self.strike_spawn_half_dist = cfg["env"].get("strike_spawn_half_dist", 0.875)
        # All lunge reward weights in one dict (see DEFAULT_LUNGE_WEIGHTS). Override a
        # subset via +env.lunge_weights="{posture:0.3,split:0.5}"; unspecified keys keep
        # their defaults. Replaces the old per-weight flags (lunge_posture_weight, etc.).
        self.lunge_w = {**DEFAULT_LUNGE_WEIGHTS, **cfg["env"].get("lunge_weights", {})}
        # Two-phase lunge (v5+): episode does NOT end on the lunge hit; it switches to a
        # recovery/stand reward. Set False to reproduce v4-and-earlier behavior where the
        # lunge episode ended immediately on the hit. Logged to W&B config per run.
        self.lunge_two_phase = cfg["env"].get("lunge_two_phase", True)
        # DUELING DODGE (v10): the dodge drill becomes a real exchange. The learner both LUNGES
        # (dense offense = the lunge reward) AND must avoid the opponent's lunge (sparse -im_hit);
        # dodging EMERGES from not eating the counter (no farmable distance reward). Warm-start
        # from a policy that can already lunge so the opponent is a real threat from step 0.
        self.dodge_duel = cfg["env"].get("dodge_duel", False)
        self.dodge_imhit_w = cfg["env"].get("dodge_imhit_w", 5.0)   # got-hit penalty weight
        self.dodge_spawn_jitter = cfg["env"].get("dodge_spawn_jitter", 0.0)  # +/- m on spawn gap
        # Two-sided self-play: fraction of LUNGE episodes in which the opponent actively DODGES (the
        # live, synced snapshot) instead of standing still (Z=0). Before this, the lunge only ever
        # practiced on a stationary target, so it never learned to track and any sidestep beat it.
        # The rest stay stationary so basic accuracy is kept. 0 = old behavior (always stationary).
        self.lunge_vs_dodge_prob = cfg["env"].get("lunge_vs_dodge_prob", 0.0)
        # per-env duel offense target (False=upper, True=groin): randomized so the counter isn't
        # always the high thrust and both engage-high / engage-low get trained.
        self._duel_target = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # PURE defensive dodge (v12): no offense (riposte = strategy composing dodge->lunge).
        # reward = 0.2*facing + parry(sparse, blades touch) - imhit - rear(left)-foot-back penalty,
        # so the defense is a parry/slip in place, not a retreat.
        self.dodge_pure = cfg["env"].get("dodge_pure", False)
        self.dodge_evade_w = cfg["env"].get("dodge_evade_w", 1.0)        # reward keeping opp tip off my targets
        self.dodge_evade_gate = cfg["env"].get("dodge_evade_gate", 1.5)  # ...only when opp root within this range
        self.dodge_footback_w = cfg["env"].get("dodge_footback_w", 0.5)  # rear-foot-retreat penalty
        # v15 OFF-THE-LINE dodge (takes priority over dodge_pure when set): reward the
        # perpendicular offset of the body from the opponent's THRUST LINE (hand->tip), a dense
        # slip gradient that avoid_r lacks (avoid_r = "tip far from body" is high by default at
        # range, so it never pays for the actual slip). Closing is NOT penalized. Gated on range.
        self.dodge_offline = cfg["env"].get("dodge_offline", False)
        self.dodge_offline_scale = cfg["env"].get("dodge_offline_scale", 0.4)  # meters of offset for full reward
        # Beyond the evade gate (opponent out of range) pay this constant offline value instead of 0, so
        # merely closing the distance no longer unlocks reward (v15 paid 0.18/step out of range vs 0.82
        # inside it, which drove the dodger forward). 0.0 = v15 behavior.
        self.dodge_far_value = cfg["env"].get("dodge_far_value", 0.0)
        # Explicit WIN for the dodge: bonus on the step the dodge episode times out without being hit
        # (the only explicit outcome before was the -dodge_imhit_w loss). 0.0 = v15 behavior.
        self.dodge_survive_bonus = cfg["env"].get("dodge_survive_bonus", 0.0)
        self._left_foot_anchor_list = [torch.zeros((self.num_envs, 2), device=self.device)
                                       for _ in range(self.num_agents)]

        self._prev_head_pos_list = [torch.zeros([self.num_envs, 3], device=self.device, dtype=torch.float)
                                    for _ in range(self.num_agents)]
        # Sword-tip position last frame, for the lunge thrust-speed reward.
        self._prev_sword_tip_list = [torch.zeros([self.num_envs, 3], device=self.device, dtype=torch.float)
                                     for _ in range(self.num_agents)]
        # Sword direction (hand->tip) captured at episode start. The lunge rewards
        # keeping the sword aligned to this "thrust line" so a straight thrust
        # scores high while a slash (which rotates the blade) does not.
        self._sword_dir_0_list = [torch.zeros([self.num_envs, 3], device=self.device, dtype=torch.float)
                                  for _ in range(self.num_agents)]

    def get_task_obs_size(self):
        obs_size = super().get_task_obs_size()
        if self._enable_task_obs:
            obs_size += NUM_DRILLS
        return obs_size

    def _foot_slip(self, i, ids):
        """v35: horizontal speed (m/s) of this foot's bodies that touch the ground (> 25 N), max over ankle/toe; 0 if
        neither touches (a foot in the air isn't sliding)."""
        on = self._contact_forces_list[i][:, ids].norm(dim=-1) > 25
        v = self._rigid_body_vel_list[i][:, ids, 0:2].norm(dim=-1)
        return (v * on.float()).max(-1).values

    def _hold_dodgers(self, ids):
        """v33: for these envs (an exchange just started), any fencer whose drill is dodge holds en garde for a sampled
        number of steps (_release_dodgers switches it back)."""
        if len(ids) == 0 or self.dodge_delay <= 0:
            return
        fl = int(self.dodge_delay); fr = self.dodge_delay - fl
        hold = fl + (torch.rand(len(ids), device=self.device) < fr).long()
        self._dodge_hold[ids] = hold
        for i, dids in ((0, self.drill_ids), (1, self.opp_drill_ids)):
            m = (dids[ids] == D_DODGE) & (hold > 0)
            self._dodge_held[ids, i] = m
            sub = ids[m]
            dids[sub] = D_STAND

    def _release_dodgers(self):
        rel = self._dodge_held & (self._local_progress() >= self._dodge_hold)[:, None]
        if rel.any():
            self.drill_ids[rel[:, 0]] = D_DODGE
            self.opp_drill_ids[rel[:, 1]] = D_DODGE
            self._dodge_held &= ~rel

    def _apply_frozen_stand(self, actions):
        """v29+: wherever a fencer's drill is stand, replace its Z action with the frozen stand checkpoint's
        (frozen_stand_checkpoint; off when empty). Stopgap: from drills v32 the stand should be trained instead."""
        if not self.frozen_stand_checkpoint:
            return actions
        if self._frozen_stand is None:
            from phc.train_fencing_strategy import FrozenLowLevelPolicy   # lazy: that module imports this one
            self._frozen_stand = FrozenLowLevelPolicy(self.frozen_stand_checkpoint, NUM_DRILLS, device=self.device)
        actions = actions.clone()
        N = self.num_envs
        for i, ids in ((0, self.drill_ids), (1, self.opp_drill_ids)):
            m = ids == D_STAND
            if m.any():
                a = self._frozen_stand(self.obs_buf[i * N:(i + 1) * N][m], ids[m])
                actions[i * N:(i + 1) * N][m] = a.to(actions.dtype)
        self._frozen_stand_frac = (self.drill_ids == D_STAND).float().mean()
        return actions

    def _compute_task_obs(self, env_ids=None):
        obs_list = super()._compute_task_obs(env_ids)
        if env_ids is None:
            env_ids = self.env_ids_all
        oh_learner = F.one_hot(self.drill_ids[env_ids], NUM_DRILLS).float()
        oh_opp = F.one_hot(self.opp_drill_ids[env_ids], NUM_DRILLS).float()
        return [torch.cat([obs_list[0], oh_learner], dim=-1),
                torch.cat([obs_list[1], oh_opp], dim=-1)]

    def _resample_drills(self, env_ids):
        if self.chain_mode:
            single = torch.rand(len(env_ids), device=self.device) < self.chain_single_p
            self._is_single[env_ids] = single
            c_ids, s_ids = env_ids[~single], env_ids[single]
            if len(c_ids) > 0:
                self._resample_chain(c_ids)
            if len(s_ids) > 0:
                # park the chain state of rehearsal envs (never advanced: _chain_advance skips them)
                self._seg[s_ids] = SEG_S
                self._seg_idx[s_ids] = 0
                self._seg_n[s_ids] = 1
                self._chain_done[s_ids] = False
                self._endline_pen[s_ids] = False
                self._exch_from_stand[s_ids] = False
                self._resample_single(s_ids)
            return
        self._resample_single(env_ids)

    def _resample_single(self, env_ids):
        """One isolated drill per episode (every pre-v31 recipe; v32 rehearsal episodes in chain mode)."""
        n = len(env_ids)
        new_drills = torch.multinomial(self.drill_probs, n, replacement=True)
        self.drill_ids[env_ids] = new_drills
        self._duel_target[env_ids] = torch.rand(n, device=self.device) < 0.5   # duel offense: upper/groin

        opp = torch.full((n,), D_STAND, dtype=torch.long, device=self.device)
        dodge_mask = new_drills == D_DODGE
        lunge_choice = torch.where(torch.rand(n, device=self.device) < 0.5,
                                   torch.tensor(D_LUNGE_UPPER, device=self.device),
                                   torch.tensor(D_LUNGE_GROIN, device=self.device))
        opp[dodge_mask] = lunge_choice[dodge_mask]
        # two-sided self-play: some lunge episodes face a live dodging opponent
        lunge_mask = (new_drills == D_LUNGE_UPPER) | (new_drills == D_LUNGE_GROIN)
        vs_dodge = lunge_mask & (torch.rand(n, device=self.device) < self.lunge_vs_dodge_prob)
        opp[vs_dodge] = D_DODGE
        self.opp_drill_ids[env_ids] = opp
        self.opp_frozen[env_ids] = ~(dodge_mask | vs_dodge)
        self._exch_bout[env_ids] = dodge_mask | vs_dodge
        self._chain_phase[env_ids] = 0
        self._touched[env_ids] = False
        self._exch_active[env_ids] = False
        self._lunge_missed[env_ids] = False
        self._rf_lifted[env_ids] = False
        self._lunge_land_t[env_ids] = -1
        self._lunge_hit[env_ids] = False
        self._dodge_held[env_ids] = False

        # Strike drills (lunge_upper/groin/dodge) spawn IN RANGE (1.5 m apart) so
        # the proximity/hit reward is reachable; otherwise the agent farms the
        # thrust term by waving the sword in place from 3 m away. Footwork/locomotion
        # drills keep the default 1.5 half-distance (3 m apart).
        in_range = (new_drills == D_LUNGE_UPPER) | (new_drills == D_LUNGE_GROIN) | (new_drills == D_DODGE)
        self._spawn_half_dist[env_ids] = torch.where(
            in_range, torch.full_like(self._spawn_half_dist[env_ids], self.strike_spawn_half_dist),
            torch.full_like(self._spawn_half_dist[env_ids], 1.5))
        # slight spawn-gap randomization for strike drills so the duel can't memorize one fixed
        # timing/exchange (only the gap; both agents stay symmetric about the centerline).
        if self.dodge_spawn_jitter > 0:
            jit = (torch.rand(n, device=self.device) * 2 - 1) * self.dodge_spawn_jitter
            self._spawn_half_dist[env_ids] = torch.where(
                in_range, (self._spawn_half_dist[env_ids] + jit).clamp_min(0.3),
                self._spawn_half_dist[env_ids])
        if len(self.exchange_spawn_half_dist) > 0:
            lo, hi = self.exchange_spawn_half_dist
            exch_ids = env_ids[dodge_mask | vs_dodge]
            self._spawn_half_dist[exch_ids] = lo + (hi - lo) * torch.rand(len(exch_ids), device=self.device)
        # v30 distance curriculum (after every other spawn-distance rule, so nothing overwrites it)
        if self.exch_dist_curriculum:
            exch_ids = env_ids[dodge_mask | vs_dodge]
            g = self.exch_dist + (torch.rand(len(exch_ids), device=self.device) * 2 - 1) * self.exch_dist_jitter
            self._spawn_half_dist[exch_ids] = g / 2
        # en garde before the lunge (spawn stays in lunge range, set above from new_drills)
        self._guard_steps[env_ids] = 0
        if self.lunge_guard_prob > 0:
            lo, hi = self.lunge_guard_steps
            guard = lunge_mask & ~vs_dodge & (torch.rand(n, device=self.device) < self.lunge_guard_prob)
            g_ids = env_ids[guard]
            self._guard_steps[g_ids] = torch.randint(lo, hi + 1, (len(g_ids),), device=self.device)
            self._guard_drill[g_ids] = new_drills[guard]
            self._guard_opp[g_ids] = opp[guard]
            self.drill_ids[g_ids] = D_STAND
        if self.exchange_guard_prob > 0:
            lo, hi = self.exchange_guard_steps
            guard = (dodge_mask | vs_dodge) & (torch.rand(n, device=self.device) < self.exchange_guard_prob)
            g_ids = env_ids[guard]
            self._guard_steps[g_ids] = torch.randint(lo, hi + 1, (len(g_ids),), device=self.device)
            self._guard_drill[g_ids] = new_drills[guard]
            self._guard_opp[g_ids] = opp[guard]
            self.drill_ids[g_ids] = D_STAND
            self.opp_drill_ids[g_ids] = D_STAND
            self.opp_frozen[g_ids] = True

    # ------------------------------------------------------------------ v31 chained bouts
    def _make_chain(self, templ_p):
        """One chain for one env: (template code index, [segment codes], [segment lengths])."""
        r = self._chain_rng
        if self.chain_force_template:
            name = self.chain_force_template
            if name == "random":
                return self._make_random_chain(CHAIN_TEMPLATE_CODES.index("random"))
            segs = list(CHAIN_TEMPLATES.get(name) or CHAIN_EVAL_TEMPLATES[name])
            code = CHAIN_TEMPLATE_CODES.index(name)
        elif r.random() < templ_p:
            name = r.choice(list(CHAIN_TEMPLATES))
            segs = list(CHAIN_TEMPLATES[name]); code = CHAIN_TEMPLATE_CODES.index(name)
        else:
            return self._make_random_chain(CHAIN_TEMPLATE_CODES.index("random"))
        if r.random() < 0.5:
            segs = [SEG_MIRROR[x] for x in segs]
        return code, segs, self._seg_lengths(segs)

    def _make_random_chain(self, code):
        r = self._chain_rng
        segs = [SEG_S]
        total = r.randint(3, 6)
        while len(segs) < total:
            opts = CHAIN_NEXT[segs[-1]]
            w = [0.5 if o == SEG_LL else 1.0 for o in opts]
            nxt = r.choices(opts, weights=w)[0]
            segs.append(nxt)
            if nxt == SEG_LL:
                break
        return code, segs, self._seg_lengths(segs)

    def _seg_lengths(self, segs):
        r = self._chain_rng; out = []
        for k, sg in enumerate(segs):
            if sg == SEG_S:
                lo, hi = self.chain_lead_steps if k == 0 else self.chain_stand_steps
            elif sg in (SEG_AR, SEG_RA):
                lo, hi = self.chain_footwork_steps
            else:
                lo, hi = 0, 0          # exchanges end on their own (lunge end) or at exchange_episode_length
            out.append(r.randint(lo, hi))
        return out

    def _resample_chain(self, env_ids):
        n = len(env_ids)
        a = self.chain_template_p
        frac = min(1.0, (self._chain_calls / 32.0) / max(1, self.chain_template_anneal_epochs))
        templ_p = a[0] + (a[1] - a[0]) * frac
        seg = torch.zeros(n, CHAIN_MAX_SEGS, dtype=torch.long); sl = torch.zeros(n, CHAIN_MAX_SEGS, dtype=torch.long)
        sn = torch.zeros(n, dtype=torch.long); tc = torch.zeros(n, dtype=torch.long)
        for j in range(n):
            code, segs, lens = self._make_chain(templ_p)
            seg[j, :len(segs)] = torch.tensor(segs); sl[j, :len(segs)] = torch.tensor(lens)
            sn[j] = len(segs); tc[j] = code
        self._seg[env_ids] = seg.to(self.device); self._seg_len[env_ids] = sl.to(self.device)
        self._seg_n[env_ids] = sn.to(self.device); self._seg_tmpl[env_ids] = tc.to(self.device)
        self._seg_idx[env_ids] = 0
        self._chain_done[env_ids] = False
        self._endline_pen[env_ids] = False
        self._riposte_pending[env_ids] = False
        self._cstat_t[:, 0] += torch.bincount(tc.to(self.device), minlength=len(CHAIN_TEMPLATE_CODES)).float()
        # flags of the older recipes stay off in chain mode
        self._exch_bout[env_ids] = False
        self._chain_phase[env_ids] = 0
        self._duel_target[env_ids] = torch.rand(n, device=self.device) < 0.5
        # every bout starts at the curriculum distance, in the middle of the strip
        g = self.exch_dist + (torch.rand(n, device=self.device) * 2 - 1) * self.exch_dist_jitter
        self._spawn_half_dist[env_ids] = g / 2
        self._chain_enter(env_ids, at_reset=True)

    def _chain_enter(self, ids, at_reset=False):
        """Start segment _seg_idx[ids] for these envs: set both drills and reset per-segment state."""
        if len(ids) == 0:
            return
        code = self._seg[ids, self._seg_idx[ids]]
        m = len(ids)
        rl = torch.where(torch.rand(m, device=self.device) < 0.5, torch.tensor(D_LUNGE_UPPER, device=self.device),
                         torch.tensor(D_LUNGE_GROIN, device=self.device))
        rl2 = torch.where(torch.rand(m, device=self.device) < 0.5, torch.tensor(D_LUNGE_UPPER, device=self.device),
                          torch.tensor(D_LUNGE_GROIN, device=self.device))
        full = lambda v: torch.full((m,), v, dtype=torch.long, device=self.device)
        d0 = full(D_STAND); d1 = full(D_STAND)
        d0 = torch.where(code == SEG_AR, full(D_ADVANCE), d0); d1 = torch.where(code == SEG_AR, full(D_RETREAT), d1)
        d0 = torch.where(code == SEG_RA, full(D_RETREAT), d0); d1 = torch.where(code == SEG_RA, full(D_ADVANCE), d1)
        d0 = torch.where(code == SEG_LD, rl, d0); d1 = torch.where(code == SEG_LD, full(D_DODGE), d1)
        d0 = torch.where(code == SEG_DL, full(D_DODGE), d0); d1 = torch.where(code == SEG_DL, rl, d1)
        d0 = torch.where(code == SEG_LL, rl, d0); d1 = torch.where(code == SEG_LL, rl2, d1)
        self.drill_ids[ids] = d0
        self.opp_drill_ids[ids] = d1
        self.opp_frozen[ids] = d1 == D_STAND
        self._dodge_held[ids] = False
        rip = self._riposte_pending[ids]
        self._riposte[ids] = rip
        self._riposte_pending[ids] = False
        self._hold_dodgers(ids[((code == SEG_LD) | (code == SEG_DL)) & ~rip])   # v33 delayed dodger (not in ripostes)
        # local progress counts from the segment start (lunge thrust capture, exchange window, lunge-end rule)
        self._guard_steps[ids] = 0 if at_reset else self.progress_buf[ids]
        exch = (code == SEG_LD) | (code == SEG_DL) | (code == SEG_LL)
        self._exch_active[ids] = exch
        self._touched[ids] = False
        self._lunge_missed[ids] = False
        self._rf_lifted[ids] = False
        self._lunge_land_t[ids] = -1
        self._lunge_hit[ids] = False
        self._lunge_landed[ids] = False
        self._lunger_is_learner[ids] = (code == SEG_LD) | (code == SEG_LL)
        prev = torch.where(self._seg_idx[ids] > 0, self._seg[ids, (self._seg_idx[ids] - 1).clamp_min(0)], full(SEG_S))
        self._exch_from_stand[ids] = exch & (prev == SEG_S)
        if at_reset:
            self._pair_gap0[ids] = 2 * self._spawn_half_dist[ids]   # chain E starts with footwork at the spawn gap
        else:
            rtoe = int(self._rfoot_ids[-1])
            for i in range(self.num_agents):
                self._sword_dir_0_list[i][ids] = 0.0
                self._rf_z0[ids, i] = self._rigid_body_pos_list[i][ids, rtoe, 2]
            r0 = self._humanoid_root_states_list[0][ids, :2]; r1 = self._humanoid_root_states_list[1][ids, :2]
            self._pair_gap0[ids] = (r1 - r0).norm(dim=-1)

    def _chain_advance(self):
        """After this step's rewards and lunge-end rule: end finished segments and start the next ones."""
        self._chain_calls += 1
        N = self.num_envs
        lp = self._local_progress()
        code = self._seg.gather(1, self._seg_idx[:, None]).squeeze(1)
        slen = self._seg_len.gather(1, self._seg_idx[:, None]).squeeze(1)
        live = ~self._chain_done & ~self._is_single
        exl = self.exchange_episode_length if self.exchange_episode_length > 0 else 28
        timed = (code == SEG_S) | (code == SEG_AR) | (code == SEG_RA)
        end_timed = timed & (lp >= slen)
        ld_end = (code == SEG_LD) & ((self.drill_ids == D_STAND) | (lp >= exl))
        dl_end = (code == SEG_DL) & ((self.opp_drill_ids == D_STAND) | (lp >= exl))
        ll_touch = (code == SEG_LL) & self._touched.any(-1)
        ll_end = (code == SEG_LL) & (((self.drill_ids == D_STAND) & (self.opp_drill_ids == D_STAND)) | (lp >= exl) | ll_touch)
        ex_end = live & (ld_end | dl_end)
        # dodge survived: the lunge ended without touching the dodger -> bonus on this step
        dodger = torch.where(code == SEG_LD, 1, 0)
        surv = ex_end & ~self._touched.gather(1, dodger[:, None]).squeeze(1)
        for i in range(self.num_agents):
            pay = surv & (dodger == i)
            self.rew_buf[i * N:(i + 1) * N] += self.dodge_survive_bonus * pay.float()
        self._cstat["survive_paid"] += (surv & (dodger == 0)).sum().float()
        self._cstat["surv_opp"] += (surv & (dodger == 1)).sum().float()
        # lunger outcome (touched before its lunge ended)
        lunger = torch.where(code == SEG_LD, 0, 1)
        lhit = self._lunge_hit.gather(1, lunger[:, None]).squeeze(1)
        if self.counter_riposte:
            # a riposte just ended: pay the riposting fencer if it touched
            rip_end = ex_end & self._riposte
            for i in range(self.num_agents):
                pay = rip_end & (lunger == i) & lhit
                self.rew_buf[i * N:(i + 1) * N] += self.counter_hit_bonus * pay.float()
            self._cstat["rip_n"] += (rip_end & (lunger == 0)).sum().float()
            self._cstat["rip_hit"] += (rip_end & (lunger == 0) & lhit).sum().float()
            self._cstat["rip_opp_n"] += (rip_end & (lunger == 1)).sum().float()
            self._cstat["rip_opp_hit"] += (rip_end & (lunger == 1) & lhit).sum().float()
            # a survived dodge (not itself a riposte) -> the dodger ripostes next
            M = CHAIN_MAX_SEGS
            nidx = self._seg_idx + 1
            want = surv & ~self._riposte & (nidx < M)
            mir = torch.where(code == SEG_LD, torch.full_like(code, SEG_DL), torch.full_like(code, SEG_LD))
            nci = nidx.clamp_max(M - 1)[:, None]
            nxt_code = self._seg.gather(1, nci).squeeze(1)
            ins = want & ~((nidx < self._seg_n) & (nxt_code == mir))
            if ins.any():
                k = torch.arange(M, device=self.device)[None, :]
                src = torch.where(k > nidx[:, None], k - 1, k)
                seg2 = self._seg.gather(1, src).scatter(1, nci, mir[:, None])
                len2 = self._seg_len.gather(1, src).scatter(1, nci, torch.zeros_like(mir)[:, None])
                self._seg = torch.where(ins[:, None], seg2, self._seg)
                self._seg_len = torch.where(ins[:, None], len2, self._seg_len)
                self._seg_n = torch.where(ins, (self._seg_n + 1).clamp_max(M), self._seg_n)
            self._riposte_pending |= want
        self._cstat_t[:, 1] += torch.bincount(self._seg_tmpl[ex_end], minlength=len(CHAIN_TEMPLATE_CODES)).float()
        self._cstat_t[:, 2] += torch.bincount(self._seg_tmpl[ex_end & lhit], minlength=len(CHAIN_TEMPLATE_CODES)).float()
        if self.exch_dist_curriculum:
            rec = ex_end & self._exch_from_stand
            ids = rec.nonzero(as_tuple=False).flatten()
            if len(ids) > 0:
                hit = lhit[ids].float()[-self.exch_dist_window:]
                slot = (self._exch_ptr + torch.arange(len(hit), device=self.device)) % self.exch_dist_window
                self._exch_outcomes[slot] = hit
                self._exch_ptr = int((self._exch_ptr + len(hit)) % self.exch_dist_window)
        # footwork pairs: gap at the start and end of the segment
        fw_end = live & end_timed & ((code == SEG_AR) | (code == SEG_RA))
        r0 = self._humanoid_root_states_list[0][:, :2]; r1 = self._humanoid_root_states_list[1][:, :2]
        gap = (r1 - r0).norm(dim=-1)
        self._cstat["gap_n"] += fw_end.sum().float()
        self._cstat["gap0_sum"] += (self._pair_gap0 * fw_end).sum()
        self._cstat["gap1_sum"] += (gap * fw_end).sum()
        # lunge/lunge ends the bout
        lle = live & ll_end
        t0, t1 = self._touched[:, 0], self._touched[:, 1]
        self._cstat["ll_n"] += lle.sum().float()
        self._cstat["ll_learner_hit"] += (lle & t0 & ~t1).sum().float()
        self._cstat["ll_opp_hit"] += (lle & t1 & ~t0).sum().float()
        self._cstat["ll_double"] += (lle & t0 & t1).sum().float()
        self._cstat["ll_none"] += (lle & ~t0 & ~t1).sum().float()
        # falls / leaving the strip, by segment type (these end the bout in _compute_reset). Exclusive categories,
        # in priority order: chain completed > fall > end line > side line.
        will_finish = lle | (live & ~lle & (end_timed | ex_end) & (self._seg_idx + 1 >= self._seg_n))
        live_x = live & ~will_finish
        head = self._head_id[0]
        fell = live_x & (torch.minimum(self._rigid_body_pos_list[0][:, head, 2], self._rigid_body_pos_list[1][:, head, 2]) < self.fall_head_height)
        exch_c = (code == SEG_LD) | (code == SEG_DL) | (code == SEG_LL)
        self._cstat["fall_S"] += (fell & (code == SEG_S)).sum().float()
        self._cstat["fall_foot"] += (fell & ((code == SEG_AR) | (code == SEG_RA))).sum().float()
        self._cstat["fall_exch"] += (fell & exch_c).sum().float()
        ys = torch.stack([self._humanoid_root_states_list[i][:, 1].abs() for i in range(self.num_agents)], -1).max(-1).values
        xs = torch.stack([self._humanoid_root_states_list[i][:, 0].abs() for i in range(self.num_agents)], -1).max(-1).values
        # count exits from the flag that actually ends the bout (self.out_bound, one step behind the positions)
        oob = live_x & ~fell & self.out_bound.bool()
        end_line = oob & (ys > float(self.bounding_box[3]))
        side_line = oob & ~end_line
        self._cstat["oob_end"] += end_line.sum().float()
        self._cstat["oob_side"] += side_line.sum().float()
        # advance to the next segment
        self._chain_done |= lle
        nxt = live & ~lle & (end_timed | ex_end)
        self._seg_idx = torch.where(nxt, self._seg_idx + 1, self._seg_idx)
        finished = nxt & (self._seg_idx >= self._seg_n)
        self._chain_done |= finished
        self._cstat["done"] += (finished | lle).sum().float()
        self._seg_idx = self._seg_idx.clamp_max(CHAIN_MAX_SEGS - 1)
        self._chain_enter((nxt & ~finished).nonzero(as_tuple=False).flatten())
        self._chain_flush()

    def _chain_flush(self):
        self._chain_flush_n += 1
        if self._chain_flush_n < 32:
            return
        self._chain_flush_n = 0
        if not hasattr(self, "_tb_scalars"):
            self._tb_scalars = {}
        c = {k: v.item() for k, v in self._cstat.items()}
        ended = c["done"] + c["fall_S"] + c["fall_foot"] + c["fall_exch"] + c["oob_end"] + c["oob_side"]
        tb = self._tb_scalars
        a = self.chain_template_p
        frac = min(1.0, (self._chain_calls / 32.0) / max(1, self.chain_template_anneal_epochs))
        tb["chain/template_p"] = a[0] + (a[1] - a[0]) * frac
        if ended > 0:
            tb["chain/completed_frac"] = c["done"] / ended
            for k in ("fall_S", "fall_foot", "fall_exch", "oob_end", "oob_side"):
                tb[f"chain/end_{k}_frac"] = c[k] / ended
        if c["gap_n"] > 0:
            tb["chain/pair_gap_start"] = c["gap0_sum"] / c["gap_n"]
            tb["chain/pair_gap_end"] = c["gap1_sum"] / c["gap_n"]
            tb["chain/pair_gap_change"] = (c["gap1_sum"] - c["gap0_sum"]) / c["gap_n"]
        if self.counter_riposte:
            if c["rip_n"] > 0:
                tb["chain/riposte_hit_rate"] = c["rip_hit"] / c["rip_n"]          # learner's ripostes that touch
            if c["survive_paid"] > 0:
                tb["chain/riposte_hits_per_dodge"] = c["rip_hit"] / c["survive_paid"]
            if c["rip_opp_n"] > 0:
                tb["chain/riposte_opp_hit_rate"] = c["rip_opp_hit"] / c["rip_opp_n"]  # ripostes against the learner
            tb["chain/riposte_n"] = c["rip_n"]
            tb["chain/survived_dodges"] = c["survive_paid"]
        if c["ll_n"] > 0:
            for k in ("ll_learner_hit", "ll_opp_hit", "ll_double", "ll_none"):
                tb[f"chain/{k}_frac"] = c[k] / c["ll_n"]
        t = self._cstat_t.cpu()
        if t[:, 0].sum() > 0:
            tb["chain/templated_frac"] = float(t[:4, 0].sum() / t[:, 0].sum())
        for j, name in enumerate(CHAIN_TEMPLATE_CODES):
            if t[j, 1] > 0:
                tb[f"chain/hit_rate_{name}"] = float(t[j, 2] / t[j, 1])
        if not self.exch_dist_curriculum:
            pass
        for v in self._cstat.values():
            v.zero_()
        self._cstat_t.zero_()

    def _reset_envs(self, env_ids):
        if len(env_ids) > 0:
            self._resample_drills(env_ids)
            self._lunge_landed[env_ids] = False   # new episode => back to strike phase
        super()._reset_envs(env_ids)
        if len(env_ids) > 0:
            tips = self.get_sword_tip_pos()
            for i in range(self.num_agents):
                self._prev_head_pos_list[i][env_ids] = self._rigid_body_pos_list[i][env_ids, self._head_id[0]]
                self._prev_sword_tip_list[i][env_ids] = tips[i][env_ids, 0]
                # Invalidate the thrust line; it is (re)captured at step sword_ref_step.
                # While zero, thrust_align_r = dot(dir, 0) = 0 (no thrust reward yet).
                self._sword_dir_0_list[i][env_ids] = 0.0
                # anchor the rear (left) foot at spawn — the pure dodge is penalized for stepping it back
                self._left_foot_anchor_list[i][env_ids] = self._rigid_body_pos_list[i][env_ids, self._left_foot_id[0], 0:2]

    def pre_physics_step(self, actions):
        super().pre_physics_step(actions)
        tips = self.get_sword_tip_pos()
        for i in range(self.num_agents):
            self._prev_head_pos_list[i] = self._rigid_body_pos_list[i][:, self._head_id[0]].clone()
            self._prev_sword_tip_list[i] = tips[i][:, 0].clone()

    def post_physics_step(self):
        super().post_physics_step()
        # Capture the lunge "thrust line" once the agent has had time to aim.
        cap_ids = (self._local_progress() == self.sword_ref_step).nonzero(as_tuple=False).flatten()
        if len(cap_ids) > 0:
            tips = self.get_sword_tip_pos()
            for i in range(self.num_agents):
                hand = self._rigid_body_pos_list[i][cap_ids, self._hand_ids[0]]
                self._sword_dir_0_list[i][cap_ids] = F.normalize(tips[i][cap_ids, 0] - hand, dim=-1)
        # Phase C: mid-episode drill switching. progress_buf is per-env (num_envs,).
        if self.drill_switch_interval > 0:
            due = (self.progress_buf > 0) & (self.progress_buf % self.drill_switch_interval == 0)
            due_ids = due.nonzero(as_tuple=False).flatten()
            if len(due_ids) > 0:
                self._resample_drills(due_ids)
        return

    def _check_hit_subset(self, attacker_idx, target_body_ids):
        tip = self.get_sword_tip_pos()[attacker_idx]  # (N, 1, 3)
        target_pos = self._rigid_body_pos_list[1 - attacker_idx][:, target_body_ids]   # (N,k,3)
        tip_dist = torch.linalg.norm(tip - target_pos, dim=-1)                          # (N,k)
        contact = torch.norm(self._contact_forces_list[1 - attacker_idx][:, target_body_ids], dim=-1) > 50
        per = torch.logical_and(tip_dist < self.hit_dist, contact)                      # instantaneous (N,k)
        if self.hit_swept:
            # Swept tip path over this control step. _prev_sword_tip_list is captured in
            # pre_physics_step and reset in _reset_envs, so it is a clean, reset-safe single-step
            # segment. Mirrors check_sword_hit (geometric + thrust-gated) so a fast committed thrust
            # that tunnels the instantaneous snapshot still registers here -- otherwise the lunge's
            # hit_r reward could never reward a fast thrust and the drill keeps learning slow contact.
            seg_a = self._prev_sword_tip_list[attacker_idx].unsqueeze(1)                # (N,1,3)
            sab = tip - seg_a                                                           # (N,1,3)
            sap = target_pos - seg_a                                                    # (N,k,3)
            st = ((sap * sab).sum(-1) / (sab * sab).sum(-1).clamp_min(1e-9)).clamp(0.0, 1.0)  # (N,k)
            swept_dist = torch.linalg.norm(target_pos - (seg_a + st[..., None] * sab), dim=-1)  # (N,k)
            disp = torch.linalg.norm(sab, dim=-1)                                       # (N,1)
            hand = self._rigid_body_pos_list[attacker_idx][:, self._hand_ids]           # (N,1,3)
            blade = tip - hand                                                          # (N,1,3)
            align = (sab * blade).sum(-1) / (disp.clamp_min(1e-9) * torch.linalg.norm(blade, dim=-1).clamp_min(1e-9))  # (N,1)
            thrust = (disp > self.swept_min_disp) & (align > self.swept_align_min)      # (N,1)
            per = per | ((swept_dist < self.hit_dist) & thrust)                         # (N,k)
        return torch.any(per, dim=-1)

    def _compute_drill_reward(self, i, drill_ids, sword_tip_pos_list):
        dt = self.dt
        root_state = self._humanoid_root_states_list[i]
        root_pos = root_state[..., 0:3]
        root_rot = root_state[..., 3:7]
        prev_root_pos = self._prev_root_pos_list[i]
        opp_root_pos = self._humanoid_root_states_list[1 - i][..., 0:3]
        root_vel = (root_pos - prev_root_pos) / dt

        # velocity toward / away from opponent (same shaping as compute_fencing_reward)
        tar_dir = F.normalize(opp_root_pos[..., 0:2] - root_pos[..., 0:2], dim=-1)
        speed_toward = torch.sum(tar_dir * root_vel[..., 0:2], dim=-1)

        def speed_shaping(speed, tar_speed=1.0, k=4.0):
            err = torch.clamp_min(tar_speed - speed, 0.0)
            rwd = torch.exp(-k * err * err)
            rwd[speed <= 0] = 0
            return rwd

        vel_toward_r = speed_shaping(speed_toward)
        vel_away_r = speed_shaping(-speed_toward)

        # facing the opponent
        heading_rot_inv = torch_utils.calc_heading_quat_inv(root_rot)
        tar_dir_3d = opp_root_pos - root_pos
        tar_dir_3d[..., -1] = 0.0
        tar_dir_3d = F.normalize(tar_dir_3d, dim=-1)
        tar_dir_local = torch_utils.my_quat_rotate(heading_rot_inv, tar_dir_3d)
        facing_r = torch.exp(-2.0 * (1 - tar_dir_local[..., 0]))

        # head vertical stability: penalize vertical head motion since the LAST frame
        head_pos = self._rigid_body_pos_list[i][:, self._head_id[0]]
        head_vert_speed = (head_pos[:, 2] - self._prev_head_pos_list[i][:, 2]).abs() / dt
        head_stab_r = torch.exp(-5.0 * head_vert_speed)

        # standing still
        still_r = torch.exp(-2.0 * torch.linalg.norm(root_vel, dim=-1))

        # POSTURE: want to maximize, max is 1.0
        pelvis_pos = self._rigid_body_pos_list[i][:, self._pelvis_id[0]]
        chest_pos = self._rigid_body_pos_list[i][:, self._chest_id[0]]
        spine_up = F.normalize(chest_pos - pelvis_pos, dim=-1)
        posture_r = torch.clamp(spine_up[..., 2], 0.0, 1.0)

        # --- lunge: reward a straight THRUST that lands, NOT a slash or a walk-in ---
        tip = sword_tip_pos_list[i][:, 0]                  # (N, 3)
        opp_body_pos = self._rigid_body_pos_list[1 - i]

        # LOW SWORD: penalize the sword tip below 0.5m (as a third leg)
        low_sword_pen = self.lunge_w["low_sword"] * torch.clamp((0.5 - tip[:, 2]) / 0.5, 0.0, 1.0)

        # FOOT SPLIT: how much the front (right) foot is ahead of the rear (left) foot
        rf_xy = self._rigid_body_pos_list[i][:, self._right_foot_id[0], 0:2]
        lf_xy = self._rigid_body_pos_list[i][:, self._left_foot_id[0], 0:2]
        split_r = torch.clamp(torch.sum((rf_xy - lf_xy) * tar_dir, dim=-1) / 0.7, -1.0, 1.0)

        # Thrust quality (professor's idea): how aligned the sword still is with the
        # "thrust line" captured at episode start. A thrust keeps the blade pointed
        # the same way (align ~1); a slash rotates it (align drops). The thrust line
        # is captured at step sword_ref_step, so this is zero before then.
        hand = self._rigid_body_pos_list[i][:, self._hand_ids[0]]
        sword_dir = F.normalize(tip - hand, dim=-1)
        thrust_align_r = torch.clamp(torch.sum(sword_dir * self._sword_dir_0_list[i], dim=-1), 0.0, 1.0)
        # Before the thrust line is captured, reward AIMING the sword at the target
        # instead, so the captured line actually points at the opponent.
        pre_ref = (self._local_progress() <= self.sword_ref_step).float()

        prev_tip = self._prev_sword_tip_list[i]            # (N, 3)

        def lunge_reward(target_ids):
            tgts = opp_body_pos[:, target_ids]             # (N, k, 3)
            d = torch.linalg.norm(tip[:, None, :] - tgts, dim=-1)   # (N, k)
            dist, idx = d.min(dim=-1)
            nearest = torch.gather(tgts, 1, idx[:, None, None].expand(-1, 1, 3)).squeeze(1)
            prev_dist = torch.linalg.norm(prev_tip[:, None, :] - tgts, dim=-1).min(dim=-1).values
            # POTENTIAL-BASED approach (Ng et al. shaping): reward the *change* in
            # closeness, Phi(s') - Phi(s), with Phi = exp(-0.7*dist). This telescopes
            # over the episode, so hovering near the target earns ~0 (no farming) and
            # backing off costs what closing paid. Only NET progress is rewarded.
            tip_prog = torch.exp(-0.7 * dist) - torch.exp(-0.7 * prev_dist)
            # TIP-ONLY approach: reward is earned only by bringing the SWORD TIP to the
            # target, not the foot/body. Walking in with the blade dragging leaves the
            # tip far from the (raised) target, so it earns nothing — the agent must
            # lift and aim the blade. (foot_prog removed: it let the lunge farm approach
            # by walking forward without ever using the sword, which is what made the
            # whole net default to "walk forward + drag sword".)
            approach_r = torch.clamp(8.0 * tip_prog, -1.0, 1.0)
            # Aim (first sword_ref_step steps only): point the blade at the target
            # point so the thrust line captured at step sword_ref_step is on-target.
            aim_r = torch.clamp(torch.sum(sword_dir * F.normalize(nearest - tip, dim=-1), dim=-1), 0.0, 1.0) * pre_ref
            force = torch.linalg.norm(self._contact_forces_list[1 - i][:, target_ids], dim=-1).max(dim=-1).values
            hit = self._check_hit_subset(i, target_ids).float()
            hit_r = hit * (1.0 + torch.clamp(force / 300.0, 0.0, 1.0))   # 1.0 .. 2.0
            # approach is potential (0 when not closing); thrust form GATED to pay only
            # while closing; aim only the first few steps; hit is the dominant goal.
            # posture (upright) penalizes reaching the target by HUNCHING the back
            # instead of lunging (a real lunge-lean ~0.77 beats a fold-over ~0.3); the
            # per-step time cost rewards hitting FAST (explosive lunge) over a slow
            # creep. posture and the time cost cancel for an upright stand (=> ~0, no
            # farm and no suicide), but standing never lands the +5 hit.
            close_gate = (approach_r > 0).float()
            # EXPLOSIVENESS: reward FAST sword-tip speed toward the target, gated to
            # near the target (exp(-1.5*dist)) so it is the committed strike, not a wave
            # from afar. This is what turns a slow reach / forward-topple into a sharp
            # thrust. Standing earns 0 (far => gate 0); farming it requires being at the
            # target, where the +5 hit dominates anyway.
            tip_vel = (tip - prev_tip) / dt
            tip_speed_to_tgt = torch.clamp_min(
                torch.sum(tip_vel * F.normalize(nearest - tip, dim=-1), dim=-1), 0.0)
            explosive_r = torch.clamp(tip_speed_to_tgt / 3.0, 0.0, 1.0) * torch.exp(-1.5 * dist)
            w = self.lunge_w
            return (w["approach"] * approach_r
                    + w["explosive"] * explosive_r
                    + w["thrust_align"] * thrust_align_r * close_gate
                    + w["aim"] * aim_r
                    + w["posture"] * posture_r
                    + w["split"] * split_r          # right foot ahead of left
                    + w["hit"] * hit_r
                    - w["time"]
                    - low_sword_pen)

        # Two-phase lunge: before the hit lands -> strike reward; after -> recovery
        # (return to a balanced upright stand). Only a real foot-forward lunge can
        # recover, so this pressures the agent off the hand-reach-and-topple.
        recovery_r = 0.5 * still_r + 0.3 * posture_r + 0.2 * facing_r
        r_lunge_u = torch.where(self._lunge_landed, recovery_r, lunge_reward(self._upper_target_ids))
        r_lunge_g = torch.where(self._lunge_landed, recovery_r, lunge_reward(self._groin_target_ids))

        # --- lateral footwork: step left / right while staying square to opponent ---
        left_dir = torch.stack([-tar_dir[..., 1], tar_dir[..., 0]], dim=-1)   # rotate +90 deg in xy
        lat_left = torch.sum(root_vel[..., 0:2] * left_dir, dim=-1)
        # No head_stab on locomotion drills: it penalizes the natural head-bob of
        # walking so hard that standing still becomes a local optimum (small steps
        # lose more stability than they gain in velocity). Uprightness is enforced
        # by fall-termination + the PULSE motion prior instead.
        # No facing on the step drills (rewarding facing while stepping laterally is
        # just orbiting). Reward lateral velocity, but GATE it by a drift penalty on
        # the toward/away component so the agent sidesteps in a STRAIGHT line instead
        # of walking forward / spiralling in: the gate is 1 only when speed_toward≈0.
        drift_gate = torch.exp(-3.0 * speed_toward ** 2)
        r_step_left = speed_shaping(lat_left, 0.8) * drift_gate
        r_step_right = speed_shaping(-lat_left, 0.8) * drift_gate

        # --- dodge: keep opponent's sword tip away from own target bodies ---
        opp_tip = sword_tip_pos_list[1 - i]
        my_targets = self._rigid_body_pos_list[i][:, self._target_ids]
        threat_dist = torch.linalg.norm(opp_tip - my_targets, dim=-1).min(dim=-1).values
        avoid_r = 1.0 - torch.exp(-2.0 * threat_dist)
        im_hit = self.sword_hit_list[1 - i].squeeze(-1).float()
        # a touch counts once per exchange (v27 chain); off without the chain so older recipes are unchanged
        touched_before = self._touched[:, i] if (self.chain_exchanges or self.chain_mode) else torch.zeros_like(self._touched[:, i])
        im_hit = im_hit * (~touched_before).float()

        r_advance = 0.70 * vel_toward_r + 0.30 * facing_r
        r_retreat = 0.70 * vel_away_r + 0.30 * facing_r
        r_stand = 0.60 * still_r + 0.20 * facing_r + 0.20 * head_stab_r  # stand WANTS stillness
        if self.stand_engarde:
            # en garde: both feet planted, front (right) foot ahead of the rear foot, sword raised and
            # pointing at the opponent, still, facing. Each term is in [0, 1].
            cf = self._contact_forces_list[i]
            planted_r = 0.5 * ((cf[:, self._lfoot_ids].norm(dim=-1).sum(-1) > 50).float()
                               + (cf[:, self._rfoot_ids].norm(dim=-1).sum(-1) > 50).float())
            if self.planted_slip_v > 0:
                sv = self.planted_slip_v
                planted_r = 0.5 * ((cf[:, self._lfoot_ids].norm(dim=-1).sum(-1) > 50).float() * torch.exp(-(self._foot_slip(i, self._lfoot_ids) / sv) ** 2)
                                   + (cf[:, self._rfoot_ids].norm(dim=-1).sum(-1) > 50).float() * torch.exp(-(self._foot_slip(i, self._rfoot_ids) / sv) ** 2))
            split_d = torch.sum((rf_xy - lf_xy) * tar_dir, dim=-1)
            split_g = torch.exp(-((split_d - self.engarde_split) / 0.15) ** 2)
            if self.engarde_split_shape == "tri":
                split_g = torch.clamp(torch.minimum(split_d / self.engarde_split, 2.0 - split_d / self.engarde_split), 0.0, 1.0)
            if self.engarde_split_shape == "ramp":
                split_g = torch.where(split_d <= self.engarde_split,
                                      torch.clamp(split_d / self.engarde_split, 0.0, 1.0), split_g)
            lfoot_fwd = torch.clamp(-split_d / 0.2, 0.0, 1.0)   # rear foot ahead of the front foot
            blade = F.normalize(tip - hand, dim=-1)
            to_opp = F.normalize(opp_body_pos[:, self._chest_id[0]] - hand, dim=-1)
            aim = torch.clamp(torch.sum(blade * to_opp, dim=-1), 0.0, 1.0)
            sword_g = aim * aim * torch.exp(-((tip[:, 2] - self.engarde_tip_z) / 0.3) ** 2)
            ew = self.engarde_w
            r_stand = (ew["planted"] * planted_r + ew["split"] * split_g + ew["sword"] * sword_g
                       + ew["still"] * still_r + ew["facing"] * facing_r
                       - self.engarde_lfoot_fwd_w * lfoot_fwd)
            if self.stand_gap_w > 0:
                g = torch.linalg.norm(root_pos[..., 0:2] - opp_root_pos[..., 0:2], dim=-1)
                lo, hi = self.stand_gap_band
                outside = torch.clamp_min(lo - g, 0.0) + torch.clamp_min(g - hi, 0.0)
                lead = self._exch_bout & (self._guard_steps > 0) & (self._local_progress() < 0)
                r_stand = r_stand + self.stand_gap_w * torch.exp(-(outside / 0.2) ** 2) * lead.float()
            if i == 0:
                self._engarde_terms = {"planted": planted_r, "split": split_g, "sword": sword_g, "still": still_r,
                                       "facing": facing_r, "split_m": split_d, "tip_z": tip[:, 2]}
            if self.footwork_form_w > 0:
                gap_now = torch.linalg.norm(root_pos[..., 0:2] - opp_root_pos[..., 0:2], dim=-1)
                form = 0.5 * split_g + 0.5 * sword_g - lfoot_fwd
                v_to = speed_shaping(speed_toward, self.footwork_speed, self.footwork_speed_k)
                v_away = speed_shaping(-speed_toward, self.footwork_speed, self.footwork_speed_k)
                if self.advance_stop_gap > 0:
                    go_on = torch.clamp((gap_now - self.advance_stop_gap) / 0.3, 0.0, 1.0)
                    v_to = go_on * v_to + (1.0 - go_on) * still_r
                fw = self.footwork_form_w
                if self.footwork_form_mode == "gated":
                    fgain = 0.5 + 0.5 * torch.clamp(form, -1.0, 1.0)
                    r_advance = 0.8 * v_to * fgain + 0.2 * facing_r
                    r_retreat = 0.8 * v_away * fgain + 0.2 * facing_r
                else:
                    r_advance = (1 - fw) * (0.70 * v_to + 0.30 * facing_r) + fw * form
                    r_retreat = (1 - fw) * (0.70 * v_away + 0.30 * facing_r) + fw * form
            if i == 0:
                # form metrics for W&B (see _log_drill_rewards)
                aim_c = torch.sum(blade * to_opp, dim=-1)
                up_ok = ((tip[:, 2] > 0.7) & (tip[:, 2] < 1.6) & (aim_c > 0.8)).float()
                gap_m = torch.linalg.norm(root_pos[..., 0:2] - opp_root_pos[..., 0:2], dim=-1)
                stand_far = (drill_ids == D_STAND) & ~self._exch_bout & (gap_m > 2.5)
                adv = drill_ids == D_ADVANCE
                slip_m = 0.5 * (self._foot_slip(i, self._lfoot_ids) + self._foot_slip(i, self._rfoot_ids))   # m/s
                self._form_obs = {"form/stand_foot_slip": (slip_m, drill_ids == D_STAND),
                                  "form/dodge_foot_slip": (slip_m, drill_ids == D_DODGE),
                                  "form/advance_foot_slip": (slip_m, adv),
                                  "form/retreat_foot_slip": (slip_m, drill_ids == D_RETREAT),
                                  "form/stand_sword_up_far": (up_ok, stand_far),
                                  "form/advance_sword_up": (up_ok, adv),
                                  "form/advance_feet_crossed": ((split_d < 0).float(), adv),
                                  "form/dodge_sword_up": (up_ok, drill_ids == D_DODGE)}
        # dodge: NO head-stability term — it would penalize the very evasive motion
        # dodging requires. Reward keeping the opponent's tip away + staying oriented.
        if self.dodge_offline:
            # v15: pay for getting the body OFF the opponent's thrust line (hand->tip, extended),
            # not merely far from the tip. Perpendicular offset of the CLOSEST target to the line
            # is the binding, always-informative slip signal. Gated on the opponent being in range
            # (no far-farm); closing is NOT penalized. Keep the rear-foot-back pin and facing term.
            gap = torch.linalg.norm(root_pos[..., 0:2] - opp_root_pos[..., 0:2], dim=-1)
            gate = (gap < self.dodge_evade_gate).float()
            opp_hand = self._rigid_body_pos_list[1 - i][:, self._hand_ids]          # (N,1,3)
            line_dir = opp_tip - opp_hand                                           # (N,1,3) blade/thrust dir
            line_dir = line_dir / torch.linalg.norm(line_dir, dim=-1, keepdim=True).clamp_min(1e-6)
            ap = my_targets - opp_hand                                              # (N,k,3)
            perp = torch.linalg.norm(ap - (ap * line_dir).sum(-1, keepdim=True) * line_dir, dim=-1)  # (N,k)
            offline_r = torch.clamp(perp.min(dim=-1).values / self.dodge_offline_scale, 0.0, 1.0)    # (N,)
            # out of range: constant value instead of 0 (see dodge_far_value)
            evade = torch.where(gap < self.dodge_evade_gate, offline_r, torch.full_like(offline_r, self.dodge_far_value))
            # explicit win: survived to the strike-episode timeout without being hit
            slen = self._strike_len()
            survived = ((slen > 0) & (self._local_progress() >= slen) & (im_hit < 0.5) & ~touched_before).float()
            if self.chain_mode:
                survived = survived * self._is_single.float()   # chain envs: paid when the lunge ends (_chain_advance)
            lf_xy = self._rigid_body_pos_list[i][:, self._left_foot_id[0], 0:2]
            back_drift = torch.clamp_min(-torch.sum((lf_xy - self._left_foot_anchor_list[i]) * tar_dir, dim=-1), 0.0)
            foot_back_pen = torch.clamp(back_drift / 0.3, 0.0, 1.0)                 # rear foot stepped back
            r_dodge = (0.2 * facing_r + self.dodge_evade_w * evade
                       - self.dodge_imhit_w * im_hit - self.dodge_footback_w * foot_back_pen
                       + self.dodge_survive_bonus * survived)
            if self.dodge_slip_w > 0:
                slip_c = 0.5 * (torch.clamp(self._foot_slip(i, self._lfoot_ids) / 0.3, 0.0, 1.0)
                                + torch.clamp(self._foot_slip(i, self._rfoot_ids) / 0.3, 0.0, 1.0))
                r_dodge = r_dodge - self.dodge_slip_w * slip_c
            if self.dodge_guard_w > 0:
                r_dodge = r_dodge + self.dodge_guard_w * (sword_g + torch.clamp(split_d / 0.25, 0.0, 1.0))
        elif self.dodge_pure:
            # PURE evasive slip: keep the opponent's tip OFF your targets by moving your BODY
            # off-line -- NOT by reaching the blade forward and NOT by retreating. avoid_r rewards
            # the tip being far from your targets; gate it on the opponent being in range so it
            # can't be farmed from a distance (the old avoid_r failure), and add the rear-foot pin.
            gap = torch.linalg.norm(root_pos[..., 0:2] - opp_root_pos[..., 0:2], dim=-1)
            gate = (gap < self.dodge_evade_gate).float()
            lf_xy = self._rigid_body_pos_list[i][:, self._left_foot_id[0], 0:2]
            back_drift = torch.clamp_min(-torch.sum((lf_xy - self._left_foot_anchor_list[i]) * tar_dir, dim=-1), 0.0)
            foot_back_pen = torch.clamp(back_drift / 0.3, 0.0, 1.0)                 # rear foot stepped back
            r_dodge = (0.2 * facing_r + self.dodge_evade_w * avoid_r * gate
                       - self.dodge_imhit_w * im_hit - self.dodge_footback_w * foot_back_pen)
        elif self.dodge_duel:
            off_up = lunge_reward(self._upper_target_ids)
            off_gr = lunge_reward(self._groin_target_ids)
            r_dodge = torch.where(self._duel_target, off_gr, off_up) - self.dodge_imhit_w * im_hit
        else:
            r_dodge = 0.60 * avoid_r + 0.40 * facing_r - 1.00 * im_hit

        all_r = torch.stack([r_advance, r_retreat, r_stand, r_lunge_u, r_lunge_g,
                             r_dodge, r_step_left, r_step_right], dim=-1)
        # Upright-posture bonus on every drill EXCEPT the lunges: there, an
        # always-positive standing term let the agent farm reward by posing instead
        # of striking. The lunge keeps form via its own (gated) thrust/aim terms.
        lunge_mask = (drill_ids == D_LUNGE_UPPER) | (drill_ids == D_LUNGE_GROIN)
        posture_bonus = 0.15 * posture_r * (~lunge_mask).float()

        # NON-SWORD ARM BACK (all drills): penalize the FORWARD-MOST of shoulder/elbow/hand being
        # forward of the chest toward the opponent — i.e. the free arm raised into the strike zone
        # or used to block. Using the whole chain (max) stops the armpit-tuck game (hand back,
        # elbow forward). In real fencing the free arm stays behind; a proper lunge throws the rear
        # arm back too, so this reinforces form everywhere. Normalized by 0.3 m forward, capped at 1.
        arm_pos = self._rigid_body_pos_list[i][:, self._left_arm_ids]                 # (N, 3, 3)
        arm_fwd = torch.sum((arm_pos[..., 0:2] - chest_pos[:, None, 0:2]) * tar_dir[:, None, :], dim=-1)  # (N, 3)
        arm_fwd_max = arm_fwd.max(dim=-1).values                                      # forward-most joint
        arm_back_pen = self.arm_back_w * torch.clamp(arm_fwd_max / 0.3, 0.0, 1.0)
        return all_r.gather(-1, drill_ids[:, None]).squeeze(-1) + posture_bonus - arm_back_pen

    def _compute_reward(self, actions):
        sword_tip_pos_list = self.get_sword_tip_pos()
        for i in range(self.num_agents):
            drill_ids = self.drill_ids if i == 0 else self.opp_drill_ids
            reward = self._compute_drill_reward(i, drill_ids, sword_tip_pos_list)
            if i == 1:
                # frozen opponents take no reward; their experience is never used anyway
                reward = torch.where(self.opp_frozen, torch.zeros_like(reward), reward)
            if self.exch_lunge_miss_zero:
                reward = torch.where(self._lunge_missed[:, i] & self._exch_active, torch.zeros_like(reward), reward)
            if self.chain_mode:
                code = self._seg.gather(1, self._seg_idx[:, None]).squeeze(1)
                chain = ~self._is_single
                got = self.sword_hit_list[1 - i].squeeze(-1).bool() & ~self._touched[:, i]
                reward = reward - self.dodge_imhit_w * (got & (code == SEG_LL) & chain).float()       # lunge/lunge: being hit
                # crossed an end line: paid once (the base env's out-of-bounds check lags a step, so the bout ends next step)
                y = self._humanoid_root_states_list[i][:, 1].abs()
                cross = (y > float(self.bounding_box[3]) + 0.1) & ~self._endline_pen[:, i] & chain
                self._endline_pen[:, i] |= cross
                reward = reward - self.dodge_imhit_w * cross.float()
            self.rew_buf[i * self.num_envs:(i + 1) * self.num_envs] = reward

            if i == 0:
                self._log_drill_rewards(reward)

        # Latch the lunge phase AFTER rewards are computed (so the hit step itself gets
        # the strike reward + the +5 bonus; the NEXT step switches to recovery).
        # Only in two-phase mode; otherwise the episode ends on the hit (see _drill_hit_done)
        # and _lunge_landed stays False, so the recovery branch is never selected.
        # touch latch: agent 0 hit by agent 1, agent 1 hit by agent 0 (reset at each exchange switch)
        self._touched[:, 0] |= self.sword_hit_list[1].squeeze(-1).bool()
        self._touched[:, 1] |= self.sword_hit_list[0].squeeze(-1).bool()
        if self.chain_exchanges:
            # end of exchange 1: both stand for a random gap, then the roles swap (switch below, via _guard_steps)
            lunge_now = (self.drill_ids == D_LUNGE_UPPER) | (self.drill_ids == D_LUNGE_GROIN)
            in_exch = (self.drill_ids == D_DODGE) | (lunge_now & (self.opp_drill_ids == D_DODGE))
            end1 = self._exch_bout & (self._chain_phase == 0) & (in_exch | self._exch_active) & (self._local_progress() >= self._strike_len())
            ids = end1.nonzero(as_tuple=False).flatten()
            if len(ids) > 0 and self.exch_dist_curriculum:
                # exchange-1 lunge outcome: did the lunger touch the dodger before its lunge ended (front foot + grace)?
                # With lunge_end_on_land off, any touch during the exchange counts.
                if self.lunge_end_on_land:
                    hit = torch.where(self._lunger_is_learner[ids], self._lunge_hit[ids, 0], self._lunge_hit[ids, 1]).float()
                else:
                    hit = torch.where(self._lunger_is_learner[ids], self._touched[ids, 1], self._touched[ids, 0]).float()
                hit = hit[-self.exch_dist_window:]
                slot = (self._exch_ptr + torch.arange(len(hit), device=self.device)) % self.exch_dist_window
                self._exch_outcomes[slot] = hit
                self._exch_ptr = int((self._exch_ptr + len(hit)) % self.exch_dist_window)
            if len(ids) > 0:
                lo, hi = self.chain_mid_steps
                m = len(ids)
                self._guard_steps[ids] = self.progress_buf[ids] + torch.randint(lo, hi + 1, (m,), device=self.device)
                rand_lunge = torch.where(torch.rand(m, device=self.device) < 0.5,
                                         torch.tensor(D_LUNGE_UPPER, device=self.device),
                                         torch.tensor(D_LUNGE_GROIN, device=self.device))
                learner_was_dodge = self.drill_ids[ids] == D_DODGE
                dodge_t = torch.full_like(rand_lunge, D_DODGE)
                self._guard_drill[ids] = torch.where(learner_was_dodge, rand_lunge, dodge_t)
                self._guard_opp[ids] = torch.where(learner_was_dodge, dodge_t, rand_lunge)
                self.drill_ids[ids] = D_STAND
                self.opp_drill_ids[ids] = D_STAND
                self.opp_frozen[ids] = True
                self._lunge_landed[ids] = False
                self._chain_phase[ids] = 1
                self._exch_active[ids] = False
        if self.lunge_two_phase:
            lunge_mask = (self.drill_ids == D_LUNGE_UPPER) | (self.drill_ids == D_LUNGE_GROIN)
            learner_hit = self.sword_hit_list[0].squeeze(-1).bool()
            newly = lunge_mask & learner_hit & ~self._lunge_landed
            self._lunge_landed |= lunge_mask & learner_hit
            # end of the en-garde lead-in: the bout becomes the lunge (fresh strike, thrust line re-captured)
            go = (self._guard_steps > 0) & (self.progress_buf == self._guard_steps)
            if go.any():
                self.drill_ids[go] = self._guard_drill[go]
                self.opp_drill_ids[go] = self._guard_opp[go]
                self.opp_frozen[go] = self._guard_opp[go] == D_STAND
                self._lunge_landed[go] = False
                self._touched[go] = False
                self._exch_active[go] = self._exch_bout[go]
                self._lunge_missed[go] = False
                self._rf_lifted[go] = False
                self._lunge_land_t[go] = -1
                self._lunge_hit[go] = False
                self._lunger_is_learner[go] = (self._guard_drill[go] == D_LUNGE_UPPER) | (self._guard_drill[go] == D_LUNGE_GROIN)
                for i in range(self.num_agents):
                    self._sword_dir_0_list[i][go] = 0.0
                g_ids = go.nonzero(as_tuple=False).flatten()
                self._dodge_held[g_ids] = False
                self._hold_dodgers(g_ids[self._exch_bout[g_ids]])   # v33 delayed dodger in rehearsal exchanges
            self._release_dodgers()
            if self.exch_lunge_max_steps > 0:
                # exchange lunger stops lunging (drill -> stand) after its touch or the step cap
                spent = self._exch_active & (self._local_progress() >= self.exch_lunge_max_steps)
                l0 = (self.drill_ids == D_LUNGE_UPPER) | (self.drill_ids == D_LUNGE_GROIN)
                l1 = (self.opp_drill_ids == D_LUNGE_UPPER) | (self.opp_drill_ids == D_LUNGE_GROIN)
                m0 = self._exch_active & l0 & (spent | self._touched[:, 1])
                m1 = self._exch_active & l1 & (spent | self._touched[:, 0])
                self._lunge_missed[:, 0] |= m0 & ~self._touched[:, 1]
                self._lunge_missed[:, 1] |= m1 & ~self._touched[:, 0]
                self.drill_ids[m0] = D_STAND
                self.opp_drill_ids[m1] = D_STAND
            if self.lunge_end_on_land:
                lp = self._local_progress()
                rtoe = int(self._rfoot_ids[-1])   # R_Toe
                for i, dids in ((0, self.drill_ids), (1, self.opp_drill_ids)):
                    on = self._contact_forces_list[i][:, self._rfoot_ids].norm(dim=-1).sum(-1) > 50
                    toe_z = self._rigid_body_pos_list[i][:, rtoe, 2]
                    is_l = self._exch_active & ((dids == D_LUNGE_UPPER) | (dids == D_LUNGE_GROIN)) & (lp >= 0)
                    self._rf_z0[:, i] = torch.where(is_l & (lp == 0), toe_z, self._rf_z0[:, i])
                    opp_touched = self._touched[:, 1 - i]
                    self._rf_lifted[:, i] |= is_l & ~on & (toe_z - self._rf_z0[:, i] > self.lunge_lift_height)
                    landed_now = is_l & self._rf_lifted[:, i] & on & (self._lunge_land_t[:, i] < 0)
                    self._lunge_land_t[:, i] = torch.where(landed_now, lp, self._lunge_land_t[:, i])
                    ended = is_l & (self._lunge_land_t[:, i] >= 0) & (lp >= self._lunge_land_t[:, i] + self.lunge_land_grace)
                    no_lift = is_l & ~self._rf_lifted[:, i] & (lp >= self.lunge_lift_deadline)
                    stop = is_l & (ended | no_lift | opp_touched)
                    self._lunge_missed[:, i] |= stop & ~opp_touched
                    self._lunge_hit[:, i] |= stop & opp_touched
                    dids[stop] = D_STAND
                    self._lstat += torch.stack([(lp * landed_now).sum().float(), landed_now.sum().float(),
                                                (no_lift & ~opp_touched).sum().float(), (stop & opp_touched).sum().float(), stop.sum().float()])
            if self.exch_dist_curriculum:
                self._curr_n += 1
                if self._curr_n >= 32:
                    self._curr_n = 0
                    valid = self._exch_outcomes >= 0
                    if valid.sum() >= 20:
                        rate = float(self._exch_outcomes[valid].mean())
                        lo, hi = self.exch_dist_bounds
                        self.exch_dist = min(hi, max(lo, self.exch_dist + (self.exch_dist_step if rate > self.exch_dist_target else -self.exch_dist_step)))
                        if self.dodge_delay_curriculum:
                            dlo, dhi = self.dodge_delay_bounds
                            st = -self.dodge_delay_step if rate > self.dodge_delay_target else self.dodge_delay_step
                            self.dodge_delay = min(dhi, max(dlo, self.dodge_delay + st))
                        if not hasattr(self, "_tb_scalars"):
                            self._tb_scalars = {}
                        self._tb_scalars["curriculum/exch1_hit_rate"] = rate
                    if not hasattr(self, "_tb_scalars"):
                        self._tb_scalars = {}
                    self._tb_scalars["curriculum/exch_distance"] = self.exch_dist
                    self._tb_scalars["curriculum/dodge_delay"] = self.dodge_delay
                    land_sum, land_n, no_lift_n, touch_n, ended_n = self._lstat.tolist()
                    if ended_n > 0:
                        self._tb_scalars["curriculum/lunge_land_step"] = land_sum / max(land_n, 1.0)
                        self._tb_scalars["curriculum/lunge_no_lift_frac"] = no_lift_n / ended_n
                        self._tb_scalars["curriculum/lunge_touch_frac"] = touch_n / ended_n
                    self._lstat.zero_()
            if self.lunge_recover_as_stand:
                # runs before _compute_reset/_compute_observations, so the timeout and the next obs
                # already use the stand drill (footwork_episode_length instead of the strike timeout)
                rs = newly & self.opp_frozen
                if self.chain_mode:
                    rs = rs & self._is_single   # chain segments set their own drills
                self.drill_ids[rs] = D_STAND
        if self.chain_mode:
            self._chain_advance()
        return

    def _log_drill_rewards(self, reward):
        # accumulate per-drill mean reward; flush to W&B every 32 steps (~1 epoch)
        if not hasattr(self, '_drill_rew_sum'):
            self._drill_rew_sum = torch.zeros(NUM_DRILLS, device=self.device)
            self._drill_rew_count = torch.zeros(NUM_DRILLS, device=self.device)
            self._drill_log_n = 0
        self._drill_rew_sum.scatter_add_(0, self.drill_ids, reward.detach())
        if hasattr(self, "_form_obs"):
            if not hasattr(self, "_form_acc"):
                self._form_acc = {}
            for k, (v, m) in self._form_obs.items():
                sm, ct = self._form_acc.get(k, (0.0, 0.0))
                self._form_acc[k] = (sm + (v * m.float()).sum(), ct + m.float().sum())
        self._drill_rew_count.scatter_add_(0, self.drill_ids, torch.ones_like(reward))
        self._drill_log_n += 1
        if self._drill_log_n >= 32:
            # Stash into _tb_scalars; the RLGPUAlgoObserver drains this into the
            # rl_games SummaryWriter each epoch, so it lands on the SAME wandb step
            # axis as reward/loss and is never dropped (logging directly via
            # wandb.log fights rl_games' tensorboard step and gets truncated).
            means = (self._drill_rew_sum / self._drill_rew_count.clamp_min(1)).cpu()
            if not hasattr(self, '_tb_scalars'):
                self._tb_scalars = {}
            for d, name in enumerate(DRILL_NAMES):
                if self._drill_rew_count[d] > 0:
                    self._tb_scalars[f"drills/{name}"] = means[d].item()
            for k, (sm, ct) in getattr(self, "_form_acc", {}).items():
                if ct > 0:
                    self._tb_scalars[k] = (sm / ct).item()
            self._form_acc = {}
            self._drill_rew_sum.zero_()
            self._drill_rew_count.zero_()
            self._drill_log_n = 0

    def _local_progress(self):
        """Steps since the strike drill started (progress_buf minus the en-garde lead-in; = progress_buf without one)."""
        return self.progress_buf - self._guard_steps

    def _strike_len(self):
        """Per-env timeout for strike drills: the exchange window for dodge bouts and lunge-vs-dodger
        bouts (when enabled), otherwise strike_episode_length."""
        L = torch.full((self.num_envs,), float(self.strike_episode_length), device=self.device)
        if self.exchange_episode_length > 0:
            lunge = (self.drill_ids == D_LUNGE_UPPER) | (self.drill_ids == D_LUNGE_GROIN)
            exch = (self.drill_ids == D_DODGE) | (lunge & (self.opp_drill_ids == D_DODGE)) | self._exch_active
            L[exch] = float(self.exchange_episode_length)
        return L

    def _drill_hit_done(self):
        if self.chain_mode:
            # touches, timeouts and segment ends are handled by the chain; rehearsal envs use the per-drill rules
            return torch.where(self._is_single, self._drill_hit_done_drills(), self._chain_done)
        return self._drill_hit_done_drills()

    def _drill_hit_done_drills(self):
        # Strike drills end on the strike_episode_length timeout. The LUNGE no longer
        # ends on its hit — it continues into the recovery phase (see _lunge_landed), so
        # the agent must land AND recover within the window. Dodge still ends when the
        # opponent lands a hit on the learner (dodge failed).
        strike_mask = (self.drill_ids == D_LUNGE_UPPER) | (self.drill_ids == D_LUNGE_GROIN) | (self.drill_ids == D_DODGE)
        done = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if self.strike_episode_length > 0 or self.exchange_episode_length > 0:
            slen = self._strike_len()
            done |= (strike_mask | self._exch_active) & (slen > 0) & (self._local_progress() >= slen)
        if self.footwork_episode_length > 0:
            walk = (self.drill_ids == D_ADVANCE) | (self.drill_ids == D_RETREAT) | (self.drill_ids == D_STAND)
            done |= walk & (self._local_progress() >= self.footwork_episode_length)
        if not hasattr(self, 'sword_hit_list'):
            return done
        got_hit = self.sword_hit_list[1].squeeze(-1).bool()       # opponent hit agent 0
        dodge_mask = self.drill_ids == D_DODGE
        first_of_chain = self._exch_bout & (self._chain_phase == 0) if self.chain_exchanges else torch.zeros_like(done)
        done = done | (dodge_mask & got_hit & ~first_of_chain)
        if self.dodge_duel:
            # a touch by the LEARNER also ends the point (else it farms the +5 hit reward),
            # mirroring got_hit ending it when the opponent touches.
            learner_hit_d = self.sword_hit_list[0].squeeze(-1).bool()
            done = done | (dodge_mask & learner_hit_d)
        # v4-and-earlier behavior: end the lunge episode immediately on the learner's hit.
        # (v5 two-phase keeps it running into the recovery phase instead.)
        if not self.lunge_two_phase:
            learner_hit = self.sword_hit_list[0].squeeze(-1).bool()
            lunge_mask = (self.drill_ids == D_LUNGE_UPPER) | (self.drill_ids == D_LUNGE_GROIN)
            done = done | (lunge_mask & learner_hit)
        return done

    def _compute_reset(self):
        # drills have no win conditions — only out-of-bounds, falls, and decisive hits
        game_done = torch.logical_or(self.out_bound, self._drill_hit_done())
        self.reset_buf[:], self._terminate_buf[:] = compute_humanoid_reset(self.reset_buf, self.progress_buf,
                                                       self._contact_forces_list, self._contact_body_ids,
                                                       self._rigid_body_pos_list,
                                                       self._strike_body_ids, self.max_episode_length,
                                                       self._enable_early_termination, self._termination_heights, self.num_agents)
        self.reset_buf[:], self._terminate_buf[:] = torch.logical_or(self.reset_buf, game_done), torch.logical_or(self._terminate_buf, game_done)
        return


class HumanoidFencingDrillsZ(HumanoidFencingDrills):

    def __init__(self, cfg, sim_params, physics_engine, device_type, device_id, headless):
        super().__init__(cfg=cfg, sim_params=sim_params, physics_engine=physics_engine,
                         device_type=device_type, device_id=device_id, headless=headless)
        self.initialize_z_models()
        return

    def step(self, actions):
        # Freeze the opponent (agent 1) by zeroing its Z-actions. With the PULSE
        # VAE prior, Z=0 decodes to the prior mean — neutral, balanced idle motion.
        # With frozen_opp_policy="stand" its own (stand-conditioned) actions are kept instead.
        actions = actions.clone()
        if self.frozen_opp_policy == "zero":
            agent1 = actions[self.num_envs:2 * self.num_envs]
            agent1[self.opp_frozen] = 0
        actions = self._apply_frozen_stand(actions)
        super().step_z(actions)
        return

    def _setup_character_props(self, key_bodies):
        super()._setup_character_props(key_bodies)
        super()._setup_character_props_z()
        return

    def _compute_reset(self):
        game_done = torch.logical_or(self.out_bound, self._drill_hit_done())
        if self.step_counter > self.warmup_time or flags.test:
            self.reset_buf[:], self._terminate_buf[:] = compute_humanoid_reset_z(self.reset_buf, self.progress_buf,
                                                           self._contact_forces_list, self._contact_body_ids,
                                                           self._rigid_body_pos_list,
                                                           self._strike_body_ids, self.max_episode_length,
                                                           self._enable_early_termination, self._termination_heights, self.num_agents)
        else:
            self.reset_buf[:], self._terminate_buf[:] = compute_humanoid_reset(self.reset_buf, self.progress_buf,
                                                           self._contact_forces_list, self._contact_body_ids,
                                                           self._rigid_body_pos_list,
                                                           self._strike_body_ids, self.max_episode_length,
                                                           self._enable_early_termination, self._termination_heights, self.num_agents)
        self.reset_buf[:], self._terminate_buf[:] = torch.logical_or(self.reset_buf, game_done), torch.logical_or(self._terminate_buf, game_done)
        if self.fall_termination:
            fallen = torch.zeros_like(self.reset_buf, dtype=torch.bool)
            for i in range(self.num_agents):
                fallen |= self._rigid_body_pos_list[i][:, self._head_id[0], 2] < self.fall_head_height
            fallen &= self.progress_buf > 1
            self.reset_buf[:] = torch.logical_or(self.reset_buf, fallen)
            self._terminate_buf[:] = torch.logical_or(self._terminate_buf, fallen)
        return
