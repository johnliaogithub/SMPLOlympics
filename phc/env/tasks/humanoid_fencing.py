

import torch
import warnings
warnings.filterwarnings("ignore")
from isaacgym import gymtorch, gymapi, gymutil

import phc.env.tasks.humanoid as humanoid
import phc.env.tasks.humanoid_amp as humanoid_amp
import phc.env.tasks.humanoid_amp_task as humanoid_amp_task
from phc.utils import torch_utils

from isaacgym import gymapi
from isaacgym import gymtorch
from isaacgym.torch_utils import *
from scipy.spatial.transform import Rotation as sRot
from phc.utils.flags import flags
from enum import Enum
from phc.env.tasks.humanoid import dof_to_obs_smpl

TAR_ACTOR_ID = 1

class GameState(Enum):
    out_bound = 0
    green_win = 1
    red_win = 2
    idle = 3

class HumanoidFencing(humanoid_amp_task.HumanoidAMPTask):
    def __init__(self, cfg, sim_params, physics_engine, device_type, device_id, headless):
        super().__init__(cfg=cfg,
                            sim_params=sim_params,
                            physics_engine=physics_engine,
                            device_type=device_type,
                            device_id=device_id,
                            headless=headless)

        self.first_in = True
        
        self._prev_root_pos_list = []
        for i in range(self.num_agents):
            self._prev_root_pos_list.append(torch.zeros([self.num_envs, 3], device=self.device, dtype=torch.float))
        
        # strike_body_names = cfg["env"]["strikeBodyNames"]
        strikeBodyNames=["L_Knee","L_Ankle","L_Toe", "R_Knee","R_Ankle","R_Toe",]
        self._strike_body_ids = self._build_key_body_ids_tensor(strikeBodyNames)
        footNames=["L_Ankle", "L_Toe", "R_Ankle", "R_Toe"]
        self._foot_ids = self._build_key_body_ids_tensor(footNames)
        handNames = ["R_Hand"] # FEncing only needs one hand 
        self._hand_ids = self._build_key_body_ids_tensor(handNames)
        targetNames = ["Pelvis", "Torso", "Spine", "Chest", "Neck", "Head"]
        self._target_ids = self._build_key_body_ids_tensor(targetNames)
        self.extend_body_pos = torch.tensor([[0.0, -0.98, 0.0]]).repeat(self.num_envs, 1, 1).to(self.device)

        self.power_usage_reward = cfg["env"].get("power_usage_reward", False)
        self.power_coefficient = cfg["env"].get("power_coefficient", 0.0005)
        self.power_usage_coefficient = cfg["env"].get("power_usage_coefficient", 0.0025)
        self.power_acc = torch.zeros((self.num_envs, 2 )).to(self.device)
        self.sword_hit_history = torch.zeros((self.num_envs, 2)).to(self.device)
        # Win = MORE than this many cumulative on-target hit-frames (tip <0.1m AND >50N force).
        # Default 45 (~1.5s of forceful contact) is near-impossible for a quick thrust; override
        # low (e.g. 5) so a committed touch actually scores. Logged in W&B config.
        self.win_frame_hit = cfg["env"].get("win_frame_hit", 45)
        # Hit geometry. Default (tip-only, 0.1 m) = foil/epee thrust to the body CENTER, which
        # misses mid-blade "cut" contacts and lateral (rib) touches. hit_use_blade=True measures
        # the whole BLADE segment (hand->tip) to the target, so any blade contact counts (sabre-
        # like); hit_dist widens the gate to reach the body SURFACE, not just its center. The
        # >50N force check still guards against phantom hits either way.
        self.hit_use_blade = cfg["env"].get("hit_use_blade", False)
        self.hit_dist = cfg["env"].get("hit_dist", 0.1)
        # THRUST discriminator: require the sword TIP to be ~the closest point of the blade to the
        # target (point-first), so a broadside "slap" (mid-blade against the flank, tip off to the
        # side) does NOT score. A hit needs (tip_dist - blade_segment_dist) < tip_lead_margin.
        # Default 1e9 = disabled.
        self.tip_lead_margin = cfg["env"].get("tip_lead_margin", 1e9)
        # SWEPT-TIP (continuous) hit detection. The instantaneous check samples the tip once per
        # 30 Hz control step, so a fast thrust (>~9 m/s) can cross a target's capture sphere entirely
        # between samples and register nothing (tunneling). When hit_swept=True the distance gate is
        # also evaluated against the tip's SWEPT PATH over the last control step (segment prev_tip->
        # cur_tip), closing that gap without touching the control rate. A thrust is required (tip
        # moving roughly along the blade axis) so a broadside swing whose tip grazes a target does
        # not count; and because a fast pass may leave no lasting >50N contact, the swept branch is
        # geometric (no force gate) -- a still sword near the body has ~zero tip motion so it stays
        # silent. Single master toggle; the two thresholds only matter when it is on.
        self.hit_swept = cfg["env"].get("hit_swept", False)
        self.swept_align_min = cfg["env"].get("swept_align_min", 0.5)   # cos(tip velocity, blade axis)
        self.swept_min_disp = cfg["env"].get("swept_min_disp", 0.02)    # m: min tip travel to be a thrust
        self._swept_prev_tip_list = None                                # lazily set in check_sword_hit
        self._swept_prev_progress = None
        # Lateral (x) spawn randomization: offset each fencer sideways at spawn so the incoming
        # lunge isn't always the identical centerline shot and the defense must generalize. 0=off.
        self.lateral_spawn_jitter = cfg["env"].get("lateral_spawn_jitter", 0.0)
        # Heading (yaw) spawn jitter: rotate each fencer a little so the lunge line varies. 0=off.
        self.heading_spawn_jitter = cfg["env"].get("heading_spawn_jitter", 0.0)

        ########## building for boxing area ##########
        self.bounding_box = torch.tensor([-1, 1, -7, 7,]).to(self.device) # x_min, x_max, y_min, y_max
        self.bounding_box_points = torch.tensor([[[-1, -7, 0], [1, 7, 0]]]).repeat(self.num_envs, 1, 1).to(self.device)
        # The strip is observed as two corners. Upstream passes them in a fixed WORLD order, so the
        # fencer at -y sees [behind, ahead] but the fencer at +y sees [ahead, behind]. The learner always
        # trains at -y, so every agent-1 opponent misread the boundaries (retreat 0.5 m shorter, lunge
        # 100% -> 77% from mirrored starts). When True, order the corners by each fencer's own facing
        # (behind first). Agent 0's observation is unchanged, so existing checkpoints stay valid.
        self.bbox_obs_facing_sorted = cfg["env"].get("bbox_obs_facing_sorted", True)
        # ENV_AUDIT E1: resetting any env zeroed EVERY env's hit-frame (win) counter, swallowing ~97% of
        # wins. True = zero only the envs being reset. False reproduces the old behavior.
        self.win_counter_per_env = cfg["env"].get("win_counter_per_env", True)
        # ENV_AUDIT E10 fix (see post_physics_step). Off by default so existing recipes keep their dynamics.
        self.game_state_fresh = cfg["env"].get("game_state_fresh", False)
        # Camera-ready: give the flat baseline the SAME bout rules and reward as the strategy env
        # (humanoid_fencing_strategy.py macro_step): body contact (root gap < contact_term_dist) ends
        # the bout; per agent: +1 own touch, -1 opponent touch, -contact_term_pen for a bout ended by
        # body contact / own out-of-bounds / own fall with no touch, a soft contact penalty, a
        # per-step time cost, plus dense_mix x the offense-only dense reward (strike, terminate, hit).
        # Without these the baseline farmed the strike (body-force) term by shoving. Off by default.
        # Real body contact (any non-sword body parts touching, see body_contact()) ends the bout like
        # the pelvis-gap rule does. Off by default so earlier runs reproduce.
        self.body_contact_term = cfg["env"].get("body_contact_term", False)
        self.body_contact_margin = cfg["env"].get("body_contact_margin", 0.0)
        self.body_contact_debug = cfg["env"].get("body_contact_debug", False)
        self.bout_rules = cfg["env"].get("bout_rules", False)
        if self.bout_rules:
            self._br_contact_term_dist = cfg["env"].get("contact_term_dist", 0.4)
            self._br_contact_term_pen = cfg["env"].get("contact_term_pen", 1.0)
            self._br_contact_pen_w = cfg["env"].get("contact_pen_w", 0.05)
            self._br_contact_pen_dist = cfg["env"].get("contact_pen_dist", 0.6)
            self._br_time_pen_w = cfg["env"].get("time_pen_w", 0.005)
            self._br_dense_mix = cfg["env"].get("bout_dense_mix", 0.05)
            # bout_reward: "match" = the strategy's reward (above); "original" = keep the SMPLOlympics
            # dense reward unchanged and only apply the bout rules (terminations).
            self._br_reward = cfg["env"].get("bout_reward", "match")
            # Shaping shared by every drill (humanoid_fencing_drills.py): upright posture and free arm
            # kept back. Added in "match" mode, mixed in like the dense reward (x bout_dense_mix).
            # Posture enters as a hunch PENALTY, -(1 - spine_up_z), not the drills' +spine_up_z bonus:
            # a positive per-step term would outweigh the time cost and pay the agent for stalling.
            self._br_posture_w = cfg["env"].get("bout_posture_w", 0.0)
            self._br_arm_back_w = cfg["env"].get("bout_arm_back_w", 0.0)
            self._br_raw = [None, None]
            self._br_acc = {k: 0. for k in ["done", "touch", "contact", "oob", "fall", "timeout"]}
        self.env_ids_all = torch.arange(self.num_envs).to(self.device)
        self.warmup_time = int(250/self.dt)
        self.step_counter = 0

        # Per-env spawn half-distance along y (each agent at +/- this). Default 1.5
        # => 3 m apart. Subclasses (drills) may shrink it per env so that strike
        # drills start in range instead of 3 m away.
        self._spawn_half_dist = torch.full((self.num_envs,), 1.5, device=self.device)

        # --- Curriculum ---
        # Load from the named registry in phc/utils/curriculum_configs.py.
        # Pass env.curriculum_config=<version> to select a version (default: v2).
        # Stage thresholds can be overridden per-run via env.curriculum_stage1_steps / stage2_steps.
        config_name = cfg["env"].get("curriculum_config", "v2")
        from phc.utils.curriculum_configs import CONFIGS as _CURRICULUM_REGISTRY
        if config_name not in _CURRICULUM_REGISTRY:
            raise ValueError(f"Unknown curriculum_config '{config_name}'. Available: {list(_CURRICULUM_REGISTRY.keys())}")
        _cfg = _CURRICULUM_REGISTRY[config_name]
        print(f"\n[Curriculum] Config '{config_name}': {_cfg['description']}")
        import copy
        default_stages = copy.deepcopy(_cfg["stages"])
        # Allow per-run threshold overrides without editing the registry
        if "curriculum_stage1_steps" in cfg["env"]:
            default_stages[1]["step_threshold"] = cfg["env"]["curriculum_stage1_steps"]
        if "curriculum_stage2_steps" in cfg["env"] and len(default_stages) > 2:
            default_stages[2]["step_threshold"] = cfg["env"]["curriculum_stage2_steps"]
        self.curriculum_stages = default_stages
        self.curriculum_stage = 0
        self.reward_weights = self.curriculum_stages[0]["reward_weights"].copy()

    def sample_position_on_field(self, n):
        inside_x, inside_y = 1, 1 # 1m inside the bounding box
        x = torch.FloatTensor(n).uniform_(self.bounding_box[0] + inside_x, self.bounding_box[1] - inside_x).to(self.device)
        y = torch.FloatTensor(n).uniform_(self.bounding_box[2] + inside_y, self.bounding_box[3] - inside_y).to(self.device)
        return torch.stack([x, y], dim=-1)
    
    def get_task_obs_size(self):
        obs_size = 0
        if (self._enable_task_obs):
            obs_size = 154
        return obs_size

    def _update_curriculum(self):
        new_stage = 0
        for i, stage in enumerate(self.curriculum_stages):
            if self.step_counter >= stage["step_threshold"]:
                new_stage = i
        if new_stage != self.curriculum_stage:
            self.curriculum_stage = new_stage
            stage_cfg = self.curriculum_stages[self.curriculum_stage]
            self.reward_weights = stage_cfg["reward_weights"].copy()
            epoch_est = self.step_counter // 32
            msg = f"[Curriculum] Stage {self.curriculum_stage}: {stage_cfg['label']} (step {self.step_counter}, epoch ~{epoch_est})"
            print(f"\n{msg}")
            if not hasattr(self, '_tb_scalars'):
                self._tb_scalars = {}
            self._tb_scalars["curriculum/stage"] = float(self.curriculum_stage)
            try:
                with open("curriculum_transitions.log", "a") as f:
                    import datetime
                    f.write(f"{datetime.datetime.now().isoformat()}  {msg}\n")
            except Exception:
                pass

    def post_physics_step(self):
        self._update_curriculum()
        # ENV_AUDIT E10: check_game_state reads the sim tensors, which are only refreshed inside
        # super().post_physics_step(), so out-of-bounds and hits used the previous step's positions.
        # Refreshing first is idempotent (the base class refreshes again).
        if self.game_state_fresh:
            self._refresh_sim_tensors()
        self.out_bound, self.red_win, self.green_win = self.check_game_state()
        self.step_counter += 1
        super().post_physics_step()
        
        if (humanoid_amp.HACK_OUTPUT_MOTION):
            self._hack_output_motion_target()

        return
  
    def _sample_ref_state(self, env_ids):
        motion_ids, motion_times, root_pos, root_rot, dof_pos, root_vel, root_ang_vel, dof_vel,  rb_pos, rb_rot, body_vel, body_ang_vel = super()._sample_ref_state(env_ids)
        return motion_ids, motion_times, root_pos, root_rot, dof_pos, root_vel, root_ang_vel, dof_vel,  rb_pos, rb_rot, body_vel, body_ang_vel
    
    def _reset_ref_state_init(self, env_ids):
        if self.win_counter_per_env:
            self.sword_hit_history[env_ids] = 0
        else:
            self.sword_hit_history[:] = 0
        
        num_envs = env_ids.shape[0]
        
        root_pos_list, root_rot_list, dof_pos_list, root_vel_list, root_ang_vel_list, dof_vel_list, rb_pos_list, rb_rot_list, body_vel_list, body_ang_vel_list = [], [], [], [], [], [], [], [], [], []
        for i in range(self.num_agents):
            motion_ids, motion_times, root_pos, root_rot, dof_pos, root_vel, root_ang_vel, dof_vel, rb_pos, rb_rot, body_vel, body_ang_vel = self._sample_ref_state(env_ids)

            old_root_pos = root_pos.clone()
            old_root_rot = root_rot.clone()
            half = self._spawn_half_dist[env_ids]   # (n,) per-env spawn distance
            root_pos[:, 0] = 0.0
            if self.lateral_spawn_jitter > 0:
                # per-env, per-agent sideways offset so lunges arrive off the centerline (varied angle)
                root_pos[:, 0] = (torch.rand(num_envs, device=self.device) * 2 - 1) * self.lateral_spawn_jitter
            if i%2 == 0:
                root_pos[:, 1] = -half
                root_rot[:] = torch.tensor([[0.    , 0.    , 0.7071, 0.7071]]).to(self.device)
            else:
                root_pos[:, 1] = half
                root_rot[:] = torch.tensor([[0.    ,  0.    , -0.7071,  0.7071]]).to(self.device)
            if self.heading_spawn_jitter > 0:
                dyaw = (torch.rand(num_envs, device=self.device) * 2 - 1) * self.heading_spawn_jitter
                yq = torch.zeros((num_envs, 4), device=self.device)
                yq[:, 2] = torch.sin(dyaw / 2); yq[:, 3] = torch.cos(dyaw / 2)
                root_rot[:] = quat_mul(yq, root_rot)

            # Keep dof_pos from the sampled motion frame (use a standing motion file).
            # Zeroing dof_pos gives the SMPL rest pose (T-pose, legs spread), which
            # started agents off-balance. Rigidly transform the sampled rigid bodies
            # into the new root frame so first-frame observations match the sim state.
            delta_quat = quat_mul(root_rot, quat_conjugate(old_root_rot))
            B, J = rb_pos.shape[0], rb_pos.shape[1]
            flat_quat = delta_quat[:, None, :].expand(B, J, 4).reshape(-1, 4)
            rb_pos = quat_rotate(flat_quat, (rb_pos - old_root_pos[:, None, :]).reshape(-1, 3)).reshape(B, J, 3) + root_pos[:, None, :]
            rb_rot = quat_mul(flat_quat, rb_rot.reshape(-1, 4)).reshape(B, J, 4)

            root_vel[:] = 0
            root_ang_vel[:] = 0
            dof_vel[:] = 0
            body_vel[:] = 0
            body_ang_vel[:] = 0

            root_pos_list.append(root_pos); root_rot_list.append(root_rot); dof_pos_list.append(dof_pos); root_vel_list.append(root_vel); root_ang_vel_list.append(root_ang_vel); dof_vel_list.append(dof_vel)
            rb_pos_list.append(rb_pos); rb_rot_list.append(rb_rot); body_vel_list.append(body_vel); body_ang_vel_list.append(body_ang_vel)
        
        self._set_env_state(env_ids=env_ids, root_pos_list=root_pos_list, root_rot_list=root_rot_list, dof_pos_list=dof_pos_list, \
            root_vel_list=root_vel_list, root_ang_vel_list=root_ang_vel_list, dof_vel_list=dof_vel_list, rigid_body_pos_list=rb_pos_list, rigid_body_rot_list=rb_rot_list,\
                rigid_body_vel_list=body_vel_list, rigid_body_ang_vel_list=body_ang_vel_list)

        self._reset_ref_env_ids = env_ids
        self._reset_ref_motion_ids = motion_ids
        self._reset_ref_motion_times = motion_times
        self._motion_start_times[env_ids] = motion_times
        self._sampled_motion_ids[env_ids] = motion_ids
        if flags.follow:
            self.start = True  ## Updating camera when reset
        return
    
    def _reset_env_tensors(self, env_ids):
        super()._reset_env_tensors(env_ids)

        return
    
    def _push_robots(self, env_ids):
        """ Random pushes the robots. Emulates an impulse by setting a randomized base velocity. 
        """
        max_vel = 5
        random_agent = np.random.randint(0, self.num_agents)
        
        self._humanoid_root_states_list[random_agent][env_ids, 7:9] = torch_rand_float(-max_vel, max_vel, (len(env_ids), 2), device=self.device) # lin vel x/y
        self.gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self._root_states))

    def pre_physics_step(self, actions):
        super().pre_physics_step(actions)
        
        for i in range(self.num_agents):
            self._prev_root_pos_list[i] = self._humanoid_root_states_list[i][..., 0:3].clone()

        return
    
    def _init_body_capsules(self):
        """Collision shapes of every non-sword body (from the robot MJCF) as capsules in the body
        frame, for body_contact(). Boxes become a capsule along their longest axis with radius =
        the 2nd-largest half-extent. R_Hand carries only the sword meshes, so it is skipped."""
        import xml.etree.ElementTree as ET
        root = ET.parse(self.cfg.robot.asset["assetFileName"]).getroot()
        ids, A, B, R = [], [], [], []
        for body in root.iter('body'):
            name = body.get('name')
            if name not in self._body_names:
                continue
            for g in body.findall('geom'):
                if g.get('type') == 'capsule':
                    ft = [float(v) for v in g.get('fromto').split()]
                    a, b, r = ft[:3], ft[3:], float(g.get('size').split()[0])
                    ids.append(self._body_names.index(name)); A.append(a); B.append(b); R.append(r)
                elif g.get('type') == 'box':
                    # a row of capsules along the longest axis, radius = smallest half-extent, spread
                    # over the middle axis: covers the box to within ~ the smallest half-extent
                    c = torch.tensor([float(v) for v in g.get('pos').split()])
                    h = torch.tensor([float(v) for v in g.get('size').split()])
                    lo, mid, hi = torch.argsort(h).tolist()
                    r = float(h[lo])
                    ax = torch.zeros(3); ax[hi] = max(float(h[hi]) - r, 0.0)
                    span = max(float(h[mid]) - r, 0.0)
                    n = int(torch.ceil(torch.tensor(span / r))) + 1 if span > 0 else 1
                    for o in torch.linspace(-span, span, n).tolist():
                        off = torch.zeros(3); off[mid] = o
                        ids.append(self._body_names.index(name))
                        A.append((c + off - ax).tolist()); B.append((c + off + ax).tolist()); R.append(r)
                else:
                    continue        # sword hilt / blade meshes
        d = self.device
        self._cap_ids = torch.tensor(ids, dtype=torch.long, device=d)
        self._cap_a = torch.tensor(A, device=d)
        self._cap_b = torch.tensor(B, device=d)
        self._cap_r = torch.tensor(R, device=d)

    def body_contact(self, margin=None):
        """(N,) bool: some non-sword body of agent 0 is within `margin` of touching some non-sword
        body of agent 1 (capsule-capsule distance < r1 + r2 + margin). Blade contact is excluded."""
        if not hasattr(self, '_cap_ids'):
            self._init_body_capsules()
        if margin is None:
            margin = self.body_contact_margin
        ends = []
        for i in range(2):
            pos = self._rigid_body_pos_list[i][:, self._cap_ids]            # (N,M,3)
            rot = self._rigid_body_rot_list[i][:, self._cap_ids]            # (N,M,4)
            N, M = pos.shape[:2]
            rf = rot.reshape(-1, 4)
            a = pos + quat_rotate(rf, self._cap_a.expand(N, M, 3).reshape(-1, 3)).view(N, M, 3)
            b = pos + quat_rotate(rf, self._cap_b.expand(N, M, 3).reshape(-1, 3)).view(N, M, 3)
            ends.append((a, b))
        dist = seg_seg_dist(ends[0][0][:, :, None], ends[0][1][:, :, None],
                            ends[1][0][:, None, :], ends[1][1][:, None, :])      # (N,M,M)
        rsum = self._cap_r[:, None] + self._cap_r[None, :]
        g = (dist - rsum).flatten(1)
        self._body_contact_gap, self._body_contact_pair = g.min(dim=-1)        # (N,) closest surface gap, pair id
        hit = self._body_contact_gap < margin
        if self.body_contact_debug:     # histogram of (agent-0 body, agent-1 body) closest pairs at contact
            if not hasattr(self, '_bc_hist'):
                self._bc_hist = torch.zeros(g.shape[1], device=g.device)
            self._bc_hist += torch.bincount(self._body_contact_pair[hit], minlength=g.shape[1]).float()
            # independent check: net contact force on the two flagged bodies at detection
            Mc = self._cap_ids.shape[0]
            k = self._body_contact_pair[hit]
            f0 = torch.linalg.norm(self._contact_forces_list[0][hit, self._cap_ids[k // Mc]], dim=-1)
            f1 = torch.linalg.norm(self._contact_forces_list[1][hit, self._cap_ids[k % Mc]], dim=-1)
            if not hasattr(self, '_bc_force'):
                self._bc_force = []
            self._bc_force.append(torch.stack([f0, f1, self._body_contact_gap[hit]], -1).cpu())
        return hit

    def body_contact_report(self, top=12):
        if not hasattr(self, '_bc_hist'):
            return
        M = self._cap_ids.shape[0]
        tot = self._bc_hist.sum().clamp_min(1)
        v, ix = torch.sort(self._bc_hist, descending=True)
        if getattr(self, '_bc_force', None):
            F = torch.cat(self._bc_force)
            fmax = F[:, :2].max(-1).values
            print(f"[bc] detections {F.shape[0]}: force>10N on a flagged body {float((fmax > 10).float().mean()):.3f}, "
                  f">50N {float((fmax > 50).float().mean()):.3f}; median gap {float(F[:, 2].median()):.4f} m")
        for c, k in zip(v[:top].tolist(), ix[:top].tolist()):
            a, b = self._body_names[self._cap_ids[k // M]], self._body_names[self._cap_ids[k % M]]
            print(f"[bc] {a:>10s} (agent0) - {b:<10s} (agent1)  {c / float(tot):.3f}")

    def get_sword_tip_pos(self):
        extend_curr_pos_list = []
        for i in range(self.num_agents):
            body_pos = self._rigid_body_pos_list[i]
            body_rot = self._rigid_body_rot_list[i]
            extend_curr_pos = torch_utils.my_quat_rotate(body_rot[:, self._hand_ids].reshape(-1, 4), self.extend_body_pos[:, ].reshape(-1, 3)).view(self.num_envs, -1, 3) + body_pos[:, self._hand_ids]
            extend_curr_pos_list.append(extend_curr_pos)
        return extend_curr_pos_list
    
    def check_sword_hit(self):
        sword_tip_pos_list = self.get_sword_tip_pos()
        # Lazily seed swept-path state so the swept segment is a clean single-step continuation and
        # never spans an episode reset.
        if self.hit_swept:
            if (self._swept_prev_tip_list is None) or (self._swept_prev_progress is None):
                self._swept_prev_tip_list = [p.clone() for p in sword_tip_pos_list]
                self._swept_prev_progress = self.progress_buf.clone()
            # Frames that are NOT a clean +1 continuation (first frame, or the frame after a reset)
            # fall back to the instantaneous tip, so no phantom cross-episode segment is ever swept.
            fresh = (self.progress_buf != self._swept_prev_progress + 1)  # (N,)

        sword_hit_list = []
        for i in range(self.num_agents):
            sword_tip_pos = sword_tip_pos_list[i] # my sword tip
            target_pos = self._rigid_body_pos_list[1 - i][:, self._target_ids] # hit target pos
            # tip-to-target distance and blade-segment (hand->tip) closest distance, always both.
            tip_dist = torch.linalg.norm(sword_tip_pos - target_pos, dim=-1)   # (N,k)
            a = self._rigid_body_pos_list[i][:, self._hand_ids]      # (N,1,3) blade base (hand)
            ab = sword_tip_pos - a                                   # (N,1,3)
            ap = target_pos - a                                      # (N,k,3)
            t = ((ap * ab).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-6)).clamp(0.0, 1.0)  # (N,k)
            seg_dist = torch.linalg.norm(target_pos - (a + t[..., None] * ab), dim=-1)   # (N,k)
            dist = seg_dist if self.hit_use_blade else tip_dist
            distance_check = dist < self.hit_dist
            # exclude broadside slaps: the tip must be ~the closest point of the blade (a thrust)
            distance_check = distance_check & ((tip_dist - seg_dist) < self.tip_lead_margin)
            contact_check = torch.norm(self._contact_forces_list[1 - i][:, self._target_ids], dim = -1) > 50
            per_target = torch.logical_and(distance_check, contact_check)   # instantaneous hit (N,k)

            if self.hit_swept:
                # Swept tip path over the last control step: point-to-segment dist, prev_tip->cur_tip.
                prev_tip = self._swept_prev_tip_list[i]
                seg_a = torch.where(fresh[:, None, None], sword_tip_pos, prev_tip)   # (N,1,3)
                sab = sword_tip_pos - seg_a                          # (N,1,3) tip displacement
                sap = target_pos - seg_a                             # (N,k,3)
                st = ((sap * sab).sum(-1) / (sab * sab).sum(-1).clamp_min(1e-9)).clamp(0.0, 1.0)   # (N,k)
                swept_dist = torch.linalg.norm(target_pos - (seg_a + st[..., None] * sab), dim=-1) # (N,k)
                disp = torch.linalg.norm(sab, dim=-1)                # (N,1) tip travel this step
                blade = sword_tip_pos - a                            # (N,1,3) blade axis (hand->tip)
                align = (sab * blade).sum(-1) / (disp.clamp_min(1e-9) * torch.linalg.norm(blade, dim=-1).clamp_min(1e-9))  # (N,1)
                # Committed thrust: tip travelled far enough this step AND moved along the blade axis
                # (tip-first), not sideways. Geometric only (no >50N gate) so it catches fast passes
                # that leave no lasting contact force.
                thrust = (disp > self.swept_min_disp) & (align > self.swept_align_min)   # (N,1)
                swept_check = (swept_dist < self.hit_dist) & thrust  # (N,k) & (N,1) -> (N,k)
                per_target = per_target | swept_check

            sword_hit = torch.any(per_target, dim = -1)[:, None] # my sword hit.
            if flags.test and sword_hit.sum() > 0:
                if i == 0: print("Green Hit")
                if i == 1: print("Red Hit")

            sword_hit_list.append(sword_hit)

        if self.hit_swept:
            self._swept_prev_tip_list = [p.clone() for p in sword_tip_pos_list]
            self._swept_prev_progress = self.progress_buf.clone()

        return sword_hit_list
    
    def check_game_state(self):
        fuzzy = 0.1
        out_bound = torch.zeros(self.num_envs).to(self.device).bool()
        for i in range(self.num_agents):
            root_pos = self._humanoid_root_states_list[i][..., 0:3]
            out_bound += torch.logical_or(torch.logical_or(root_pos[..., 0] < self.bounding_box[0] - fuzzy,   root_pos[..., 0] > self.bounding_box[1] + fuzzy),   torch.logical_or(root_pos[..., 1] < self.bounding_box[2] - fuzzy,  root_pos[..., 1] > self.bounding_box[3] + fuzzy))

        #### TODO check hitting
        self.sword_hit_list = self.check_sword_hit()
        self.sword_hit_history[:, 0:1] += self.sword_hit_list[0].float()
        self.sword_hit_history[:, 1:2] += self.sword_hit_list[1].float()
        
        
        green_win = self.sword_hit_history[:, 0] > self.win_frame_hit
        red_win = self.sword_hit_history[:, 1] > self.win_frame_hit
        return out_bound, red_win, green_win
    
    def _facing_sorted_bbox(self, root_states, env_ids):
        pts = self.bounding_box_points[env_ids]                                   # (n,2,3)
        if not self.bbox_obs_facing_sorted:
            return pts
        heading = torch_utils.calc_heading_quat(root_states[:, 3:7])              # (n,4)
        fwd = quat_rotate(heading, torch.tensor([1.0, 0.0, 0.0], device=self.device).expand(pts.shape[0], 3))
        proj = ((pts - root_states[:, None, 0:3]) * fwd[:, None, :]).sum(-1)      # (n,2) forward distance
        order = torch.argsort(proj, dim=1)                                         # behind corner first
        return torch.gather(pts, 1, order[..., None].expand(-1, -1, 3))

    def _compute_task_obs(self, env_ids=None):
        
        obs_list = []
        if env_ids is None:
            env_ids = torch.arange(self.num_envs).to(self.device)
        num_envs = env_ids.shape[0]
        sword_tip_pos_list = self.get_sword_tip_pos()
        for i in range(self.num_agents):
            root_states = self._humanoid_root_states_list[i][env_ids]
            body_pos = self._rigid_body_pos_list[i][env_ids]
            contact_force = self._contact_forces_list[i][env_ids]
            contact_force_norm = torch.linalg.norm(contact_force, dim=-1)
            self_sword_pos = sword_tip_pos_list[i][env_ids]
            
            if i%2 == 0:
                opponent_root_states = torch.stack([self._humanoid_root_states_list[j][env_ids] for j in range(self.num_agents) if j % 2 != 0], dim = -2) if self.num_agents > 1 else torch.zeros((num_envs, 1, 13)).to(self.device)
                opponent_body_pos = torch.stack([self._rigid_body_pos_list[j][env_ids] for j in range(self.num_agents) if j % 2 != 0], dim = -3) if self.num_agents > 1 else torch.zeros((num_envs, 1, 24, 3)).to(self.device)
                opponent_body_rot = torch.stack([self._rigid_body_rot_list[j][env_ids] for j in range(self.num_agents) if j % 2 != 0], dim = -3) if self.num_agents > 1 else torch.zeros((num_envs, 1, 24, 4)).to(self.device)
                opponent_dof_pos = torch.stack([self._dof_pos_list[j][env_ids]for j in range(self.num_agents) if j % 2 != 0], dim = -2) if self.num_agents > 1 else torch.zeros((num_envs, 1, 69)).to(self.device)
                opponent_dof_vel = torch.stack([self._dof_vel_list[j][env_ids] for j in range(self.num_agents) if j % 2 != 0], dim = -2) if self.num_agents > 1 else torch.zeros((num_envs, 1, 69)).to(self.device)
                opponent_contact_force = torch.stack([self._contact_forces_list[j][env_ids] for j in range(self.num_agents) if j % 2 != 0], dim = -3) if self.num_agents > 1 else torch.zeros((num_envs, 1, 24, 3)).to(self.device)
                opponent_contact_force_norm = torch.linalg.norm(opponent_contact_force, dim=-1)

            else:
                opponent_root_states = torch.stack([self._humanoid_root_states_list[j][env_ids] for j in range(self.num_agents) if j % 2 == 0], dim = -2) if self.num_agents > 1 else torch.zeros((num_envs, 1, 13)).to(self.device)
                opponent_body_pos = torch.stack([self._rigid_body_pos_list[j][env_ids] for j in range(self.num_agents) if j % 2 == 0], dim = -3) if self.num_agents > 1 else torch.zeros((num_envs, 1, 24, 3)).to(self.device)
                opponent_body_rot = torch.stack([self._rigid_body_rot_list[j][env_ids] for j in range(self.num_agents) if j % 2 == 0], dim = -3) if self.num_agents > 1 else torch.zeros((num_envs, 1, 24, 4)).to(self.device)
                opponent_dof_pos = torch.stack([self._dof_pos_list[j][env_ids] for j in range(self.num_agents) if j % 2 == 0], dim = -2) if self.num_agents > 1 else torch.zeros((num_envs, 1, 69)).to(self.device)
                opponent_dof_vel = torch.stack([self._dof_vel_list[j][env_ids] for j in range(self.num_agents) if j % 2 == 0], dim = -2) if self.num_agents > 1 else torch.zeros((num_envs, 1, 69)).to(self.device)
                opponent_contact_force = torch.stack([self._contact_forces_list[j][env_ids] for j in range(self.num_agents) if j % 2 == 0], dim = -3) if self.num_agents > 1 else torch.zeros((num_envs, 1, 24, 3)).to(self.device)
                opponent_contact_force_norm = torch.linalg.norm(opponent_contact_force, dim=-1)

        
            obs = compute_fencing_observation(root_states, body_pos, opponent_root_states[:, 0], opponent_body_pos[:, 0], opponent_body_rot[:, 0], 
                                             opponent_dof_pos[:, 0], opponent_dof_vel[:, 0], contact_force_norm, opponent_contact_force_norm[:, 0], self._facing_sorted_bbox(root_states, env_ids), 
                                             self_sword_pos, self._target_ids)                        
            obs_list.append(obs)
        
        return obs_list

    def _compute_reward(self, actions):
        sword_tip_pos_list = self.get_sword_tip_pos()
        for i in range(self.num_agents):
            root_state = self._humanoid_root_states_list[i]
            prev_root_state = self._prev_root_pos_list[i]
            contact_force = self._contact_forces_list[i]
            body_pos = self._rigid_body_pos_list[i]


            if i % 2 == 0:
                opponent_root_state = torch.stack([self._humanoid_root_states_list[j] for j in range(self.num_agents) if j % 2 != 0], dim = -2) if self.num_agents > 1 else torch.zeros((self.num_envs, 1, 13)).to(self.device)
                opponent_contact_force = torch.stack([self._contact_forces_list[j] for j in range(self.num_agents) if j % 2 != 0], dim = -3) if self.num_agents > 1 else torch.zeros((self.num_envs, 1, 24, 3)).to(self.device)
                opponent_body_pos = torch.stack([self._rigid_body_pos_list[j] for j in range(self.num_agents) if j % 2 != 0], dim = -3) if self.num_agents > 1 else torch.zeros((self.num_envs, 1, 24, 3)).to(self.device)
            else:
                opponent_root_state = torch.stack([self._humanoid_root_states_list[j] for j in range(self.num_agents) if j % 2 == 0], dim = -2) if self.num_agents > 1 else torch.zeros((self.num_envs, 1, 13)).to(self.device)
                opponent_contact_force = torch.stack([self._contact_forces_list[j] for j in range(self.num_agents) if j % 2 == 0], dim = -3) if self.num_agents > 1 else torch.zeros((self.num_envs, 1, 24, 3)).to(self.device)
                opponent_body_pos = torch.stack([self._rigid_body_pos_list[j] for j in range(self.num_agents) if j % 2 == 0], dim = -3) if self.num_agents > 1 else torch.zeros((self.num_envs, 1, 24, 3)).to(self.device)

            contact_force_norm = torch.linalg.norm(contact_force, dim=-1)
            opponent_contact_force_norm = torch.linalg.norm(opponent_contact_force, dim=-1)
            lower_clipped_force = 100.0
            upper_clipped_force = 1200
            
            contact_force_norm[contact_force_norm<lower_clipped_force] = 0
            contact_force_norm[contact_force_norm>upper_clipped_force] = upper_clipped_force
            opponent_contact_force_norm[:, 0][opponent_contact_force_norm[:, 0]<lower_clipped_force] = 0
            opponent_contact_force_norm[:, 0][opponent_contact_force_norm[:, 0]>upper_clipped_force] = upper_clipped_force

            self_fallen = compute_humanoid_reset_in_reward(self.reset_buf, self.progress_buf, self._foot_ids, body_pos, self._enable_early_termination, self._termination_heights)
            opponent_fallen = compute_humanoid_reset_in_reward(self.reset_buf, self.progress_buf, self._foot_ids, opponent_body_pos[:, 0], self._enable_early_termination, self._termination_heights)
            sword_tip_pos = sword_tip_pos_list[i]
            
            sword_hit_state = torch.cat([self.sword_hit_list[i], self.sword_hit_list[1-i]], dim = -1)
            
            reward, reward_raw = compute_fencing_reward(root_state, prev_root_state, body_pos, self_fallen, opponent_fallen,
                                                        contact_force_norm, opponent_contact_force_norm[:,0],
                                                        opponent_root_state[:, 0],  opponent_body_pos[:, 0], sword_tip_pos, sword_hit_state, self._target_ids, self.dt, self.reward_weights)
            self.rew_buf[i*self.num_envs:(i+1)*self.num_envs] = reward
            if self.bout_rules:
                self._br_raw[i] = reward_raw

            if i == 0:
                # stash the learner's raw reward components [vel,facing,strike,terminate,hit]
                # so the strategy env can build an offense-only dense signal (see macro_step).
                self._last_reward_raw = reward_raw
                # --- W&B per-component logging (every 32 steps ≈ 1 rl_games epoch) ---
                if not hasattr(self, '_reward_acc'):
                    self._reward_acc = {'vel': 0., 'facing': 0., 'strike': 0., 'terminate': 0., 'hit': 0., 'total': 0.}
                    self._reward_acc_n = 0
                rr_mean = reward_raw.mean(0)
                self._reward_acc['vel']       += rr_mean[0].item()
                self._reward_acc['facing']    += rr_mean[1].item()
                self._reward_acc['strike']    += rr_mean[2].item()
                self._reward_acc['terminate'] += rr_mean[3].item()
                self._reward_acc['hit']       += rr_mean[4].item()
                self._reward_acc['total']     += reward.mean().item()
                self._reward_acc_n            += 1
                if self._reward_acc_n >= 32:
                    rw = self.reward_weights
                    if not hasattr(self, '_tb_scalars'):
                        self._tb_scalars = {}
                    for k, wk in [('vel','reward_v'),('facing','reward_f'),('strike','reward_s'),('terminate','reward_t'),('hit','reward_h')]:
                        raw = self._reward_acc[k] / self._reward_acc_n
                        self._tb_scalars[f'rewards_raw/{k}']      = raw
                        self._tb_scalars[f'rewards_weighted/{k}'] = raw * rw[wk]
                    self._tb_scalars['rewards_raw/total'] = self._reward_acc['total'] / self._reward_acc_n
                    for k in self._reward_acc:
                        self._reward_acc[k] = 0.
                    self._reward_acc_n = 0

            if flags.test and i == 0:
                if not hasattr(self, '_reward_log'):
                    import atexit, csv
                    self._reward_log = []
                    def _dump_reward_log(log=self._reward_log):
                        if not log:
                            return
                        path = 'reward_analysis.csv'
                        with open(path, 'w', newline='') as f:
                            csv.writer(f).writerow(['step_counter', 'episode_step', 'vel', 'facing', 'strike', 'terminate', 'hit', 'total', 'w_vel', 'w_facing', 'w_strike', 'w_terminate', 'w_hit'])
                            csv.writer(f).writerows(log)
                        print(f"[Reward Analysis] {len(log)} steps saved to {path}")
                    atexit.register(_dump_reward_log)
                rw = self.reward_weights
                rr = reward_raw[0]
                self._reward_log.append([
                    self.step_counter, self.progress_buf[0].item(),
                    rr[0].item(), rr[1].item(), rr[2].item(), rr[3].item(), rr[4].item(),
                    reward[0].item(),
                    rw['reward_v'], rw['reward_f'], rw['reward_s'], rw['reward_t'], rw['reward_h'],
                ])
            
        if flags.test:
            np.set_printoptions(precision=4, suppress=1)
            if self.green_win.sum() > 0:
                print("Green Win!!")
                # import ipdb; ipdb.set_trace()
            elif self.red_win.sum() > 0:
                print("Red Win!!")
                
        return
    
    

    def _compute_reset(self):
        stage_cfg = self.curriculum_stages[self.curriculum_stage]
        if stage_cfg.get("enable_win_conditions", True):
            game_done = torch.logical_or(self.out_bound, torch.logical_or(self.red_win, self.green_win))
        else:
            game_done = self.out_bound  # stage 0: only out-of-bounds resets, not scoring

        self.reset_buf[:], self._terminate_buf[:] = compute_humanoid_reset(self.reset_buf, self.progress_buf,
                                                           self._contact_forces_list, self._contact_body_ids,
                                                           self._rigid_body_pos_list,
                                                           self._strike_body_ids, self.max_episode_length,
                                                           self._enable_early_termination, self._termination_heights, self.num_agents)

        self.reset_buf[:], self._terminate_buf[:] = torch.logical_or(self.reset_buf, game_done), torch.logical_or(self._terminate_buf, game_done)
        return
    
    def _draw_task(self):
        # build retangle for boxing area
        if self.first_in:
            self.gym.clear_lines(self.viewer)
            fuzzy = 0.01
            x_min, x_max, y_min, y_max = self.bounding_box[0], self.bounding_box[1], self.bounding_box[2], self.bounding_box[3]
            for i, env_ptr in enumerate(self.envs):
                bbox = np.array([x_min + fuzzy , x_max - fuzzy, y_min + fuzzy, y_max - fuzzy , 0.05])
                vertices = np.array([
                        [bbox[0], bbox[2], bbox[4]],  # x_min, y_min, z_i
                        [bbox[1], bbox[2], bbox[4]],  # x_max, y_min, z_i
                        [bbox[1], bbox[3], bbox[4]],  # x_max, y_max, z_i
                        [bbox[0], bbox[3], bbox[4]],  # x_min, y_max, z_i
                    ])
                
                lines = np.array([
                        [vertices[0], vertices[1]],
                        [vertices[1], vertices[2]],
                        [vertices[2], vertices[3]],
                        [vertices[3], vertices[0]],], dtype=np.float32)
                
                cols = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
                for line in lines:
                    self.gym.add_lines(self.viewer, env_ptr, 1, line, cols)
        
        sword_tip_pos_list = self.get_sword_tip_pos()
        for i in range(self.num_agents):
            for env_id in range(self.num_envs):
                sword_tip_pos = sword_tip_pos_list[i]
                sphere_geom_marker = gymutil.WireframeSphereGeometry(0.05, 10, 10, None, color=(0.0, 1, 0.0) )
                sphere_pose = gymapi.Transform(gymapi.Vec3(sword_tip_pos[env_id,  0, 0], sword_tip_pos[env_id,  0, 1], sword_tip_pos[env_id, 0, 2]), r=None)
                gymutil.draw_lines(sphere_geom_marker, self.gym, self.viewer, self.envs[env_id], sphere_pose) 


    def _hack_output_motion_target(self):
        if (not hasattr(self, '_output_motion_target_pos')):
            self._output_motion_target_pos = []
            self._output_motion_target_rot = []

        tar_pos = self._target_states[0, 0:3].cpu().numpy()
        self._output_motion_target_pos.append(tar_pos)

        tar_rot = self._target_states[0, 3:7].cpu().numpy()
        self._output_motion_target_rot.append(tar_rot)
        
        reset = self.reset_buf[0].cpu().numpy() == 1

        if (reset and len(self._output_motion_target_pos) > 1):
            output_tar_pos = np.array(self._output_motion_target_pos)
            output_tar_rot = np.array(self._output_motion_target_rot)
            output_data = np.concatenate([output_tar_pos, output_tar_rot], axis=-1)
            np.save('output/record_tar_motion.npy', output_data)

            self._output_motion_target_pos = []
            self._output_motion_target_rot = []
        return


class HumanoidFencingZ(HumanoidFencing):
    def __init__(self, cfg, sim_params, physics_engine, device_type, device_id, headless):
        super().__init__(cfg=cfg, sim_params=sim_params, physics_engine=physics_engine, device_type=device_type, device_id=device_id, headless=headless)
        self.initialize_z_models()
        # Same fall rule as the drills env (ENV_AUDIT E4): end the bout when either head is below
        # fall_head_height. Used by the flat baseline so both methods train under the same termination.
        self.fall_termination = cfg["env"].get("fall_termination", False)
        self.fall_head_height = cfg["env"].get("fall_head_height", 0.5)
        self._fall_head_id = self._build_key_body_ids_tensor(["Head"])
        self._br_pelvis_id = self._build_key_body_ids_tensor(["Pelvis"])
        self._br_chest_id = self._build_key_body_ids_tensor(["Chest"])
        self._br_left_arm_ids = self._build_key_body_ids_tensor(["L_Shoulder", "L_Elbow", "L_Hand"])
        return
    
    def step(self, actions):
        super().step_z(actions)
        return
    
    def _setup_character_props(self, key_bodies):
        super()._setup_character_props(key_bodies)
        super()._setup_character_props_z()
        return
    
    def _compute_reset(self):
        stage_cfg = self.curriculum_stages[self.curriculum_stage]
        if stage_cfg.get("enable_win_conditions", True):
            game_done = torch.logical_or(self.out_bound, torch.logical_or(self.red_win, self.green_win))
        else:
            game_done = self.out_bound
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
                fallen |= self._rigid_body_pos_list[i][:, self._fall_head_id[0], 2] < self.fall_head_height
            fallen &= self.progress_buf > 1
            self.reset_buf[:] = torch.logical_or(self.reset_buf, fallen)
            self._terminate_buf[:] = torch.logical_or(self._terminate_buf, fallen)
        if self.bout_rules:
            self._apply_bout_rules(stage_cfg.get("enable_win_conditions", True))
        return

    def _apply_bout_rules(self, win_on):
        """See bout_rules in __init__. Mirrors HumanoidFencingStrategy.macro_step per physics step."""
        N = self.num_envs
        r0, r1 = self._humanoid_root_states_list[0], self._humanoid_root_states_list[1]
        gap = torch.linalg.norm(r0[..., 0:2] - r1[..., 0:2], dim=-1)
        contact = gap < self._br_contact_term_dist
        if self.body_contact_term:
            contact = contact | self.body_contact()
        self.reset_buf[:] = self.reset_buf | contact
        self._terminate_buf[:] = self._terminate_buf | contact
        done = self.reset_buf.bool()
        green = self.green_win.bool() & done & win_on
        red = self.red_win.bool() & done & win_on
        is_win = green | red
        bb = self.bounding_box
        w = self.reward_weights
        soft = torch.clamp_min(self._br_contact_pen_dist - gap, 0.0)
        # _compute_reset uses compute_humanoid_reset (with early termination) until warmup_time; count
        # those endings as the fallen agent's fall, or ending the bout early escapes the time cost.
        early = self._enable_early_termination and not (self.step_counter > self.warmup_time or flags.test)
        oob_any = torch.zeros_like(done)
        fall_any = torch.zeros_like(done)
        for i in range(2):
            rs = self._humanoid_root_states_list[i]
            own_oob = (rs[:, 0] < bb[0]) | (rs[:, 0] > bb[1]) | (rs[:, 1] < bb[2]) | (rs[:, 1] > bb[3])
            own_fell = (self._rigid_body_pos_list[i][:, self._fall_head_id[0], 2] < self.fall_head_height
                        if self.fall_termination else torch.zeros_like(own_oob))
            if early:   # warmup-phase early termination (any non-contact body below termination height)
                low = self._rigid_body_pos_list[i][..., 2] < self._termination_heights
                low[:, self._contact_body_ids] = False
                own_fell = own_fell | (low.any(dim=-1) & (self.progress_buf > 1))
            oob_any |= own_oob
            fall_any |= own_fell
            outcome = (green.float() - red.float()) * (1.0 if i == 0 else -1.0)
            bad = (contact | own_oob | own_fell) & done & ~is_win
            outcome = torch.where(bad, torch.full_like(outcome, -self._br_contact_term_pen), outcome)
            if self._br_reward == "original":
                continue        # rew_buf keeps the SMPLOlympics reward from _compute_reward
            rr = self._br_raw[i]
            dense = w['reward_s'] * rr[:, 2] + w['reward_t'] * rr[:, 3] + w['reward_h'] * rr[:, 4]
            if self._br_posture_w > 0 or self._br_arm_back_w > 0:
                body = self._rigid_body_pos_list[i]
                chest = body[:, self._br_chest_id[0]]
                spine_up = torch.nn.functional.normalize(chest - body[:, self._br_pelvis_id[0]], dim=-1)
                hunch = 1.0 - torch.clamp(spine_up[:, 2], 0.0, 1.0)
                opp = self._humanoid_root_states_list[1 - i][:, 0:2]
                tar_dir = torch.nn.functional.normalize(opp - rs[:, 0:2], dim=-1)
                arm_fwd = torch.sum((body[:, self._br_left_arm_ids, 0:2] - chest[:, None, 0:2]) * tar_dir[:, None, :], dim=-1)
                arm_back = torch.clamp(arm_fwd.max(dim=-1).values / 0.3, 0.0, 1.0)
                dense = dense - self._br_posture_w * hunch - self._br_arm_back_w * arm_back
            self.rew_buf[i * N:(i + 1) * N] = (outcome * done.float() - self._br_contact_pen_w * soft
                                               - self._br_time_pen_w + self._br_dense_mix * dense)
        # end-cause tally for logging (fractions of ended bouts), flushed every ~32 steps
        a = self._br_acc
        a["done"] += float(done.sum())
        a["touch"] += float(is_win.sum())
        a["contact"] += float((done & contact & ~is_win).sum())
        a["oob"] += float((done & oob_any & ~contact & ~is_win).sum())
        a["fall"] += float((done & fall_any & ~oob_any & ~contact & ~is_win).sum())
        a["timeout"] += float((done & ~fall_any & ~oob_any & ~contact & ~is_win).sum())
        if a["done"] >= 32 * 8:
            if not hasattr(self, '_tb_scalars'):
                self._tb_scalars = {}
            for k in ["touch", "contact", "oob", "fall", "timeout"]:
                self._tb_scalars[f"bout/{k}"] = a[k] / a["done"]
            for k in a:
                a[k] = 0.
        return


def seg_seg_dist(p1, q1, p2, q2):
    """Closest distance between segments p1-q1 and p2-q2 (broadcast over leading dims)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a = (d1 * d1).sum(-1).clamp_min(1e-9)
    e = (d2 * d2).sum(-1).clamp_min(1e-9)
    f = (d2 * r).sum(-1)
    c = (d1 * r).sum(-1)
    b = (d1 * d2).sum(-1)
    den = (a * e - b * b).clamp_min(1e-9)
    s = ((b * f - c * e) / den).clamp(0.0, 1.0)
    t = (b * s + f) / e
    t_c = t.clamp(0.0, 1.0)
    s = torch.where(t != t_c, ((b * t_c - c) / a).clamp(0.0, 1.0), s)
    c1 = p1 + d1 * s[..., None]
    c2 = p2 + d2 * t_c[..., None]
    return torch.linalg.norm(c1 - c2, dim=-1)

#####################################################################
###=========================jit functions=========================###
#####################################################################

# borrow from NCP https://github.com/Tencent-RoboticsX/NCP/blob/master/ncp/env/tasks/humanoid_boxing.py
@torch.jit.script
def compute_fencing_observation(self_root_state, self_body_pos, oppo_root_state, oppo_body_pos, oppo_body_rot,
                                  oppo_dof_pos, oppo_dof_vel, self_contact_norm, oppo_contact_norm, bounding_box_points,
                                  self_hand_pos, target_ids):
    # type: (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor) -> Tensor
    
    # root info
    self_root_pos = self_root_state[:, 0:3]
    self_root_rot = self_root_state[:, 3:7]
    oppo_root_pos = oppo_root_state[:, 0:3]
    oppo_root_rot = oppo_root_state[:, 3:7]
    oppo_root_vel = oppo_root_state[:, 7:10]

    heading_rot_inv = torch_utils.calc_heading_quat_inv(self_root_rot)
    root_pos_diff = oppo_root_pos - self_root_pos
    root_pos_diff[..., -1] = oppo_root_pos[..., -1]
    local_root_pos_diff = torch_utils.quat_rotate(heading_rot_inv, root_pos_diff)

    local_tar_rot = torch_utils.quat_mul(heading_rot_inv, oppo_root_rot)
    local_root_rot_obs = torch_utils.quat_to_tan_norm(local_tar_rot)

    local_oppo_vel = torch_utils.quat_rotate(heading_rot_inv, oppo_root_vel)

    oppo_body_pos_diff = oppo_body_pos - self_root_pos[:, None]
    flat_oppo_body_pos_diff = oppo_body_pos_diff.view(oppo_body_pos_diff.shape[0] * oppo_body_pos_diff.shape[1],
                                              oppo_body_pos_diff.shape[2])
    heading_rot_inv_expand = heading_rot_inv.unsqueeze(-2)
    heading_rot_inv_expand = heading_rot_inv_expand.repeat((1, oppo_body_pos_diff.shape[1], 1))

    flat_heading_rot = heading_rot_inv_expand.view(heading_rot_inv_expand.shape[0] * heading_rot_inv_expand.shape[1],
                                               heading_rot_inv_expand.shape[2])
    local_flat_oppo_body_pos_diff =  torch_utils.quat_rotate(flat_heading_rot, flat_oppo_body_pos_diff)
    local_flat_oppo_body_pos_diff = local_flat_oppo_body_pos_diff.view(oppo_body_pos_diff.shape[0], oppo_body_pos_diff.shape[1] * oppo_body_pos_diff.shape[2])

    
    self_hand_pos = self_hand_pos.unsqueeze(-2)
    oppo_target_pos = oppo_body_pos[:, target_ids, :].unsqueeze(-3).repeat((1, self_hand_pos.shape[1], 1, 1))
    global_target_hand_pos_diff = (oppo_target_pos - self_hand_pos).view(-1, 3)
    flat_heading_rot = heading_rot_inv.unsqueeze(-2).repeat((1, global_target_hand_pos_diff.shape[0] // heading_rot_inv.shape[0], 1))
    
    local_target_hand_pos_diff = torch_utils.quat_rotate(flat_heading_rot.view(-1, 4), global_target_hand_pos_diff)
    local_target_hand_pos_diff = local_target_hand_pos_diff.view(flat_heading_rot.shape[0], -1)

    local_bounding_pos = bounding_box_points - self_root_pos[:, None]
    local_bounding_pos = torch_utils.my_quat_rotate(heading_rot_inv[:, None].repeat(1, 2, 1).view(-1, 4), local_bounding_pos.view(-1, 3))[..., :2].reshape(self_root_pos.shape[0], -1)

    obs = torch.cat([local_root_pos_diff, local_root_rot_obs, local_oppo_vel, local_flat_oppo_body_pos_diff,
                     local_target_hand_pos_diff, self_contact_norm, oppo_contact_norm, local_bounding_pos], dim=-1)
    return obs


@torch.jit.script
def compute_fencing_reward(root_state, prev_root_pos, body_pos, self_terminated, oppo_terminated, self_force_norm, oppo_force_norm, tar_pos, tar_body_pos, sword_tip_pos, hit_state, target_ids, dt, reward_weights):
    # type: (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, float, Dict[str, float]) -> Tuple[Tensor, Tensor]
    reward_f, reward_v, reward_s, reward_t, reward_h = reward_weights['reward_f'], reward_weights['reward_v'], reward_weights['reward_s'], reward_weights['reward_t'], reward_weights['reward_h']

    tar_speed = 1.0
    vel_err_scale = 4.0
    facing_err_scale = 2.0

    root_pos = root_state[..., 0:3]
    root_rot = root_state[..., 3:7]
    tar_dir = tar_pos[..., 0:2] - root_pos[..., 0:2]
    tar_dir = torch.nn.functional.normalize(tar_dir, dim=-1)
    delta_root_pos = root_pos - prev_root_pos
    root_vel = delta_root_pos / dt
    tar_dir_speed = torch.sum(tar_dir * root_vel[..., :2], dim=-1)
    
    tar_vel_err = tar_speed - tar_dir_speed
    tar_vel_err = torch.clamp_min(tar_vel_err, 0.0)
    vel_reward = torch.exp(-vel_err_scale * (tar_vel_err * tar_vel_err))
    speed_mask = tar_dir_speed <= 0
    vel_reward[speed_mask] = 0

    heading_rot_inv = torch_utils.calc_heading_quat_inv(root_rot)

    tar_dir_3d = tar_pos[..., 0:3] - root_pos[..., 0:3]
    tar_dir_3d[..., -1] = 0.0
    tar_dir_3d = torch.nn.functional.normalize(tar_dir_3d, dim=-1)
    tar_dir_local = torch_utils.quat_rotate(heading_rot_inv, tar_dir_3d)
    facing_reward = torch.exp(-facing_err_scale * (1 - tar_dir_local[..., 0]))
    strike_reward = torch.mean((oppo_force_norm - self_force_norm)[:, target_ids], dim=-1) / 10

    terminate_reward = hit_state[:, 0].float() - hit_state[:, 1].float()
    
    target_pos = tar_body_pos[:, target_ids, :]
    hit_dist = torch.linalg.norm(sword_tip_pos - target_pos, dim=-1).min(dim=-1).values
    hit_reward = torch.exp(10 * -hit_dist)

    reward = vel_reward * reward_v + facing_reward * reward_f + strike_reward * reward_s + terminate_reward * reward_t + hit_reward * reward_h
    reward_raw = torch.stack([vel_reward, facing_reward, strike_reward, terminate_reward, hit_reward], dim=-1)

    return reward, reward_raw


#@torch.jit.script
def compute_humanoid_reset(reset_buf, progress_buf, contact_buf_list, contact_body_ids, rigid_body_pos_list,
                        strike_body_ids, max_episode_length,
                           enable_early_termination, termination_heights, num_agents):
    # type: (Tensor, Tensor, list, list, Tensor, Tensor, float, bool, Tensor, int) -> Tuple[Tensor, Tensor]
    contact_force_threshold = 50.0
    terminated = torch.zeros_like(reset_buf)

    if (enable_early_termination):
        body_height = rigid_body_pos_list[0][..., 2]
        fall_height = body_height < termination_heights
        fall_height[:, contact_body_ids] = False
        fall_height = torch.any(fall_height, dim=-1)

        has_fallen = fall_height
        for i in range(1, num_agents):
            body_height = rigid_body_pos_list[i][..., 2]
            fall_height = body_height < termination_heights
            fall_height[:, contact_body_ids] = False
            fall_height = torch.any(fall_height, dim=-1)
            has_fallen_temp = fall_height

            has_fallen = torch.logical_or(has_fallen, has_fallen_temp)

        
        has_failed = has_fallen
        # first timestep can sometimes still have nonzero contact forces
        # so only check after first couple of steps
        has_failed *= (progress_buf > 1)
        terminated = torch.where(has_failed, torch.ones_like(reset_buf), terminated)
        
    reset = torch.where(progress_buf >= max_episode_length - 1, torch.ones_like(reset_buf), terminated)

    return reset, terminated

#@torch.jit.script
def compute_humanoid_reset_z(reset_buf, progress_buf, contact_buf_list, contact_body_ids, rigid_body_pos_list,
                           strike_body_ids, max_episode_length,
                           enable_early_termination, termination_heights, num_agents):
    # type: (Tensor, Tensor, list, Tensor, list, Tensor, float, bool, Tensor, int) -> Tuple[Tensor, Tensor]
    contact_force_threshold = 50.0
    
    terminated = torch.zeros_like(reset_buf)

    reset = torch.where(progress_buf >= max_episode_length - 1, torch.ones_like(reset_buf), terminated)

    return reset, terminated

# borrow from NCP https://github.com/Tencent-RoboticsX/NCP/blob/master/ncp/env/tasks/humanoid_boxing.py
@torch.jit.script
def compute_humanoid_reset_in_reward(reset_buf, progress_buf, foot_ids, rigid_body_pos,
                           enable_early_termination, termination_heights):
    # type: (Tensor, Tensor, Tensor, Tensor, bool, Tensor) -> Tensor    
    

    terminated = torch.zeros_like(reset_buf)

    if enable_early_termination:
        body_height = rigid_body_pos[..., 2]
        fall_height = body_height < termination_heights
        fall_height[:, foot_ids] = False
        fall_height = torch.any(fall_height, dim=-1)
        has_fallen = fall_height
        # first timestep can sometimes still have nonzero contact forces
        # so only check after first couple of steps
        has_fallen *= (progress_buf > 1)
        terminated = torch.where(has_fallen, torch.ones_like(reset_buf), terminated)

    return terminated