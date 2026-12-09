import sys, os, json
sys.path[0:0] = ["/pub0/johnliao/SMPLOlympics/phc", "/pub0/johnliao/SMPLOlympics"]
OUT = os.environ["TRACE_OUT"]
# Diagnostic: does the dueling-dodge policy generalize, or is it one fixed exchange?
# Runs N dodge bouts (learner = dodge/duel, opponent = lunge) with randomized spawns (the SAME
# dodge_spawn_jitter as training), the first half vs an UPPER lunge and the second vs GROIN, and
# records them back-to-back (no end pause). Prints the learner's net lateral shift (dx) per bout,
# so you can see at a glance whether every dodge goes the same direction.
#
#   bash scripts/fencing/record_dodge_eval.sh [low_level_checkpoint]

import os, sys
os.environ['OMP_NUM_THREADS'] = "1"
sys.path.append(os.getcwd()); sys.path.append('./SMPLSim')

from isaacgym import gymapi  # noqa: F401 (before torch)
import torch, imageio
import hydra
from omegaconf import DictConfig, OmegaConf
from easydict import EasyDict

from phc.utils.config import set_np_formatting, set_seed
from phc.utils.parse_task import parse_task
from phc.utils.flags import flags
from phc.run_hydra import parse_sim_params
from phc.train_fencing_strategy import FrozenLowLevelPolicy
from phc.visualize_drills import label_frame
from phc.env.tasks.humanoid_fencing_drills import NUM_DRILLS, D_DODGE, D_LUNGE_UPPER, D_LUNGE_GROIN, D_STAND, DRILL_NAMES


@torch.no_grad()
def render_chain31(cfg, task, low_level, out_path):
    """v31 chain mode: one bout per entry of CHAIN_EVAL_ORDER, run exactly as in training (nothing forced except the
    template). Labels: template, segment k/n, both drills, gap. One fixed camera per bout."""
    from phc.env.tasks.humanoid_fencing_drills import SEG_NAMES, CHAIN_TEMPLATE_CODES
    order = list(cfg.env.get("chain_eval_order", ["A", "C", "D", "E", "counter", "LL", "random", "random", "counter", "LL"]))
    gym, sim = task.gym, task.sim
    cam = task.recorder_camera_handles[0]; env0 = task.envs[0]; N = task.num_envs
    if cam == -1:
        raise RuntimeError("Recorder camera not created — launch with +record_video=True")
    writer = imageio.get_writer(out_path, fps=30, macro_block_size=None)
    head = int(task._head_id[0]); summary = []
    for b, name in enumerate(order):
        task.chain_force_template = name
        task.reset()
        n = int(task._seg_n[0]); segs = [SEG_NAMES[int(x)] for x in task._seg[0, :n]]
        mid = None; touches = []; prev_idx = 0; end = "max-steps"
        for t in range(int(task.max_episode_length)):
            obs = task.obs_buf
            k = int(task._seg_idx[0])   # segment this step belongs to (a touch can end it within the step)
            task.step(torch.cat([low_level(obs[:N], task.drill_ids), low_level(obs[N:2 * N], task.opp_drill_ids)], 0))
            r0 = task._humanoid_root_states_list[0][0, 0:3].cpu().numpy(); r1 = task._humanoid_root_states_list[1][0, 0:3].cpu().numpy()
            if mid is None:
                mid = (r0 + r1) / 2.0
            if bool(task.sword_hit_list[0][0]) and not any(x[0] == k and x[1] == "learner" for x in touches): touches.append((k, "learner"))
            if bool(task.sword_hit_list[1][0]) and not any(x[0] == k and x[1] == "opp" for x in touches): touches.append((k, "opp"))
            gap = float(((r1 - r0)[:2] ** 2).sum() ** 0.5)
            gym.set_camera_location(cam, env0, gymapi.Vec3(mid[0] + 6.5, mid[1], 2.0), gymapi.Vec3(mid[0], mid[1], 1.0))
            if task.device != 'cpu':
                gym.fetch_results(sim, True)
            gym.step_graphics(sim); gym.render_all_camera_sensors(sim)
            img = gym.get_camera_image(sim, env0, cam, gymapi.IMAGE_COLOR)
            img = img.reshape(img.shape[0], -1, 4)[..., :3]
            d0, d1 = DRILL_NAMES[int(task.drill_ids[0])], DRILL_NAMES[int(task.opp_drill_ids[0])]
            kn = int(task._seg_idx[0])
            sub = f"seg {min(kn, n - 1) + 1}/{n} [{' '.join(segs)}]  learner {d0} / opp {d1}   gap {gap:.2f} m   step {t + 1}"
            writer.append_data(label_frame(img, f"bout {b + 1}/{len(order)}: {name}", sub))
            if bool(task.reset_buf[0].item()):
                hz = min(float(task._rigid_body_pos_list[i][0, head, 2]) for i in range(2))
                end = "fall" if hz < task.fall_head_height else ("chain done" if bool(task._chain_done[0]) else "left strip / timeout")
                break
        line = f"[bout {b + 1}] {name:8s} {' '.join(segs):24s} touches (segment#, who): {[(k + 1, w) for k, w in touches]}  ended: {end} at step {t + 1}"
        print(line); summary.append(line)
    writer.close()
    print("\n=== chained bouts (v31) ===")
    for l in summary: print("  " + l)
    print(f"\n============ dodge eval saved to {out_path} ============")


@torch.no_grad()
def render_chain(cfg, task, low_level, out_path):
    """v27 chained exchanges: the env runs the whole bout (lead-in, exchange 1, mid stand, swapped
    exchange 2); nothing is forced. Even bouts: learner dodges first; odd bouts: learner lunges first.
    Lunge target alternates upper/groin. One fixed camera per bout (re-centring at each exchange was disorienting)."""
    gym, sim = task.gym, task.sim
    cam = task.recorder_camera_handles[0]; env0 = task.envs[0]; N = task.num_envs
    if cam == -1:
        raise RuntimeError("Recorder camera not created — launch with +record_video=True")
    n_bouts = int(cfg.env.get("n_eval_bouts", 10))
    task.lunge_vs_dodge_prob = 1.0
    writer = imageio.get_writer(out_path, fps=30, macro_block_size=None)
    short = {D_DODGE: "DODGE", D_LUNGE_UPPER: "LUNGE-UPPER", D_LUNGE_GROIN: "LUNGE-GROIN", D_STAND: "stand"}
    summary = []
    for bout in range(n_bouts):
        dodge_first = bout % 2 == 0
        target = D_LUNGE_UPPER if (bout // 2) % 2 == 0 else D_LUNGE_GROIN
        probs = torch.zeros(NUM_DRILLS, device=task.device); probs[D_DODGE if dodge_first else target] = 1.0
        task.drill_probs = probs
        task.reset()
        if dodge_first:
            task._guard_opp[:] = target
        res = [{"roles": None, "learner_touch": False, "opp_touch": False} for _ in range(2)]
        ex = -1; mid = None; end = "max-steps"; t = 0; was_active = False
        for t in range(int(task.max_episode_length)):
            prev = int(task.drill_ids[0])
            obs = task.obs_buf
            task.step(torch.cat([low_level(obs[:N], task.drill_ids), low_level(obs[N:2 * N], task.opp_drill_ids)], 0))
            d0, d1 = int(task.drill_ids[0]), int(task.opp_drill_ids[0])
            r0 = task._humanoid_root_states_list[0][0, 0:3].cpu().numpy(); r1 = task._humanoid_root_states_list[1][0, 0:3].cpu().numpy()
            if mid is None:
                mid = (r0 + r1) / 2.0
            active = bool(task._exch_active[0]) if hasattr(task, "_exch_active") else d0 != D_STAND
            if active and not was_active:
                ex += 1; res[ex]["roles"] = (short[d0], short[d1])
            in_ex = active or was_active
            was_active = active
            if in_ex:
                if bool(task.sword_hit_list[0][0]): res[ex]["learner_touch"] = True
                if bool(task.sword_hit_list[1][0]): res[ex]["opp_touch"] = True
            gap = float(((r1 - r0)[:2] ** 2).sum() ** 0.5)
            gym.set_camera_location(cam, env0, gymapi.Vec3(mid[0] + 6.0, mid[1], 2.0), gymapi.Vec3(mid[0], mid[1], 1.0))
            if task.device != 'cpu':
                gym.fetch_results(sim, True)
            gym.step_graphics(sim); gym.render_all_camera_sensors(sim)
            img = gym.get_camera_image(sim, env0, cam, gymapi.IMAGE_COLOR)
            img = img.reshape(img.shape[0], -1, 4)[..., :3]
            if not active:
                phase = "en garde (lead-in)" if ex < 0 else "stand (between exchanges)"
            else:
                phase = f"exchange {ex + 1}: learner {short[d0]} vs opp {short[d1]}"
            writer.append_data(label_frame(img, f"chained bout {bout + 1}/{n_bouts}", f"{phase}   gap {gap:.2f} m   step {t + 1}"))
            if bool(task.reset_buf[0].item()):
                heads = [float(task._rigid_body_pos_list[i][0, task._head_id[0], 2]) for i in range(2)]
                end = "fall" if min(heads) < task.fall_head_height else ("touch" if res[max(ex, 0)]["opp_touch"] and d0 == D_DODGE else "timeout")
                break
        line = f"[bout {bout + 1}] " + "  |  ".join(
            f"ex{k + 1} learner {r['roles'][0]} vs {r['roles'][1]}: learner touched={'Y' if r['learner_touch'] else 'n'} opp touched={'Y' if r['opp_touch'] else 'n'}"
            for k, r in enumerate(res) if r["roles"] is not None) + f"  |  ended: {end} at step {t + 1}"
        print(line); summary.append(line)
    writer.close()
    print("\n=== chained bouts ===")
    for l in summary: print("  " + l)
    print(f"\n============ dodge eval saved to {out_path} ============")


@torch.no_grad()
def render(cfg, task, low_level, out_path):
    gym, sim = task.gym, task.sim
    cam = task.recorder_camera_handles[0]
    env0 = task.envs[0]
    if cam == -1:
        raise RuntimeError("Recorder camera not created — launch with +record_video=True")
    N = task.num_envs
    n_bouts = int(cfg.env.get("n_eval_bouts", 10))
    max_steps = int(cfg.env.get("strike_episode_length", 70)) + 20

    writer = imageio.get_writer(out_path, fps=30, macro_block_size=None)
    summary = []
    for bout in range(n_bouts):
        target = D_LUNGE_UPPER if bout < n_bouts // 2 else D_LUNGE_GROIN
        tname = "UPPER" if target == D_LUNGE_UPPER else "GROIN"
        probs = torch.zeros(NUM_DRILLS, device=task.device); probs[D_DODGE] = 1.0
        task.drill_probs = probs
        task.reset()   # applies dodge_spawn_jitter, samples a fresh spawn gap
        x0 = float(task._humanoid_root_states_list[0][0, 0].item())
        y0 = float(task._humanoid_root_states_list[0][0, 1].item())
        dx = dy = 0.0
        scored = got_hit = False
        for t in range(max_steps):
            if bool(task._local_progress()[0] >= 0):   # after any en-garde lead-in
                task.drill_ids[:] = D_DODGE
                task.opp_drill_ids[:] = target
                task.opp_frozen[:] = False
            obs = task.obs_buf
            z0 = low_level(obs[:N], task.drill_ids)
            z1 = low_level(obs[N:2 * N], task.opp_drill_ids)
            task.step(torch.cat([z0, z1], dim=0))
            if bool(task.sword_hit_list[0].any().item()): scored = True     # learner touched opp
            if bool(task.sword_hit_list[1].any().item()): got_hit = True    # learner got touched
            lx = float(task._humanoid_root_states_list[0][0, 0].item())
            ly = float(task._humanoid_root_states_list[0][0, 1].item())
            dx, dy = lx - x0, ly - y0
            r0 = task._humanoid_root_states_list[0][0, 0:3].cpu().numpy()
            r1 = task._humanoid_root_states_list[1][0, 0:3].cpu().numpy()
            # fixed at the bout's start: following the fencers cancels a retreat on screen
            if t == 0:
                mid = (r0 + r1) / 2.0
            gym.set_camera_location(cam, env0,
                                    gymapi.Vec3(mid[0] + 5.0, mid[1], 2.0),
                                    gymapi.Vec3(mid[0], mid[1], 1.0))
            if task.device != 'cpu':
                gym.fetch_results(sim, True)
            gym.step_graphics(sim); gym.render_all_camera_sensors(sim)
            img = gym.get_camera_image(sim, env0, cam, gymapi.IMAGE_COLOR)
            img = img.reshape(img.shape[0], -1, 4)[..., :3]
            label = f"bout {bout+1}/{n_bouts}  opp lunge {tname}   dodge dx={dx:+.2f} dy={dy:+.2f}"
            writer.append_data(label_frame(img, "dodge eval", label))
            if bool(task.reset_buf[0].item()):
                break
        side = "LEFT" if dx < -0.05 else ("RIGHT" if dx > 0.05 else "center")
        outcome = "SCORED" if (scored and not got_hit) else ("GOT-HIT" if (got_hit and not scored) else ("TRADE" if scored and got_hit else "no-touch"))
        summary.append((bout + 1, tname, round(dx, 2), round(dy, 2), side, outcome))
        print(f"[bout {bout+1}] opp={tname}  dx={dx:+.2f}  dy={dy:+.2f}  {side:6s}  {outcome}")
    writer.close()
    print("\n=== dodge-direction summary (dx = lateral, dy = along the strip) ===")
    for b, tn, ddx, ddy, side, oc in summary:
        print(f"  bout {b:2d}  opp {tn:5s}  dx={ddx:+.2f}  dy={ddy:+.2f}  {side:6s}  {oc}")
    gh = sum(1 for *_, oc in summary if oc in ("GOT-HIT", "TRADE"))
    sc = sum(1 for *_, oc in summary if oc in ("SCORED", "TRADE"))
    print(f"  learner GOT HIT in {gh}/{len(summary)} bouts;  learner SCORED in {sc}/{len(summary)}")
    print(f"\n============ dodge eval saved to {out_path} ============")


import json
@torch.no_grad()
def tracer(cfg, task, low_level, out_path):
    from phc.env.tasks.humanoid_fencing_drills import SEG_NAMES, DRILL_NAMES
    gym, sim = task.gym, task.sim
    cam = task.recorder_camera_handles[0]; env0 = task.envs[0]; N = task.num_envs
    names = list(task._body_names) if hasattr(task, "_body_names") else None
    print("BODY NAMES", names)
    ids = {k: names.index(k) for k in ["Head", "L_Ankle", "R_Ankle", "L_Toe", "R_Toe", "Pelvis", "Chest", "R_Hand"] if names and k in names}
    writer = imageio.get_writer(OUT + ".mp4", fps=30, macro_block_size=None)
    task.chain_force_template = "A"; task.reset()
    n = int(task._seg_n[0]); segs = [SEG_NAMES[int(x)] for x in task._seg[0, :n]]
    rows = []; mid = None
    for t in range(int(task.max_episode_length)):
        obs = task.obs_buf; k = int(task._seg_idx[0])
        task.step(torch.cat([low_level(obs[:N], task.drill_ids), low_level(obs[N:2 * N], task.opp_drill_ids)], 0))
        r0 = task._humanoid_root_states_list[0][0, 0:3].cpu().numpy(); r1 = task._humanoid_root_states_list[1][0, 0:3].cpu().numpy()
        if mid is None: mid = (r0 + r1) / 2.0
        gym.set_camera_location(cam, env0, gymapi.Vec3(mid[0] + 6.5, mid[1], 2.0), gymapi.Vec3(mid[0], mid[1], 1.0))
        if task.device != 'cpu': gym.fetch_results(sim, True)
        gym.step_graphics(sim); gym.render_all_camera_sensors(sim)
        img = gym.get_camera_image(sim, env0, cam, gymapi.IMAGE_COLOR); writer.append_data(img.reshape(img.shape[0], -1, 4)[..., :3])
        row = {"t": t + 1, "seg": k, "segname": segs[min(k, n - 1)], "d0": DRILL_NAMES[int(task.drill_ids[0])], "d1": DRILL_NAMES[int(task.opp_drill_ids[0])],
               "hit0": bool(task.sword_hit_list[0][0]), "hit1": bool(task.sword_hit_list[1][0]), "lp": int(task._local_progress()[0])}
        for i in range(2):
            row[f"root{i}"] = task._humanoid_root_states_list[i][0, 0:3].tolist()
            for nm, j in ids.items(): row[f"{nm}{i}"] = task._rigid_body_pos_list[i][0, j].tolist()
        rows.append(row)
        if bool(task.reset_buf[0].item()): break
    writer.close()
    json.dump({"segs": segs, "rows": rows}, open(OUT + ".json", "w"))
    print(f"TRACE bout1 segs {segs} steps {len(rows)} touches {[r['t'] for r in rows if r['hit0'] or r['hit1']]}")


@hydra.main(version_base=None, config_path="/pub0/johnliao/SMPLOlympics/phc/data/cfg", config_name="config")
def main(cfg_hydra: DictConfig) -> None:
    cfg = EasyDict(OmegaConf.to_container(cfg_hydra, resolve=True))
    set_np_formatting()
    flags.test = True
    flags.debug = flags.follow = flags.server_mode = False
    flags.im_eval = flags.no_virtual_display = flags.render_o3d = False
    flags.fixed = flags.divide_group = flags.no_collision_check = flags.fixed_path = False
    flags.real_path = flags.show_traj = flags.slow = flags.real_traj = flags.trigger_input = False
    flags.add_proj = cfg.get("add_proj", False)
    flags.has_eval = cfg.get("has_eval", False)
    set_seed(cfg.get("seed", 0), False)

    cfg_train = cfg.learning
    cfg_train['params']['config']["num_actors"] = cfg.env.num_envs
    sim_params = parse_sim_params(cfg)
    args = EasyDict({"task": cfg.env.task, "device_id": cfg.device_id, "rl_device": cfg.rl_device,
                     "physics_engine": gymapi.SIM_PHYSX if not cfg.sim.use_flex else gymapi.SIM_FLEX,
                     "headless": cfg.headless, "device": cfg.device})
    task, env = parse_task(args, cfg, cfg_train, sim_params)
    low_level = FrozenLowLevelPolicy(cfg.env["low_level_checkpoint"], NUM_DRILLS, device=task.device)
    from phc.utils.video_naming import ckpt_tag, unique_video_path, route_raw_recording, DRILLS_DIR
    route_raw_recording(task, DRILLS_DIR)
    if getattr(task, "chain_mode", False):
        tracer(cfg, task, low_level, (DRILLS_DIR, f"chain_eval_{ckpt_tag(cfg.env['low_level_checkpoint'])}"))
    elif getattr(task, "chain_exchanges", False):
        render_chain(cfg, task, low_level, unique_video_path(DRILLS_DIR, f"dodge_eval_chain_{ckpt_tag(cfg.env['low_level_checkpoint'])}"))
    else:
        render(cfg, task, low_level, unique_video_path(DRILLS_DIR, f"dodge_eval_{ckpt_tag(cfg.env['low_level_checkpoint'])}"))


if __name__ == '__main__':
    main()
