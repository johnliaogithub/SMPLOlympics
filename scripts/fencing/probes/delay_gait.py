import os, sys, collections
sys.path.insert(0, os.path.join(os.getcwd(), 'phc/paper'))
from common import make_task
import torch, numpy as np, hydra
import torch.nn.functional as F
from phc.train_fencing_strategy import FrozenLowLevelPolicy
from phc.env.tasks.humanoid_fencing_drills import NUM_DRILLS, SEG_LD, SEG_DL, SEG_S, D_STAND, D_ADVANCE, D_RETREAT
DELAYS = [0, 3, 6, 9, 12, 15]
# (1) Delayed dodger: env j's dodger holds the stand drill for DELAYS[j % 6] steps of each LD/DL exchange, then dodges.
#     Lunge hit rate per delay. (2) Footwork gait: every contiguous advance/retreat run (chain AR/RA or rehearsal).
@hydra.main(version_base=None, config_path="/pub0/johnliao/SMPLOlympics/phc/data/cfg", config_name="config")
def main(c):
    cfg, task = make_task(c, test=False, seed=0)
    low = FrozenLowLevelPolicy(cfg.env.low_level_checkpoint, NUM_DRILLS, device=task.device); N = task.num_envs; dev = task.device
    task.step_counter = task.warmup_time + 10; task.reset()
    dly = torch.tensor([DELAYS[j % len(DELAYS)] for j in range(N)], device=dev)
    ids = task._build_key_body_ids_tensor
    lf, rf = ids(["L_Ankle", "L_Toe"]), ids(["R_Ankle", "R_Toe"]); head = int(ids(["Head"])[0])
    # exchange state
    act = torch.zeros(N, dtype=torch.bool, device=dev); lunger = torch.zeros(N, dtype=torch.long, device=dev)
    hit = torch.zeros(N, dtype=torch.bool, device=dev); fromS = torch.zeros(N, dtype=torch.bool, device=dev)
    p0 = torch.zeros(N, 2, 2, device=dev); last = torch.zeros(N, 2, 2, device=dev)
    ex = collections.defaultdict(list)
    # gait state per (env, agent)
    run_d = torch.full((N, 2), -1, dtype=torch.long, device=dev); run = {}; gait = []
    prev_on = torch.zeros(N, 2, 2, dtype=torch.bool, device=dev)
    root = lambda: torch.stack([task._humanoid_root_states_list[i][:, :2] for i in range(2)], 1)
    with torch.no_grad():
        for t in range(1500):
            obs = task.obs_buf; idx_b = task._seg_idx.clone()
            code = task._seg.gather(1, idx_b[:, None]).squeeze(1); lp = task._local_progress()
            hold = (~task._is_single) & ((code == SEG_LD) | (code == SEG_DL)) & (lp < dly) & ~task._chain_done
            d0, d1 = task.drill_ids.clone(), task.opp_drill_ids.clone()
            d1[hold & (code == SEG_LD)] = D_STAND; d0[hold & (code == SEG_DL)] = D_STAND
            task.step(torch.cat([low(obs[:N], d0), low(obs[N:2*N], d1)], 0))
            rs = task.reset_buf.bool()
            hl = torch.stack([task.sword_hit_list[i].squeeze(-1).bool() for i in range(2)], 1)
            hit |= act & hl.gather(1, lunger[:, None]).squeeze(1)
            fin = act & ((task._seg_idx != idx_b) | rs)
            for j in fin.nonzero().flatten().tolist():
                L, D = int(lunger[j]), 1 - int(lunger[j])
                fwd = F.normalize(p0[j, D] - p0[j, L], dim=-1)
                ex[int(dly[j])].append((float(hit[j]), float(((last[j, D] - p0[j, D]) * fwd).sum()), float(fromS[j])))
            act &= ~fin
            code2 = task._seg.gather(1, task._seg_idx[:, None]).squeeze(1)
            new = (~rs) & (task._seg_idx != idx_b) & ((code2 == SEG_LD) | (code2 == SEG_DL)) & ~task._is_single
            if new.any():
                p0[new] = root()[new]; act |= new; hit[new] = False
                lunger[new] = torch.where(code2[new] == SEG_LD, 0, 1)
                prev = task._seg.gather(1, (task._seg_idx - 1).clamp_min(0)[:, None]).squeeze(1); fromS[new] = prev[new] == SEG_S
            last = root()
            # ---- gait: per agent, runs of advance/retreat
            for i, dids in ((0, task.drill_ids), (1, task.opp_drill_ids)):
                r0, r1 = task._humanoid_root_states_list[i], task._humanoid_root_states_list[1 - i]
                tdir = F.normalize(r1[:, :2] - r0[:, :2], dim=-1)
                v = (r0[:, 7:9] * tdir).sum(-1)                      # + toward the opponent
                cf = task._contact_forces_list[i]
                on = torch.stack([cf[:, lf].norm(dim=-1).sum(-1) > 50, cf[:, rf].norm(dim=-1).sum(-1) > 50], -1)
                td = (on & ~prev_on[:, i]).sum(-1)                   # touchdowns this step
                prev_on[:, i] = on
                hz = task._rigid_body_pos_list[i][:, head, 2]
                fw = ((dids == D_ADVANCE) | (dids == D_RETREAT)) & ~rs
                vv, tdd, hzz, airr = v.tolist(), td.tolist(), hz.tolist(), (~on.any(-1)).tolist()
                dl, fl, sl = dids.tolist(), fw.tolist(), task._is_single.tolist()
                for j in range(N):
                    key = (j, i)
                    if key in run and (not fl[j] or dl[j] != run[key]["d"]):
                        gait.append(run.pop(key))
                    if fl[j]:
                        r = run.setdefault(key, {"d": dl[j], "single": sl[j], "v": [], "td": 0, "hz": [], "air": 0})
                        r["v"].append(vv[j] if dl[j] == D_ADVANCE else -vv[j]); r["td"] += tdd[j]; r["hz"].append(hzz[j]); r["air"] += airr[j]
            ids_r = rs.nonzero().flatten()
            if len(ids_r): task.reset(ids_r); act[ids_r] = False
    print("RESULT delayed dodger (chain exchanges entered from stand): delay -> lunge hit rate, dodger back (m, p50)")
    for d in DELAYS:
        a = np.array([x for x in ex[d] if x[2] > 0])
        if len(a): print("   delay %2d steps: n=%4d  hit %4.1f%%  dodger back p50 %+.2f" % (d, len(a), 100 * a[:, 0].mean(), np.median(a[:, 1])))
    print("RESULT footwork gait (runs >= 15 steps, steady part = from step 5)")
    for d, name in ((D_ADVANCE, "advance"), (D_RETREAT, "retreat")):
        for single in (False, True):
            rr = [g for g in gait if g["d"] == d and g["single"] == single and len(g["v"]) >= 15]
            if not rr: continue
            sp = np.array([np.mean(g["v"][5:]) for g in rr]); cv = np.array([np.std(g["v"][5:]) / max(abs(np.mean(g["v"][5:])), 1e-3) for g in rr])
            stall = np.array([np.mean(np.array(g["v"][5:]) < 0.2) for g in rr])
            cad = np.array([g["td"] / len(g["v"]) * 30 for g in rr]); bob = np.array([np.std(g["hz"][5:]) for g in rr])
            air = np.array([g["air"] / len(g["v"]) for g in rr])
            print("   %-8s %-9s n=%4d | speed p50 %.2f m/s | speed CV p50 %.2f | stalled (<0.2 m/s) %3.0f%% | touchdowns/s %.1f | head bob sd %.3f m | both feet off %3.0f%%"
                  % (name, "rehearsal" if single else "chain", len(rr), np.median(sp), np.median(cv), 100 * np.median(stall), np.median(cad), np.median(bob), 100 * np.median(air)))
main()
