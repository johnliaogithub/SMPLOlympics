import os, sys, collections
sys.path.insert(0, os.path.join(os.getcwd(), 'phc/paper'))
from common import make_task
import torch, numpy as np, hydra
import torch.nn.functional as F
from phc.train_fencing_strategy import FrozenLowLevelPolicy
from phc.env.tasks.humanoid_fencing_drills import NUM_DRILLS, SEG_LD, SEG_DL, D_DODGE
# How often does v33 produce the "reference dodge" (bout 1 of chain_eval_v33), and against what lunge?
# Per LD/DL exchange (chains): dodger lean-back peak (head vs pelvis, first 10 steps after release), peak backward
# speed, crossover (front foot ends behind back foot), back during exchange + carry-over 25 steps after, touched,
# lunger root travel. Reference dodge: lean 0.10 m, speed 1.2-1.4 m/s, crossover, 0.50 m + 0.36 m, lunger travel 0.26 m.
POST = 25
@hydra.main(version_base=None, config_path="/pub0/johnliao/SMPLOlympics/phc/data/cfg", config_name="config")
def main(c):
    cfg, task = make_task(c, test=False, seed=0)
    N = task.num_envs; dev = task.device; ar = torch.arange(N, device=dev)
    low = FrozenLowLevelPolicy(cfg.env.low_level_checkpoint, NUM_DRILLS, device=dev)
    nm = list(task._body_names); HD, PV, LA, RA = (nm.index(k) for k in ("Head", "Pelvis", "L_Ankle", "R_Ankle"))
    task.step_counter = task.warmup_time + 10; task.reset()
    z = lambda: torch.zeros(N, device=dev)
    on = torch.zeros(N, dtype=torch.bool, device=dev); ended = on.clone(); rel = on.clone(); hit = on.clone(); cross = on.clone()
    dg = torch.zeros(N, dtype=torch.long, device=dev); post = dg.clone(); since = dg.clone()
    u = torch.zeros(N, 2, device=dev); p0d = u.clone(); p0l = u.clone(); lean0 = z(); lean = z(); vmax = z(); back_ex = z(); trav = z(); gap0 = z(); frontR = on.clone()
    prev = z(); gend = z(); rows = []
    def body(i, j): return torch.stack([task._rigid_body_pos_list[0][:, j, :2], task._rigid_body_pos_list[1][:, j, :2]])[i, ar]
    def root(i): return torch.stack([task._humanoid_root_states_list[0][:, :2], task._humanoid_root_states_list[1][:, :2]])[i, ar]
    with torch.no_grad():
        for t in range(1500):
            obs = task.obs_buf
            task.step(torch.cat([low(obs[:N], task.drill_ids), low(obs[N:2*N], task.opp_drill_ids)], 0))
            rs = task.reset_buf.bool()
            code = task._seg.gather(1, task._seg_idx[:, None]).squeeze(1)
            isex = ((code == SEG_LD) | (code == SEG_DL)) & task._exch_active & ~task._is_single
            new = isex & ~on & ~rs
            if new.any():
                dg = torch.where(new, (code == SEG_DL).long() * 0 + (code == SEG_LD).long(), dg)   # LD: agent 1 dodges; DL: agent 0
                lg = 1 - dg
                rd, rl = root(dg), root(lg)
                u = torch.where(new[:, None], F.normalize(rd - rl, dim=-1), u); p0d = torch.where(new[:, None], rd, p0d); p0l = torch.where(new[:, None], rl, p0l)
                gap0 = torch.where(new, (rd - rl).norm(dim=-1), gap0)
                la, ra = (body(dg, LA) * u).sum(-1), (body(dg, RA) * u).sum(-1)
                frontR = torch.where(new, ra < la, frontR)   # front foot = closer to the lunger (smaller projection on u)
                for x in (ended, rel, hit, cross): x[new] = False
                for x in (lean, vmax, back_ex, trav): x[new] = 0
                post[new] = 0; since[new] = 0; prev = torch.where(new, (rd * u).sum(-1), prev); on |= new
            lg = 1 - dg; rd, rl = root(dg), root(lg)
            dodger_drill = torch.where(dg == 1, task.opp_drill_ids, task.drill_ids)
            lean_now = ((body(dg, HD) - body(dg, PV)) * u).sum(-1)
            newrel = on & ~rel & (dodger_drill == D_DODGE); lean0 = torch.where(newrel, lean_now, lean0); rel |= newrel
            since += (on & rel).long()
            lean = torch.where(on & rel & (since <= 10), torch.maximum(lean, lean0 - lean_now), lean)
            pos = (rd * u).sum(-1); v = (pos - prev) * 30; prev = pos
            vmax = torch.where(on & ~ended, torch.maximum(vmax, v), vmax)
            la, ra = (body(dg, LA) * u).sum(-1), (body(dg, RA) * u).sum(-1)
            fpos, bpos = torch.where(frontR, ra, la), torch.where(frontR, la, ra)
            cross |= on & ~ended & (fpos > bpos + 0.05)
            hs = torch.stack([task.sword_hit_list[0].squeeze(-1), task.sword_hit_list[1].squeeze(-1)])[lg, ar].bool()
            hit |= on & ~ended & hs
            trav = torch.where(on & ~ended, torch.maximum(trav, ((rl - p0l) * u).sum(-1)), trav)
            justend = on & ~ended & ~isex
            back_ex = torch.where(justend, ((rd - p0d) * u).sum(-1), back_ex); gend = torch.where(justend, (rd - rl).norm(dim=-1), gend); ended |= justend
            post += (on & ended).long()
            fin = on & (rs | (post >= POST))
            for j in fin.nonzero().flatten().tolist():
                if not bool(ended[j]): continue
                tot = float(((rd[j] - p0d[j]) * u[j]).sum())
                rows.append((float(gap0[j]), float(hit[j]), float(lean[j]), float(vmax[j]), float(cross[j]), float(back_ex[j]), tot - float(back_ex[j]), float(trav[j]), float(rs[j]), float((rd[j] - rl[j]).norm()), float(gend[j])))
            on &= ~fin
            ids = rs.nonzero().flatten()
            if len(ids): task.reset(ids); on[ids] = False
    a = np.array(rows); n = len(a)
    print("RESULT delay %.1f, %d dodge exchanges (LD+DL, chains). Touched %.1f%%" % (task.dodge_delay, n, 100 * a[:, 1].mean()))
    for k, nmn in ((2, "hips-first lead (m)"), (3, "peak back speed (m/s)"), (5, "back during exchange (m)"), (6, "carry-over after (m)"), (7, "lunger root travel (m)")):
        print("RESULT   %-26s p10 %.2f  p50 %.2f  p90 %.2f" % (nmn, *np.percentile(a[:, k], [10, 50, 90])))
    print("RESULT   crossover step: %.1f%%" % (100 * a[:, 4].mean()))
    sv = a[:, 1] == 0
    good = sv & (a[:, 3] >= 1.0) & (a[:, 4] > 0) & (a[:, 5] >= 0.3) & (a[:, 5] <= 0.65)
    print("RESULT reference-like (survived, crossover, speed >= 1.0 m/s, 0.30-0.65 m back in the exchange): %.1f%% (n=%d); hips-first >= 5 cm among them %.0f%% (all dodges %.0f%%)" % (100 * good.mean(), good.sum(), 100 * (a[good, 2] >= 0.05).mean() if good.sum() else 0, 100 * (a[:, 2] >= 0.05).mean()))
    for nmn, m in (("all dodges", np.ones(len(a), bool)), ("survived", sv), ("reference-like", good)):
        print("RESULT   %-15s gap at exchange end p50 %.2f (<=2.3 m: %4.1f%%) | gap %d steps later p50 %.2f (<=2.3 m: %4.1f%%)" % (nmn, np.median(a[m, 10]), 100 * (a[m, 10] <= 2.3).mean(), POST, np.median(a[m, 9]), 100 * (a[m, 9] <= 2.3).mean()))
    for lo, hi in ((-9, .1), (.1, .2), (.2, .3), (.3, .4), (.4, .6), (.6, 9)):
        m = (a[:, 7] >= lo) & (a[:, 7] < hi)
        if m.sum() >= 15: print("RESULT   lunger travel %4.1f-%.1f m: n=%4d  touched %5.1f%%  reference-like %5.1f%%  lean p50 %.3f  speed p50 %.2f" % (max(lo, -0.9), min(hi, 9), m.sum(), 100 * a[m, 1].mean(), 100 * good[m].mean(), np.median(a[m, 2]), np.median(a[m, 3])))
main()
