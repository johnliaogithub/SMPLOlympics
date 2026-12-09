import os, sys, collections
sys.path.insert(0, os.path.join(os.getcwd(), 'phc/paper'))
from common import make_task
import torch, numpy as np, hydra
import torch.nn.functional as F
from phc.train_fencing_strategy import FrozenLowLevelPolicy
from phc.env.tasks.humanoid_fencing_drills import NUM_DRILLS, D_STAND
# Weaker-muscle lunger sweep. Agent 0 (v33 lunger) gets strength b per env group: PD stiffness and effort x b,
# damping x sqrt(b) (same damping ratio). Agent 1 is fed STAND (no dodge). Per lunge: hit, gap at start, lunger
# root travel, peak forward speed, steps to hit, head min, falls. DODGER VERSION: agent 1 is the real v33 dodger
# (its own drill), and we also log the dodger's back distance, peak back speed and the gap when the exchange ends.
BETAS = [1.0, 0.8, 0.7, 0.6, 0.5, 0.4]
WIN = 30
@hydra.main(version_base=None, config_path="/pub0/johnliao/SMPLOlympics/phc/data/cfg", config_name="config")
def main(c):
    cfg, task = make_task(c, test=False, seed=0)
    N = task.num_envs; dev = task.device; H = task._head_id[0]; gym = task.gym
    grp = torch.arange(N, device=dev) % len(BETAS); beta = torch.tensor(BETAS, device=dev)[grp]
    p = gym.get_actor_dof_properties(task.envs[0], task.humanoid_handles_list[0][0])
    print("RESULT base dof props (agent 0, first 3 dofs): stiffness", p['stiffness'][:3], "damping", p['damping'][:3], "effort", p['effort'][:3])
    for e in range(N):
        b = BETAS[e % len(BETAS)]
        if b == 1.0: continue
        q = gym.get_actor_dof_properties(task.envs[e], task.humanoid_handles_list[e][0])
        q['stiffness'] *= b; q['effort'] *= b; q['damping'] *= b ** 0.5
        gym.set_actor_dof_properties(task.envs[e], task.humanoid_handles_list[e][0], q)
    q = gym.get_actor_dof_properties(task.envs[5], task.humanoid_handles_list[5][0])
    print("RESULT env 5 (b=0.5) after set: stiffness", q['stiffness'][:3], "effort", q['effort'][:3])
    low = FrozenLowLevelPolicy(cfg.env.low_level_checkpoint, NUM_DRILLS, device=dev)
    task.step_counter = task.warmup_time + 10; task.reset()
    z = lambda: torch.zeros(N, device=dev)
    on = torch.zeros(N, dtype=torch.bool, device=dev); hit = on.clone(); ended = on.clone()
    gap0, hmin, trav, vmax, prevx = z(), z(), z(), z(), z(); thit = torch.zeros(N, dtype=torch.long, device=dev); k = thit.clone(); post = thit.clone()
    p0 = torch.zeros(N, 2, device=dev); u = p0.clone(); p1 = p0.clone(); dv = z(); prev1 = z(); dback = z(); gend = z()
    rows = []; lead_falls = collections.Counter(); lead_steps = collections.Counter()
    with torch.no_grad():
        for t in range(1800):
            obs = task.obs_buf
            task.step(torch.cat([low(obs[:N], task.drill_ids), low(obs[N:2*N], task.opp_drill_ids)], 0))
            rs = task.reset_buf.bool()
            r0 = task._humanoid_root_states_list[0][:, :2]; r1 = task._humanoid_root_states_list[1][:, :2]
            head = task._rigid_body_pos_list[0][:, H, 2]; fell_now = rs & (head < 0.5)
            # falls outside a tracked lunge = lead-in stand falls
            for g in range(len(BETAS)):
                m = grp == g
                lead_steps[g] += int((m & ~on).sum()); lead_falls[g] += int((m & ~on & fell_now).sum())
            new = task._exch_active & ~on & ~rs
            gap0[new] = (r1 - r0)[new].norm(dim=-1); p0[new] = r0[new]; u[new] = F.normalize(r1 - r0, dim=-1)[new]
            p1[new] = r1[new]; dv[new] = 0; prev1[new] = (r1 * u).sum(-1)[new]; hmin[new] = head[new]; trav[new] = 0; vmax[new] = 0; prevx[new] = (r0 * u).sum(-1)[new]; k[new] = 0; thit[new] = -1
            hit[new] = False; ended[new] = False; post[new] = 0; on |= new
            x = (r0 * u).sum(-1); v = (x - prevx) * 30; prevx = x
            vmax = torch.where(on & ~ended, torch.maximum(vmax, v), vmax)
            x1 = (r1 * u).sum(-1); dv = torch.where(on & ~ended, torch.maximum(dv, (x1 - prev1) * 30), dv); prev1 = x1
            trav = torch.where(on & ~ended, torch.maximum(trav, ((r0 - p0) * u).sum(-1)), trav)
            hmin = torch.where(on, torch.minimum(hmin, head), hmin); k += on.long()
            nh = on & ~hit & task.sword_hit_list[0].squeeze(-1).bool(); thit[nh] = k[nh]; hit |= nh
            je = on & ~ended & (~task._exch_active | rs)
            dback = torch.where(je, ((r1 - p1) * u).sum(-1), dback); gend = torch.where(je, (r1 - r0).norm(dim=-1), gend)
            ended |= je; post += (on & ended).long()
            fin = on & (rs | (post >= WIN))
            for j in fin.nonzero().flatten().tolist():
                rows.append((int(grp[j]), float(gap0[j]), float(hit[j]), float(trav[j]), float(vmax[j]), float(thit[j]), float(hmin[j]), float(bool(rs[j]) and float(hmin[j]) < 0.5), float(dback[j]), float(dv[j]), float(gend[j]), float(ended[j])))
            on &= ~fin
            ids = rs.nonzero().flatten()
            if len(ids): task.reset(ids); on[ids] = False
    a = np.array(rows)
    print("RESULT vs the real v33 dodger. strength | n | touched% | dodger back p50 | dodger peak back speed p50 | reference-like% (survived, speed>=1, 0.30-0.65 m back) | gap at exchange end p50 (<=2.3 m%) | lunger travel p50 | lunger fell%")
    for g, b in enumerate(BETAS):
        m = (a[:, 0] == g) & (a[:, 11] > 0)
        sv = a[:, 2] == 0
        ref = m & sv & (a[:, 9] >= 1.0) & (a[:, 8] >= 0.3) & (a[:, 8] <= 0.65)
        print("RESULT   %.1f  n=%4d  touched %5.1f%% | back %.2f | speed %.2f | ref-like %5.1f%% | gap end %.2f (%4.1f%%) | travel %.2f | fell %.1f%%" % (b, m.sum(), 100 * a[m, 2].mean(),
              np.median(a[m, 8]), np.median(a[m, 9]), 100 * ref.sum() / max(m.sum(), 1), np.median(a[m, 10]), 100 * (a[m, 10] <= 2.3).mean(), np.median(a[m, 3]), 100 * a[m, 7].mean()))
main()
