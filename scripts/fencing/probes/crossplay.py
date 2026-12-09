import os, sys, collections
sys.path.insert(0, os.path.join(os.getcwd(), 'phc/paper'))
from common import make_task
import torch, numpy as np, hydra
import torch.nn.functional as F
from phc.train_fencing_strategy import FrozenLowLevelPolicy
from phc.env.tasks.humanoid_fencing_drills import NUM_DRILLS
# Cross-play, single lunge-vs-dodge exchanges spawned at exactly 1.8 m after an en-garde lead-in.
# Agent 0 = lunger (policy LUNGE[j % 2]), agent 1 = dodger (policy DODGE[(j // 2) % 2]).
# CROSS="v33,v34" picks the two versions (default v32,v33). Also reports the gap when the exchange ends
# (counter range = within the ~2.3 m lunge reach).
CK = {v: f"output/HumanoidIm/fencing_drills_{v}/Humanoid.pth" for v in os.environ.get("CROSS", "v32,v33").split(",")}
@hydra.main(version_base=None, config_path="/pub0/johnliao/SMPLOlympics/phc/data/cfg", config_name="config")
def main(c):
    cfg, task = make_task(c, test=False, seed=0)
    N = task.num_envs; dev = task.device
    pol = {k: FrozenLowLevelPolicy(v, NUM_DRILLS, device=dev) for k, v in CK.items()}
    names = list(CK)
    jl = torch.tensor([j % 2 for j in range(N)], device=dev); jd = torch.tensor([(j // 2) % 2 for j in range(N)], device=dev)
    task.step_counter = task.warmup_time + 10; task.reset()
    started = torch.zeros(N, dtype=torch.bool, device=dev); hit = torch.zeros(N, dtype=torch.bool, device=dev)
    gap0 = torch.zeros(N, device=dev); d0 = torch.zeros(N, 2, device=dev); dl = torch.zeros(N, 2, device=dev)
    res = collections.defaultdict(list)
    with torch.no_grad():
        for t in range(1500):
            obs = task.obs_buf
            a0 = torch.zeros(N, 32, device=dev); a1 = torch.zeros(N, 32, device=dev)
            for k, nm in enumerate(names):
                z0 = pol[nm](obs[:N], task.drill_ids); z1 = pol[nm](obs[N:2*N], task.opp_drill_ids)
                a0 = torch.where((jl == k)[:, None], z0, a0); a1 = torch.where((jd == k)[:, None], z1, a1)
            ex_before = task._exch_active.clone()
            task.step(torch.cat([a0, a1], 0))
            rs = task.reset_buf.bool()
            r0 = task._humanoid_root_states_list[0][:, :2]; r1 = task._humanoid_root_states_list[1][:, :2]
            new = task._exch_active & ~started & ~rs
            gap0[new] = (r1 - r0)[new].norm(dim=-1); d0[new] = r1[new]; dl[new] = F.normalize(r1 - r0, dim=-1)[new]; started |= new; hit[new] = False
            hit |= started & task.sword_hit_list[0].squeeze(-1).bool()
            fin = started & (rs | ~task._exch_active)
            for j in fin.nonzero().flatten().tolist():
                back = float(((r1[j] - d0[j]) * dl[j]).sum())
                res[(names[int(jl[j])], names[int(jd[j])])].append((float(hit[j]), float(gap0[j]), back, float((r1[j] - r0[j]).norm())))
            started &= ~fin
            ids = rs.nonzero().flatten()
            if len(ids): task.reset(ids); started[ids] = False
    print("RESULT delay %.1f | lunger vs dodger: lunge hit rate | gap at lunge start p50 | dodger back p50 | end gap p50 | end gap <= 2.3 m" % task.dodge_delay)
    for k in sorted(res):
        a = np.array(res[k])
        print("   lunger %s vs dodger %s: n=%4d  hit %4.1f%%  gap %.2f  dodger back %+.2f  end gap %.2f  in range %4.1f%%" % (k[0], k[1], len(a), 100 * a[:, 0].mean(), np.median(a[:, 1]), np.median(a[:, 2]), np.median(a[:, 3]), 100 * (a[:, 3] <= 2.3).mean()))
main()
