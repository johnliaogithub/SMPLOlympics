import os, sys, collections
sys.path.insert(0, os.path.join(os.getcwd(), 'phc/paper'))
from common import make_task
import torch, numpy as np, hydra
import torch.nn.functional as F
from phc.train_fencing_strategy import FrozenLowLevelPolicy
from phc.env.tasks.humanoid_fencing_drills import NUM_DRILLS, SEG_S, SEG_LD, SEG_DL, SEG_LL, SEG_NAMES
# Who drifts: over every chain stand segment, how far each fencer moves AWAY from the opponent (along the
# line between them at segment start), split by what comes next and by the role each fencer then plays.
@hydra.main(version_base=None, config_path="/pub0/johnliao/SMPLOlympics/phc/data/cfg", config_name="config")
def main(c):
    cfg, task = make_task(c, test=False, seed=0)
    N = task.num_envs; dev = task.device
    low = FrozenLowLevelPolicy(cfg.env.low_level_checkpoint, NUM_DRILLS, device=dev)
    task.step_counter = task.warmup_time + 10; task.reset()
    root = lambda: (task._humanoid_root_states_list[0][:, :2].clone(), task._humanoid_root_states_list[1][:, :2].clone())
    s0, s1 = root(); u = F.normalize(s1 - s0, dim=-1); g0 = (s1 - s0).norm(dim=-1)
    before = torch.full((N,), -1, dtype=torch.long, device=dev); pidx = task._seg_idx.clone(); valid = torch.ones(N, dtype=torch.bool, device=dev)
    res = collections.defaultdict(list); res2 = collections.defaultdict(list); segd = collections.defaultdict(list)
    with torch.no_grad():
        for t in range(1500):
            obs = task.obs_buf
            prev_code = task._seg.gather(1, task._seg_idx[:, None]).squeeze(1).clone(); pidx = task._seg_idx.clone()
            task.step(torch.cat([low(obs[:N], task.drill_ids), low(obs[N:2*N], task.opp_drill_ids)], 0))
            rs = task.reset_buf.bool(); r0, r1 = root()
            moved = (task._seg_idx != pidx) & ~rs
            code = task._seg.gather(1, task._seg_idx[:, None]).squeeze(1)
            fin = moved & (prev_code == SEG_S) & valid & ~task._is_single
            for j in fin.nonzero().flatten().tolist():
                b0 = -float(((r0[j] - s0[j]) * u[j]).sum()); b1 = float(((r1[j] - s1[j]) * u[j]).sum())
                nxt = SEG_NAMES[int(code[j])]; lead = int(pidx[j]) == 0
                res2[(SEG_NAMES[int(before[j])] if int(before[j]) >= 0 else "-", nxt)].append((b0, b1))
                res[(nxt, lead)].append((b0, b1, float(g0[j]), float((r1[j] - r0[j]).norm())))
            segfin = moved & valid & ~task._is_single
            for j in segfin.nonzero().flatten().tolist():
                pc = int(prev_code[j]); b0 = -float(((r0[j] - s0[j]) * u[j]).sum()); b1 = float(((r1[j] - s1[j]) * u[j]).sum())
                segd[SEG_NAMES[pc]].append((float((r1[j] - r0[j]).norm()) - float(g0[j]), b0, b1))
            before = torch.where(moved, prev_code, before); before[rs] = -1
            # new segment start (any segment): snapshot, then also after resets
            st = moved | rs
            ids = rs.nonzero().flatten()
            if len(ids): task.reset(ids)
            r0, r1 = root()
            s0[st] = r0[st]; s1[st] = r1[st]; u[st] = F.normalize(r1 - r0, dim=-1)[st]; g0[st] = (r1 - r0).norm(dim=-1)[st]
            valid[st] = True
    print("RESULT stand segment -> next | n | fencer0 backs off p50/mean | fencer1 backs off p50/mean | gap start -> end (mean)")
    print("RESULT   roles: LD = f0 lunges, f1 dodges; DL = f0 dodges, f1 lunges; LL = both lunge")
    for k in sorted(res, key=lambda k: (not k[1], k[0])):
        a = np.array(res[k])
        print("RESULT   %-3s %-8s n=%4d  f0 %+.3f/%+.3f  f1 %+.3f/%+.3f  gap %.2f -> %.2f" % (k[0], "lead-in" if k[1] else "mid", len(a),
              np.median(a[:, 0]), a[:, 0].mean(), np.median(a[:, 1]), a[:, 1].mean(), a[:, 2].mean(), a[:, 3].mean()))
    print("RESULT mid stands split by (segment before, segment after): f0 backs / f1 backs (mean)")
    for k in sorted(res2):
        a = np.array(res2[k])
        if len(a) >= 20: print("RESULT   %s -> S -> %s  n=%4d  f0 %+.3f  f1 %+.3f" % (k[0], k[1], len(a), a[:, 0].mean(), a[:, 1].mean()))
    print("RESULT gap change over each segment type (mean, all chain segments): gap delta | f0 backs | f1 backs")
    for k in sorted(segd):
        a = np.array(segd[k]); print("RESULT   %-3s n=%4d  gap %+.3f  f0 %+.3f  f1 %+.3f" % (k, len(a), a[:, 0].mean(), a[:, 1].mean(), a[:, 2].mean()))
    # by role, pooling LD/DL
    lun, dod = [], []
    for (nxt, lead), v in res.items():
        a = np.array(v)
        if nxt == "LD": lun += list(a[:, 0]); dod += list(a[:, 1])
        if nxt == "DL": lun += list(a[:, 1]); dod += list(a[:, 0])
    if lun: print("RESULT by upcoming role (LD+DL): future lunger backs %+.3f (n=%d), future dodger backs %+.3f" % (np.mean(lun), len(lun), np.mean(dod)))
main()
