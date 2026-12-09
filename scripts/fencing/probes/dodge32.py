import os, sys, collections
sys.path.insert(0, os.path.join(os.getcwd(), 'phc/paper'))
from common import make_task
import torch, numpy as np, hydra
import torch.nn.functional as F
from phc.train_fencing_strategy import FrozenLowLevelPolicy
from phc.env.tasks.humanoid_fencing_drills import NUM_DRILLS, SEG_LD, SEG_DL, SEG_S
# Each LD/DL exchange (chains only, fixed distance): dodger's movement along the line (back = away from the lunger)
# and sideways, lunger's advance, gap at start/end, and whether the lunge touched.
@hydra.main(version_base=None, config_path="/pub0/johnliao/SMPLOlympics/phc/data/cfg", config_name="config")
def main(c):
    cfg, task = make_task(c, test=False, seed=0)
    low = FrozenLowLevelPolicy(cfg.env.low_level_checkpoint, NUM_DRILLS, device=task.device); N = task.num_envs; dev = task.device
    task.step_counter = task.warmup_time + 10; task.reset()
    act = torch.zeros(N, dtype=torch.bool, device=dev); lunger = torch.zeros(N, dtype=torch.long, device=dev)
    p0 = torch.zeros(N, 2, 2, device=dev); last = torch.zeros(N, 2, 2, device=dev); hit = torch.zeros(N, dtype=torch.bool, device=dev)
    fromS = torch.zeros(N, dtype=torch.bool, device=dev); steps = torch.zeros(N, device=dev)
    rows = []
    hd = int(task._build_key_body_ids_tensor(['Head'])[0]); pv = int(task._build_key_body_ids_tensor(['Pelvis'])[0])
    pk = torch.zeros(N, device=dev); lean0 = torch.zeros(N, device=dev); lean = torch.zeros(N, device=dev); pb = torch.zeros(N, device=dev)
    root = lambda: torch.stack([task._humanoid_root_states_list[i][:, :2] for i in range(2)], 1)
    with torch.no_grad():
        for t in range(900):
            obs = task.obs_buf; idx_b = task._seg_idx.clone()
            task.step(torch.cat([low(obs[:N], task.drill_ids), low(obs[N:2*N], task.opp_drill_ids)], 0))
            rs = task.reset_buf.bool()
            hl = torch.stack([task.sword_hit_list[i].squeeze(-1).bool() for i in range(2)], 1)   # (N,2): agent i touched
            hit |= act & hl.gather(1, lunger[:, None]).squeeze(1)
            # finish exchanges whose segment moved on or whose bout ended (use positions from the previous step)
            fin = act & ((task._seg_idx != idx_b) | rs)
            for j in fin.nonzero().flatten().tolist():
                L, D = int(lunger[j]), 1 - int(lunger[j])
                fwd = F.normalize(p0[j, D] - p0[j, L], dim=-1); side = torch.stack([-fwd[1], fwd[0]])
                dd = last[j, D] - p0[j, D]; dl = last[j, L] - p0[j, L]
                rows.append([float((dd * fwd).sum()), float((dd * side).sum().abs()), float((dl * fwd).sum()),
                             float((p0[j, D] - p0[j, L]).norm()), float((last[j, D] - last[j, L]).norm()), float(hit[j]), float(fromS[j]), float(steps[j]),
                             float(pk[j]), float(lean[j] - lean0[j])])
            act &= ~fin
            code = task._seg.gather(1, task._seg_idx[:, None]).squeeze(1)
            new = (~rs) & ((task._seg_idx != idx_b)) & ((code == SEG_LD) | (code == SEG_DL))
            if new.any():
                r = root(); p0[new] = r[new]; act |= new; hit[new] = False; steps[new] = 0
                lunger[new] = torch.where(code[new] == SEG_LD, 0, 1)
                prev = task._seg.gather(1, (task._seg_idx - 1).clamp_min(0)[:, None]).squeeze(1)
                fromS[new] = prev[new] == SEG_S
            r_now = root()
            # dodger peak backward speed and head lean back (head behind pelvis along the line), from exchange start
            Lx = lunger; Dx = 1 - lunger
            pd = r_now.gather(1, Dx[:, None, None].expand(-1, 1, 2)).squeeze(1); pl = r_now.gather(1, Lx[:, None, None].expand(-1, 1, 2)).squeeze(1)
            fw_ = F.normalize(pd - pl, dim=-1)
            back_pos = (pd * fw_).sum(-1)
            bp = torch.stack([task._rigid_body_pos_list[i] for i in range(2)], 1)   # (N,2,B,3)
            bD = bp[torch.arange(N, device=dev), Dx]
            ln = ((bD[:, hd, :2] - bD[:, pv, :2]) * fw_).sum(-1)                    # >0 = head further from the lunger than the pelvis
            fresh = new
            pb = torch.where(fresh, back_pos, pb); lean0 = torch.where(fresh, ln, lean0); lean = torch.where(fresh, ln, lean); pk = torch.where(fresh, torch.zeros_like(pk), pk)
            sp = (back_pos - pb) * 30.0
            pk = torch.where(act & ~fresh, torch.maximum(pk, sp), pk); lean = torch.where(act & ~fresh, torch.maximum(lean, ln), lean)
            pb = back_pos
            last = r_now
            steps += act.float()
            ids = rs.nonzero().flatten()
            if len(ids): task.reset(ids); act[ids] = False
    a = np.array(rows); s = a[:, 6] > 0
    def show(m, name):
        b = a[m]
        print("   %-8s n=%4d | hit %4.1f%% | dodger back p50 %+.2f m | side %.2f | lunger fwd %+.2f | gap %.2f -> %.2f | peak back speed p50 %.2f m/s (>1 m/s: %3.0f%%) | head lean back p50 %+.3f m"
              % (name, len(b), 100 * b[:, 5].mean(), np.median(b[:, 0]), np.median(b[:, 1]), np.median(b[:, 2]), np.median(b[:, 3]), np.median(b[:, 4]), np.median(b[:, 8]), 100 * (b[:, 8] > 1.0).mean(), np.median(b[:, 9])))
    print("RESULT exchanges after a stand (first-exchange-like):"); show(s, "all"); show(s & (a[:, 5] > 0), "hits"); show(s & (a[:, 5] == 0), "misses")
    print("RESULT all exchanges:"); show(np.ones(len(a), bool), "all")
main()
