"""Are v35's lunges bigger / more forceful (and do they jump)? Single lunge exchanges at 1.8 m (single_args.txt).
Lunger = agent 0 with policy POLS[j % 3]; target = agent 1: TARGET=stand -> fed STAND (v34 policy),
TARGET=dodge -> the v34 dodger (same for every lunger, delay from the args). Per lunge, from exchange start to
WIN steps after the lunge ends: hit, root travel toward the target (max), front (right) toe travel, peak forward
root speed, front-foot lift height, airborne frames (neither foot touching the ground, > 50 N), fall (head < 0.5 m)."""
import os, sys
sys.path.insert(0, os.path.join(os.getcwd(), 'phc/paper'))
from common import make_task
import torch, numpy as np, hydra
import torch.nn.functional as F
from phc.train_fencing_strategy import FrozenLowLevelPolicy
from phc.env.tasks.humanoid_fencing_drills import NUM_DRILLS, D_STAND
POLS = {"v33": "output/HumanoidIm/fencing_drills_v33/Humanoid.pth", "v34": "output/HumanoidIm/fencing_drills_v34/Humanoid.pth",
        "v35": "output/HumanoidIm/fencing_drills_v35/Humanoid.pth"}
if os.environ.get("LS_POLS"):   # e.g. LS_POLS=v35,v35_noanchor (folder suffix after fencing_drills_)
    POLS = {v: f"output/HumanoidIm/fencing_drills_{v}/Humanoid.pth" for v in os.environ["LS_POLS"].split(",")}
WIN = 30
@hydra.main(version_base=None, config_path="/pub0/johnliao/SMPLOlympics/phc/data/cfg", config_name="config")
def main(c):
    cfg, task = make_task(c, test=False, seed=0)
    N = task.num_envs; dev = task.device; H = task._head_id[0]; names = list(POLS); tgt = os.environ.get("TARGET", "stand")
    pol = {k: FrozenLowLevelPolicy(v, NUM_DRILLS, device=dev) for k, v in POLS.items()}
    dodger = FrozenLowLevelPolicy("output/HumanoidIm/fencing_drills_v34/Humanoid.pth", NUM_DRILLS, device=dev)   # fixed target
    grp = torch.arange(N, device=dev) % len(names)
    task.step_counter = task.warmup_time + 10; task.reset()
    rtoe = int(task._rfoot_ids[-1])
    B = lambda: torch.zeros(N, dtype=torch.bool, device=dev); Z = lambda: torch.zeros(N, device=dev)
    on, hit, ended, fell = B(), B(), B(), B()
    trav, toe_tr, vmax, lift, air, airrun, airmax, z0 = Z(), Z(), Z(), Z(), Z(), Z(), Z(), Z()
    post = torch.zeros(N, dtype=torch.long, device=dev); p0 = torch.zeros(N, 2, device=dev); t0 = torch.zeros(N, 2, device=dev); u = torch.zeros(N, 2, device=dev)
    prev = None; rows = []
    with torch.no_grad():
        for t in range(1800):
            obs = task.obs_buf
            a0 = torch.zeros(N, 32, device=dev)
            for k, nm in enumerate(names):
                a0 = torch.where((grp == k)[:, None], pol[nm](obs[:N], task.drill_ids), a0)
            od = torch.full_like(task.opp_drill_ids, D_STAND) if tgt == "stand" else task.opp_drill_ids
            task.step(torch.cat([a0, dodger(obs[N:2 * N], od)], 0))
            rs = task.reset_buf.bool()
            r0 = task._humanoid_root_states_list[0][:, :2]; r1 = task._humanoid_root_states_list[1][:, :2]
            head = task._rigid_body_pos_list[0][:, H, 2]; toe = task._rigid_body_pos_list[0][:, rtoe]
            cf = task._contact_forces_list[0]
            airborne = (cf[:, task._lfoot_ids].norm(dim=-1).sum(-1) < 50) & (cf[:, task._rfoot_ids].norm(dim=-1).sum(-1) < 50)
            new = task._exch_active & ~on & ~rs
            p0[new] = r0[new]; t0[new] = toe[new, :2]; z0[new] = toe[new, 2]; u[new] = F.normalize(r1 - r0, dim=-1)[new]
            for v in (trav, toe_tr, vmax, lift, air, airrun, airmax): v[new] = 0
            hit[new] = False; ended[new] = False; fell[new] = False; post[new] = 0; on |= new; prev_r = r0.clone() if prev is None else prev
            fwd = ((r0 - p0) * u).sum(-1)
            trav = torch.where(on, torch.maximum(trav, fwd), trav)
            toe_tr = torch.where(on, torch.maximum(toe_tr, ((toe[:, :2] - t0) * u).sum(-1)), toe_tr)
            if prev is not None:
                vmax = torch.where(on & ~new, torch.maximum(vmax, ((r0 - prev) * u).sum(-1) * 30.0), vmax)
            lift = torch.where(on, torch.maximum(lift, toe[:, 2] - z0), lift)
            air += (on & airborne).float(); airrun = torch.where(on & airborne, airrun + 1, torch.zeros_like(airrun)); airmax = torch.maximum(airmax, airrun)
            hit |= on & task.sword_hit_list[0].squeeze(-1).bool()
            fell |= on & (head < 0.5)
            ended |= on & ~task._exch_active; post += (on & ended).long()
            fin = on & (rs | (post >= WIN))
            for j in fin.nonzero().flatten().tolist():
                rows.append((int(grp[j]), float(hit[j]), float(trav[j]), float(toe_tr[j]), float(vmax[j]), float(lift[j]), float(air[j]), float(airmax[j]), float(fell[j])))
            on &= ~fin; prev = r0.clone()
            ids = rs.nonzero().flatten()
            if len(ids): task.reset(ids); on[ids] = False
    a = np.array(rows)
    print("RESULT target=%s, WIN=%d | p50 (p90) | airborne = neither foot on the ground" % (tgt, WIN))
    print("RESULT pol    n     hit   root travel     toe travel     peak fwd speed   toe lift      any airborne  airborne>=3 steps  fell")
    for k, nm in enumerate(names):
        m = a[:, 0] == k; x = a[m]
        f = lambda col: "%.2f (%.2f)" % (np.median(x[:, col]), np.percentile(x[:, col], 90))
        print("RESULT %-4s %5d  %5.1f%%  %s  %s  %s  %s  %5.1f%%        %5.1f%%        %4.1f%%" % (nm, m.sum(), 100 * x[:, 1].mean(), f(2), f(3), f(4), f(5),
              100 * (x[:, 6] > 0).mean(), 100 * (x[:, 7] >= 3).mean(), 100 * x[:, 8].mean()))
main()
