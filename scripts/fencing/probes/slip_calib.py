"""v35 calibration: distribution of _foot_slip (m/s, ground-touching ankle/toe bodies) per drill under the given policy,
and what the slip-aware 'planted' term (contact * exp(-(slip/sv)^2)) would pay vs the old contact-only term."""
import os, sys, collections
sys.path.insert(0, os.path.join(os.getcwd(), 'phc/paper'))
from common import make_task
import torch, numpy as np, hydra
from phc.train_fencing_strategy import FrozenLowLevelPolicy
from phc.env.tasks.humanoid_fencing_drills import NUM_DRILLS, DRILL_NAMES, D_STAND, D_DODGE, D_ADVANCE, D_RETREAT
@hydra.main(version_base=None, config_path="/pub0/johnliao/SMPLOlympics/phc/data/cfg", config_name="config")
def main(c):
    cfg, task = make_task(c, test=False, seed=0)
    low = FrozenLowLevelPolicy(cfg.env.low_level_checkpoint, NUM_DRILLS, device=task.device); N = task.num_envs
    task.step_counter = task.warmup_time + 10; task.reset()
    S = collections.defaultdict(list)
    with torch.no_grad():
        for t in range(600):
            obs = task.obs_buf
            task.step(torch.cat([low(obs[:N], task.drill_ids), low(obs[N:2*N], task.opp_drill_ids)], 0))
            if t < 10: continue
            for i, d in ((0, task.drill_ids), (1, task.opp_drill_ids)):
                cf = task._contact_forces_list[i]
                for ids in (task._lfoot_ids, task._rfoot_ids):
                    on = cf[:, ids].norm(dim=-1).sum(-1) > 50
                    sl = task._foot_slip(i, ids)
                    for dr in (D_STAND, D_DODGE, D_ADVANCE, D_RETREAT):
                        m = (d == dr) & ~task.reset_buf.bool()
                        S[(dr, "slip_on")].append(sl[m & on].cpu()); S[(dr, "on")].append(on[m].float().cpu())
            ids = task.reset_buf.nonzero().flatten()
            if len(ids): task.reset(ids)
    for dr in (D_STAND, D_DODGE, D_ADVANCE, D_RETREAT):
        s = torch.cat(S[(dr, "slip_on")]).numpy(); on = torch.cat(S[(dr, "on")]).numpy().mean()
        q = np.percentile(s, [25, 50, 75, 90, 95])
        line = "RESULT %-8s n=%7d contact %4.0f%% | slip while in contact p25 %.3f p50 %.3f p75 %.3f p90 %.3f p95 %.3f | >0.1: %4.1f%% >0.3: %4.1f%%" % (
            DRILL_NAMES[dr], len(s), 100 * on, *q, 100 * (s > 0.1).mean(), 100 * (s > 0.3).mean())
        pays = "  planted (old %.2f)" % on + "".join("  sv=%.2f: %.2f" % (sv, on * np.exp(-(s / sv) ** 2).mean()) for sv in (0.05, 0.1, 0.2))
        dcost = "  dodge slip cost (w=1): %.3f" % (on * np.clip(s / 0.3, 0, 1).mean())
        print(line + pays + dcost)
main()
