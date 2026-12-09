import os, sys, collections
sys.path.insert(0, os.path.join(os.getcwd(), 'phc/paper'))
from common import make_task
import torch, numpy as np, hydra
from phc.train_fencing_strategy import FrozenLowLevelPolicy
from phc.env.tasks.humanoid_fencing_drills import NUM_DRILLS, SEG_LD, SEG_DL, D_STAND, D_DODGE, D_LUNGE_UPPER, D_LUNGE_GROIN
@hydra.main(version_base=None, config_path="/pub0/johnliao/SMPLOlympics/phc/data/cfg", config_name="config")
def main(c):
    cfg, task = make_task(c, test=False, seed=0)
    low = FrozenLowLevelPolicy(cfg.env.low_level_checkpoint, NUM_DRILLS, device=task.device); N = task.num_envs
    task.step_counter = task.warmup_time + 10; task.reset()
    # per (env, agent) dodger in an exchange: record the local step at which its drill first becomes DODGE
    seen = collections.Counter(); bad = collections.Counter(); delays = []
    first_dodge = {}
    with torch.no_grad():
        for t in range(400):
            obs = task.obs_buf
            task.step(torch.cat([low(obs[:N], task.drill_ids), low(obs[N:2*N], task.opp_drill_ids)], 0))
            lp = task._local_progress(); code = task._seg.gather(1, task._seg_idx[:, None]).squeeze(1)
            for i, d in ((0, task.drill_ids), (1, task.opp_drill_ids)):
                held = task._dodge_held[:, i]
                # while held: must be STAND and lp < hold; a dodger never shows DODGE before its hold is over
                early = (d == D_DODGE) & task._exch_active & (lp < task._dodge_hold) & (task._dodge_hold > 0)
                bad["dodge before hold over"] += int(early.sum())
                bad["held but not stand"] += int((held & (d != D_STAND)).sum())
                bad["held past hold"] += int((held & (lp > task._dodge_hold)).sum())
                seen["held steps (chain)"] += int((held & ~task._is_single).sum())
                seen["held steps (rehearsal)"] += int((held & task._is_single).sum())
                rel = (d == D_DODGE) & task._exch_active & (lp == task._dodge_hold)
                seen["released at hold (chain)"] += int((rel & ~task._is_single).sum())
                seen["released at hold (rehearsal)"] += int((rel & task._is_single).sum())
            delays.append(task.dodge_delay)
            ids = task.reset_buf.nonzero().flatten()
            if len(ids): task.reset(ids)
    print("RESULT counts:", dict(seen)); print("RESULT violations:", dict(bad))
    h = task._dodge_hold[task._dodge_hold > 0].float()
    print("RESULT sampled holds now: mean %.2f min %d max %d | delay value start %.2f end %.2f (curriculum updates every 32 steps)" % (h.mean(), h.min(), h.max(), delays[0], delays[-1]))
main()
