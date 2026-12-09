"""v34 env check: ripostes follow survived dodges, no delayed dodger in ripostes, counter bonus paid exactly on
riposte touches (bonus temporarily set to 1000 to make it visible), chains with inserted segments stay valid."""
import os, sys, collections
sys.path.insert(0, os.path.join(os.getcwd(), 'phc/paper'))
from common import make_task
import torch, hydra
from phc.train_fencing_strategy import FrozenLowLevelPolicy
from phc.env.tasks.humanoid_fencing_drills import NUM_DRILLS, SEG_LD, SEG_DL, SEG_NAMES, CHAIN_MAX_SEGS
@hydra.main(version_base=None, config_path="/pub0/johnliao/SMPLOlympics/phc/data/cfg", config_name="config")
def main(c):
    cfg, task = make_task(c, test=False, seed=0)
    low = FrozenLowLevelPolicy(cfg.env.low_level_checkpoint, NUM_DRILLS, device=task.device); N = task.num_envs
    task.counter_hit_bonus = 1000.0
    task.dodge_survive_bonus = 3000.0   # marks the env's own survived-dodge events in rew_buf
    task.step_counter = task.warmup_time + 10; task.reset()
    cnt = collections.Counter(); examples = []
    with torch.no_grad():
        for t in range(600):
            code0 = task._seg.gather(1, task._seg_idx[:, None]).squeeze(1).clone()
            idx0 = task._seg_idx.clone(); rip0 = task._riposte.clone(); live0 = ~task._chain_done & ~task._is_single
            touched0 = task._touched.clone()
            before = {k: float(v) for k, v in task._cstat.items()}
            obs = task.obs_buf
            task.step(torch.cat([low(obs[:N], task.drill_ids), low(obs[N:2*N], task.opp_drill_ids)], 0))
            after = {k: float(v) for k, v in task._cstat.items()}
            if after["rip_hit"] >= before["rip_hit"]:   # skip steps where the flush zeroed the counters
                dh = after["rip_hit"] - before["rip_hit"]; ds = after["survive_paid"] - before["survive_paid"]
                big = int((task.rew_buf[:N] > 500).sum())
                cnt["learner riposte hits (stat)"] += int(dh); cnt["steps with +1000 for learner"] += big
                cnt["learner survived dodges"] += int(ds)
                cnt["learner ripostes"] += int(after["rip_n"] - before["rip_n"])
                cnt["opp ripostes"] += int(after["rip_opp_n"] - before["rip_opp_n"])
                cnt["opp riposte hits"] += int(after["rip_opp_hit"] - before["rip_opp_hit"])
            # envs that moved to a new segment this step (no reset in between: same chain)
            moved = live0 & (task._seg_idx == idx0 + 1) & ~task.reset_buf.bool()
            code1 = task._seg.gather(1, task._seg_idx[:, None]).squeeze(1)
            exch0 = (code0 == SEG_LD) | (code0 == SEG_DL)
            dodger = torch.where(code0 == SEG_LD, 1, 0)
            surv = moved & exch0 & ~touched0.gather(1, dodger[:, None]).squeeze(1) & ~task._touched.gather(1, dodger[:, None]).squeeze(1)
            mir = torch.where(code0 == SEG_LD, SEG_DL, SEG_LD)
            should = surv & ~rip0
            r0 = task.rew_buf[:N]; sv = (r0 > 2500) & (r0 < 3500) & ~task._is_single
            rs = task.reset_buf.bool()
            cnt["ENV learner survive payouts (chains)"] += int(sv.sum())
            cnt["  ...followed by learner riposte (LD, flagged)"] += int((sv & task._riposte & (code1 == SEG_LD)).sum())
            cnt["  ...env reset this step"] += int((sv & rs).sum())
            cnt["  ...was itself a riposte (no re-riposte)"] += int((sv & rip0).sum())
            cnt["  ...other (BAD)"] += int((sv & ~rs & ~rip0 & ~(task._riposte & (code1 == SEG_LD))).sum())
            cnt["survived non-riposte dodge -> next seg"] += int(should.sum())
            cnt["  ...next is mirrored riposte"] += int((should & (code1 == mir) & task._riposte).sum())
            cnt["VIOL riposte flagged w/o survived dodge"] += int((moved & task._riposte & ~should).sum())
            cnt["VIOL riposte after riposte"] += int((moved & rip0 & task._riposte).sum())
            cnt["VIOL held dodger in riposte"] += int((task._riposte & ~task._chain_done & ~task._is_single & task._dodge_held.any(-1)).sum())
            cnt["held dodger in normal exch (sanity >0)"] += int((~task._riposte & task._exch_active & ~task._is_single & task._dodge_held.any(-1)).sum())
            cnt["VIOL seg_n > max"] += int((task._seg_n > CHAIN_MAX_SEGS).sum())
            for e in should.nonzero().flatten()[:2].tolist():
                if len(examples) < 6:
                    n = int(task._seg_n[e]); examples.append((t, e, int(task._seg_idx[e]), [SEG_NAMES[int(x)] for x in task._seg[e, :n]]))
            ids = task.reset_buf.nonzero().flatten()
            if len(ids): task.reset(ids)
    for k, v in cnt.items(): print("RESULT", k, v)
    for ex in examples: print("RESULT example (t, env, now at idx, chain):", ex)
    print("RESULT max seg_n", int(task._seg_n.max()))
main()
