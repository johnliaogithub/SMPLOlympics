"""Foot jitter / shuffle probe. Chains with the v34 recipe; env j uses policy POLS[j % 3] for both fencers.
Per foot per control step (30 Hz), split by that fencer's drill:
  travel      horizontal foot speed (m/s)
  on-ground   share of travel while the foot touches the ground at both ends of the step (scooting/sliding)
  micro       share of travel in air phases that never lift >= 2 cm (tiny hops)
  steps/s     air phases that lift >= 2 cm (real steps), per foot per second
  flicker/s   contact on/off changes per foot per second
  slip        true sliding: ankle/toe moving while THAT body touches the ground (> 25 N) at both ends of the step;
              slip m/s = per body (ankle/toe average); slip share = slip / ankle+toe travel (heel/toe roll is not slip)
  stand-exch  stand inside an exchange window (post-lunge recovery, held dodger); 'stand' = lead-ins / S segments
  reversal/s  back-and-forth: consecutive moves (>= 3 mm each) in opposite directions, per foot per second
Foot position = mean of ankle and toe; height = min(ankle, toe) z minus its median at reset; contact = > 50 N."""
import os, sys, collections
sys.path.insert(0, os.path.join(os.getcwd(), 'phc/paper'))
from common import make_task
import torch, numpy as np, hydra
from phc.train_fencing_strategy import FrozenLowLevelPolicy
from phc.env.tasks.humanoid_fencing_drills import NUM_DRILLS, DRILL_NAMES
POLS = {"v24": "output/HumanoidIm/paper_drills_s1/Humanoid_00150000.pth",
        "v33": "output/HumanoidIm/fencing_drills_v33/Humanoid.pth",
        "v34": "output/HumanoidIm/fencing_drills_v34/Humanoid.pth"}
@hydra.main(version_base=None, config_path="/pub0/johnliao/SMPLOlympics/phc/data/cfg", config_name="config")
def main(c):
    cfg, task = make_task(c, test=False, seed=0)
    N = task.num_envs; dev = task.device; names = list(POLS)
    pol = {k: FrozenLowLevelPolicy(v, NUM_DRILLS, device=dev) for k, v in POLS.items()}
    grp = torch.arange(N, device=dev) % len(names)
    task.step_counter = task.warmup_time + 10; task.reset()
    feet = {"L": task._lfoot_ids.tolist(), "R": task._rfoot_ids.tolist()}
    def bodies(i, ids):
        p = task._rigid_body_pos_list[i][:, ids, :2]                  # (N, 2, 2)
        on = task._contact_forces_list[i][:, ids].norm(dim=-1) > 25   # (N, 2) per body
        return p, on
    pb = {}
    def state(i, ids):
        p = task._rigid_body_pos_list[i][:, ids]                      # (N, 2, 3)
        xy = p[..., :2].mean(1); z = p[..., 2].min(1).values
        on = task._contact_forces_list[i][:, ids].norm(dim=-1).sum(-1) > 50
        return xy, z, on
    rest = {}
    for i in range(2):
        for f, ids in feet.items():
            rest[(i, f)] = float(state(i, ids)[1].median())
    prev = {}; prev_d = {}; air_max = {}; air_trav = {}
    # acc[(pol, drill)] -> sums
    acc = collections.defaultdict(lambda: collections.Counter())
    with torch.no_grad():
        for t in range(900):
            obs = task.obs_buf
            a = []
            for i, d in ((0, task.drill_ids), (1, task.opp_drill_ids)):
                z = torch.zeros(N, 32, device=dev)
                for k, nm in enumerate(names):
                    z = torch.where((grp == k)[:, None], pol[nm](obs[i * N:(i + 1) * N], d), z)
                a.append(z)
            drills = [task.drill_ids.clone(), task.opp_drill_ids.clone()]
            # stand split: 'stand-exch' = stand inside an exchange window (post-lunge recovery / held dodger)
            for i in range(2):
                drills[i] = torch.where((drills[i] == 2) & task._exch_active, torch.full_like(drills[i], NUM_DRILLS), drills[i])
            task.step(torch.cat(a, 0))
            rs = task.reset_buf.bool()
            for i in range(2):
                for f, ids in feet.items():
                    key = (i, f)
                    xy, z, on = state(i, ids); h = z - rest[key]
                    if key in prev and t > 5:
                        pxy, pon = prev[key]
                        d = xy - pxy; dist = d.norm(dim=-1)
                        valid = ~rs & (dist < 0.5)                    # skip resets / teleports
                        bp, bon = bodies(i, ids); obp, obon = pb[key]
                        slip = ((bp - obp).norm(dim=-1) * (bon & obon).float()).sum(-1)   # contact-point slip (m)
                        slip = torch.where(valid, slip, torch.zeros_like(slip))
                        btrav = torch.where(valid, (bp - obp).norm(dim=-1).sum(-1), torch.zeros_like(slip))   # ankle + toe travel
                        both_on = on & pon
                        pd = prev_d[key]
                        rev = (dist > 0.003) & (pd.norm(dim=-1) > 0.003) & ((d * pd).sum(-1) < 0)
                        flick = on != pon
                        # air phases: track max lift and travel; close when the foot lands
                        air_max[key] = torch.where(~on, torch.maximum(air_max[key], h), air_max[key])
                        air_trav[key] = torch.where(~on | ~pon, air_trav[key] + dist, air_trav[key])
                        land = on & ~pon
                        real = land & (air_max[key] >= 0.02); micro = land & (air_max[key] < 0.02)
                        for k, nm in enumerate(names):
                            for dr in range(NUM_DRILLS + 1):
                                m = valid & (grp == k) & (drills[i] == dr)
                                if not bool(m.any()):
                                    continue
                                A = acc[(nm, dr)]
                                A["n"] += int(m.sum()); A["trav"] += float(dist[m].sum())
                                A["trav_on"] += float(dist[m & both_on].sum())
                                A["slip"] += float(slip[m].sum()); A["btrav"] += float(btrav[m].sum())
                                A["trav_micro"] += float(air_trav[key][m & micro].sum())
                                A["trav_real"] += float(air_trav[key][m & real].sum())
                                A["real"] += int((m & real).sum()); A["micro"] += int((m & micro).sum())
                                A["flick"] += int((m & flick).sum()); A["rev"] += int((m & rev).sum())
                        air_max[key] = torch.where(on, torch.zeros_like(h), air_max[key])
                        air_trav[key] = torch.where(on & pon, torch.zeros_like(h), air_trav[key])
                        air_trav[key] = torch.where(land, torch.zeros_like(h), air_trav[key])
                        prev_d[key] = torch.where(valid[:, None], d, torch.zeros_like(d))
                    else:
                        air_max[key] = torch.zeros(N, device=dev); air_trav[key] = torch.zeros(N, device=dev)
                        prev_d[key] = torch.zeros(N, 2, device=dev)
                    prev[key] = (xy, on); pb[key] = bodies(i, ids)
            ids = rs.nonzero().flatten()
            if len(ids): task.reset(ids)
    print("RESULT per foot (both fencers, both feet); rates per second at 30 Hz")
    print("RESULT %-5s %-12s %8s %8s %9s %7s %8s %8s %9s %10s" % ("pol", "drill", "foot-s", "trav m/s", "on-ground", "micro", "steps/s", "micro/s", "flicker/s", "reversal/s") + "  slip m/s  slip share")
    DN = list(DRILL_NAMES) + ["stand-exch"]
    for dr in range(NUM_DRILLS + 1):
        for nm in names:
            A = acc[(nm, dr)]
            if A["n"] < 3000: continue
            sec = A["n"] / 30.0; tr = max(A["trav"], 1e-9)
            print("RESULT %-5s %-12s %8.0f %8.3f %8.0f%% %6.0f%% %8.2f %8.2f %9.2f %10.2f" % (
                nm, DN[dr], sec, A["trav"] / sec, 100 * A["trav_on"] / tr, 100 * A["trav_micro"] / tr,
                A["real"] / sec, A["micro"] / sec, A["flick"] / sec, A["rev"] / sec) + "  %8.3f  %8.0f%%" % (A["slip"] / 2 / sec, 100 * A["slip"] / max(A["btrav"], 1e-9)))
main()
