# Fencing probes

These are one-off diagnostic scripts behind the results in `../DRILLS_CHANGELOG.md`, kept here so the numbers can be reproduced. `logs/` holds the RESULT lines each run printed.

## How to run

Run from the repo root with the isaac env:

```
export PATH=/pub0/johnliao/miniconda3/envs/isaac/bin:$PATH CUDA_DEVICE_ORDER=PCI_BUS_ID
python scripts/fencing/probes/<probe>.py $(cat scripts/fencing/probes/single_args.txt) [+env.dodge_delay_init=...]
```

- `single_args.txt` holds the single-exchange args (lunge vs dodge, 1.8 m ± 0.15, delay 0, v33).
- Chain-mode probes use the chain args recorded in the changelog entry for each probe.
- Probes build the env with `phc/paper/common.py:make_task`. A hand-rolled env setup hangs.
- Recorder-based scripts (`trace_bout1b.py`, `weak_clips.py`) are copies of `phc/visualize_dodge_eval.py` with a custom loop. Pass `+record_video=True` and `env.num_envs=1`. They exit with code 139 after saving, which is harmless.

## Probes

| Probe | Question | Log |
|---|---|---|
| `dodge32.py` | dodge sharpness and touches in chains | `dodge32_*.log`, `dodge33_*.log` |
| `delay_gait.py` | delay vs hit rate, retreat gait | `delay_gait_*.log` |
| `v33_check.py` | delayed-dodger hold/release correctness | `v33_check.log` |
| `crossplay.py` | lunger × dodger at a true 1.8 m (`CROSS=v33,v34` picks versions) | `cross_d0.log`, `cross_d49.log`, `cross34_d0/d27/d49.log` |
| `whodrifts.py` | who drifts, and in which segment | `drift_*.log`, `drift2_v33.log` |
| `reach.py`, `reach2.py` | lunge reach vs a standing target; fall check | `reach*_v33.log` |
| `trace_bout1b.py` + `rec_trace.sh` | replay chain_eval_v33 bout 1 with per-step kinematics | `trace_gpu0.log` |
| `dodgefreq.py` | how often v33 dodges like the reference | `freq_d0.log`, `freq_d49.log` |
| `weak_sweep.py` | weaker-muscle lunger vs a standing target | `weak_sweep.log` |
| `weak_dodger.py` | weaker-muscle lunger vs the real v33 dodger | `weak_dodger.log` |
| `weak_clips.py` | clips at 100/70/50% strength | `output/renderings/drills/weak_lunger_v33_b*.mp4` |
| v34_check.py | v34 riposte rule wired correctly (args in v34_args.txt) |
| `foot_jitter.py` | foot shuffle/slip per drill, v24/v33/v34 in v34 chains | `foot_jitter.log` |
| `slip_calib.py` | foot-slip speed per drill; what the v35 slip-aware planted term pays | `slip_calib.log` |
| `lunge_size.py` | lunge size / speed / jumps / falls, v33–v35, vs standing target or v34 dodger | `lunge_size.log` |
