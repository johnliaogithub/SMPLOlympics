# CVIS camera-ready: reviewer feedback and plan

Final paper due **2026-01-15**. 3 reviews, all **4 (Marginal Accept)**, confidence 1-2.
Page limit: 4 pages **excluding references**.

## Feedback (grouped)

### Raised by all three
1. **Baseline comparison is unfair or confounded.**
   - 1 baseline seed vs 3 of ours; our seeds vary widely (43-80%).
   - Different rules: baseline trained with the 45-frame win rule, evaluated with the 2-frame rule.
   - Different reward and budget, so the gain can't be attributed to the hierarchy.
   - R3 suggests: (a) evaluate both methods under both win rules; (b) retrain the flat baseline under
     our win/contact/termination rules; (c) train a flat policy with OUR shaped rewards and budget.
   - R2: ablations of the hierarchy, the rewards and drill-based training.
2. **"Human-like" isn't measured.**
   - Jerk, foot sliding and falls measure smoothness and stability, not human-likeness.
   - R3: evaluation-only comparison to the SMPLOlympics fencing mocap (stance width, lunge length
     and speed, sword-arm extension, or a discriminator / feature-distance score); otherwise soften
     "human-like" in the title and abstract.
   - R2: small human or expert study.

### Raised by one reviewer each
- R2: report std / confidence intervals.
- R3: motion metrics per drill or over fixed-length windows, plus mean bout length per method.
  En garde % is rewarded for our method only, so it is a skill check, not human-likeness.
- R2: only 2 drill transitions trained; test transitions not seen in training.
- R3: per-seed drill-selection frequencies and drill-switch rate. Does the low fall rate come from
  avoiding risky drills?
- R3 clarifications:
  - who the strategy plays against in self-play;
  - whether seeds were fine-tuned from the same checkpoint (camera-ready: all from scratch);
  - Table 2 touch fractions sum to ~1: are bouts with no touch excluded?
  - live dodger vs. refreshed-copy opponent in drills training;
  - Table 1 footnote 3 says no posture term for the lunge, but the Lunge row has 0.30 r_up;
  - control frequency (30 Hz), so "15 steps" and the "32-step horizon" read in seconds;
  - define en garde, termination and falls in the text (not footnotes); move Table 4 next to Table 1.
- R3 writing: put results in the abstract; unclear first sentence; Fig. 1 labels too small;
  typos ("an agents begin", "the baseline is a single seed").

## Decisions
- **Not doing (a), evaluation under the 45-frame win rule.** The 45-frame rule (45 cumulative frames
  of blade contact, 1.5 s at 30 Hz) is not how fencing scores. With (b) and (c), every policy trains
  and is evaluated under the 2-frame rule, which answers the rule-mismatch point directly.
  Response: say this in the paper.

## Plan
| # | Item | Answers | Status |
|---|------|---------|--------|
| 1 | Drills from scratch, 3 seeds, 2.4e8 steps (+ E10 fix) | seeds fine-tuned from same ckpt | done 2026-11-27 |
| 2 | Strategy on each, 730 iters (0.9e8 steps, total 3.3e8) | budget | done 2026-12-24 |
| 3 | Side splits (seed 2: 14k+1752 iters, 22k+1200 iters) | budget allocation | running |
| 4 | Flat policy, OUR match reward + rules + drill-wide shaping (arm-back 0.5, posture as hunch penalty 0.15; all x0.05 like the dense reward), 3 seeds x 40k epochs (cr_flatm_s*) | R3 (c), R2 hierarchy ablation | DECIDED 2026-12-27: not trained to 40k; report the stall as the result (see below) |
| 5 | Flat policy, SMPLOlympics reward unchanged, OUR rules (2-frame, body contact ends bout, falls), 3 seeds (cr_flato_s*) | R3 (b), 3 baseline seeds | running since 2026-12-26 22:32 (queue_flat.sh, d9b2386) |
| 6 | Head-to-head, 3x3 seeds, mean +- std / CI | R2 stats | after training |
| 7 | Motion metrics per drill / fixed windows + mean bout length | R3 metrics | after training |
| 8 | Drill usage and switch rate per seed (eval_h2h logs usage already) | R3 strategy behaviour | after training |
| 9 | Mocap comparison vs sample_data/fencing_all.pkl (stance, lunge, arm extension) | all: human-like | to do; else soften title |
| 10 | Unseen-transition test | R2 transitions | optional |
| 11 | Text fixes and clarifications above | R3 minor | at writing time |

Superseded: cr_flat_s0 (original reward, 2-frame rule, no contact rule) learned to shove for the
`strike` term: 0.4% of bouts with a touch, 25% falls. Not used in the paper.
- **Item 4 posture term:** the drills' +0.15 x uprightness bonus enters as a hunch penalty
  -0.15 x (1 - uprightness): same push toward upright, minus a per-step constant. With the bonus, an
  upright fencer nets +0.0025 per live step (after the 0.05 mix) against the 0.005 time cost, so stalling
  pays. Paper: "equivalent to the drills' posture bonus up to a per-step constant, removed so it does
  not cancel the time cost". Approved 2026-12-25.
- Superseded: cr_flatbr_s0 (match reward, no shaping) stalled into 100% timeouts by epoch ~1.6k
  (a smoke run with the same recipe and seed touched in 35% of bouts at epoch 1.5k), so it is unstable.

## Item 4 result (decided 2026-12-27)
Flat policy under our full match reward never discovers a touch; it learns to stall to the time limit.
- Smoke cr_smoke_match (seed 0, 1500 epochs, W&B e8pwzn30): touch 0% throughout; timeouts 0% -> 98% by epoch ~680, 100% by 1.3k.
- cr_flatbr_s0 (same reward without arm/posture shaping, W&B dvqsric2): 100% timeouts by epoch ~1.6k
  (its earlier smoke had reached 35% touch at 1.5k, so the outcome is unstable, but stalling is where it ends up).
- Why: a timeout costs ~-0.87 in time penalty vs -1 for a fall/OOB/contact; with no touches found, stalling is cheapest.
- Caveat for the paper: evidence is <=1.6k epochs (~6e6 steps), not the 40k-epoch budget, and 1-2 seeds.
User decision: report as the result, no further item-4 training.

## Item 5 smoke (2026-12-26, W&B ej9fooia)
Dec 24 CUDA illegal-memory-access crash did not recur (transient). At 1500 epochs: touch 0%, timeout 77%,
falls 9%, OOB 13%, raw strike rising to 3.5 -> policy farms contact force (arm/blade pushing at >0.4 m root gap).

## Eval results (2026-12-29, queue_eval.sh @ c7ae97e; rows tagged cr_* in output/paper/h2h.csv, metrics.csv)
3x3 head-to-head, strategy s vs item-5 flat f, mean of both sides (sides agree within 1-2 pts).
"lost" = own fall or own out-of-bounds with no touch (a -1 in our bout rules).

| s\f | f0: ours touch / ours lost / flat lost / contact | f1 | f2 |
|---|---|---|---|
| s0 | 0.00 / 0.55 / 0.27 / 0.09 | 0.21 / 0.36 / 0.04 / 0.33 | 0.77 / 0.01 / 0.20 / 0.00 |
| s1 | 0.03 / 0.89 / 0.02 / 0.04 | 0.00 / 0.31 / 0.02 / 0.67 | 0.09 / 0.06 / 0.85 / 0.00 |
| s2 | 0.00 / 0.75 / 0.03 / 0.18 | 0.00 / 0.59 / 0.11 / 0.28 | 0.38 / 0.02 / 0.60 / 0.00 |
Flat touch rate <= 0.3% in every pairing. Mean over 9: ours touch 0.17, ours lost 0.39, flat lost 0.24, contact 0.18.
f0/f1 shove our fencer over / out; f2 mostly falls/goes out by itself.
vs the paper's old flat (paper_flat_s0): ours touch share s0 0.33, s1 0.47, s2 0.81 (paper: 0.42/0.63/0.80).
Sanity: paper checkpoints through the new launcher reproduce paper (0.79 / 0.18).
Motion (240-step bouts): flat item 5 spine_up 0.83/0.55/0.91, en garde 0%, stance split <=0.06 m;
strategy spine_up 0.95-0.98, en garde 7-9%, split 0.25-0.47 m; jerk strategy 172/108/135 vs flat 188/531/78.

## Eval results with real body-contact rule (2027-01-02, queue_evalbc.sh @ 7a205d2; tags cr_bc_*)
Baseline = cr_flatoc_s{0,1,2} (SMPLOlympics reward, our rules + body_contact_term, 40k epochs). Both sides agree within 1 pt.
Share of touches (ours / (ours+flat)), strategy s (rows) vs flat f (cols):
| | f0 | f1 | f2 |
|---|---|---|---|
| s0 | 0.17 | 0.11 | 0.88 |
| s1 | 0.66 | 0.59 | 0.95 |
| s2 | 0.99 | 0.21 | 0.97 |
Mean over 9: share 0.61 +- 0.36 (std over pairs); ours touch 0.48, flat touch 0.23, contact endings 0.17
(s0 vs f1/f2: 54-59%), falls/OOB <= 8%. We win 6 of 9 pairings.
vs paper flat (unchanged by the rule): 0.34 / 0.50 / 0.83.
Splits (s2 drills ckpt 14k / 22k vs f0,f1,f2): 14k 0.38/0.34/0.85; 22k 0.97/0.60/0.96 (final s2: 0.99/0.21/0.97).
Motion (240-step bouts): flatoc now upright (spine_up 0.98-0.99), scores (9-22 touches/min), en garde 0%, stance split
<= 0.14 m; jerk flat 9/329/22 vs strategy 172/106/133 -> no smoothness claim. Ours: en garde 7-10%, split 0.25-0.47 m.

## Mocap evaluation (2027-01-02; scripts/fencing/camera_ready/mocap/)
Mocap `sample_data/fencing_all.pkl`: 38 clips, 20 fps, ~17 min. Sessions 001-010 = aria01 + aria02 are TWO FENCERS BOUTING
EACH OTHER in a shared frame (gap median 2.4 m, 1.2-4 m; facing each other; correlated distance-keeping), aria03 =
bystander. 11-14 have aria01 + aria03 only. aria01 right-handed; aria02 ambiguous. Video: output/camera_ready/mocap/03_fencing-006_pair.mp4.
AMP-style discriminator (amp_eval.py; h2h bouts s_i vs flatoc_i recorded with +env.h2h_dump; FK of both through the same
skeleton; mirror-augmented; per-method MLP, group 5-fold): **saturates** — AUC 1.000 for every seed of both methods.
Controls OK (mocap vs mocap 0.44, fencers vs bystanders 0.99). Single-frame pose alone also gives 1.000; no single joint
> 0.83 (legs match mocap within ~2 cm -> not a conversion bug). k-NN precision/recall vs half the mocap (human-vs-human
reference 0.80 / 0.79): strategy pooled 0.24 / 0.054, flat pooled 0.27 / 0.051 -> no difference, both far from human,
and noisy (an earlier run with a different reference sample suggested 0.096 vs 0.007 recall; not robust, don't use).
Conclusion: the mocap discriminator does not separate the methods. Next: interpretable stats vs mocap, or soften "human-like".

## PULSE-tracked mocap as the human reference (2027-01-02; see mocap/README.md)
Tracking (PHC criterion, fencing humanoid): bystanders 14/15 clips fully; fencers 4/23 fully, mean 49% of each clip
before failure (~5.5 min of tracked fencing). MPJPE on successful clips 85 mm (plain SMPL body: 71 mm). Run-to-run
success varies (22 vs 18/38 on two runs with the plain body).
Joint space (amp_eval.py AMP_REF=tracked): classifier AUC still 1.000 for both methods (tracked vs raw mocap 0.998).
k-NN vs half the tracked-human sessions, 10 resamples: recall (coverage) strategy 0.147+-0.033 vs flat 0.076+-0.037
(strategy higher in 9/10; per seed pair 0.045/0.017, 0.175/0.058, 0.054/0.008); precision 0.33 both; human-half
reference 0.76/0.68; bystander 0.85/0.06.
Latent space (latent_eval.py, decoder-input latents): Frechet distance to tracked human, W=1: strategy 5.7 vs flat 7.9
(closer 10/10; per seed 5.7/11.8, 7.4/7.3, 8.4/8.7), W=10: 64 vs 98; human-half reference 0.26 (W=1), bystander 4.0.
Precision strategy 0.043 vs flat 0.001 (every seed). Latent recall noisy (flat 0.21+-0.15) -> not used. AUC 1.000 both.
Latent norms similar for all (median 4-6) -> not an out-of-range-latent effect.
Reading: both far from human (a standing bystander is closer than either); ours consistently closer than the flat
baseline (joint coverage ~2x, latent Frechet lower, latent precision 4% vs 0.1%), one seed pair ~tied.
