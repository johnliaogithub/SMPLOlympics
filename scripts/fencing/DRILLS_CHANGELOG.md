# Fencing Drills — Version Changelog

Research log of the drill-conditioned low-level policy (`HumanoidFencingDrillsZ`).
Newest version on top. Append a new section per trained version.

NOTE on reproducibility: code was iterated in the working tree without a commit per
version, so exact v1-v4 reward code is NOT bit-recoverable from git — these notes are
the human record. Going forward: commit + tag per version, and behavior changes are
config flags (logged to W&B) rather than code replacements. See v5.

---

## v31 — every bout is a chain of paired drills (templates + random chains); v30 warm-start

**v30 result:** the curriculum settled at 1.68 m with a 50% exchange-1 hit rate; front-foot landing ~step 24;
no-lift 1%; advance sword up 89%, feet crossed 1%. Chained falls at 1.7 m: 0.4% (v24 policy: 70%). The dodge
learned to end where the frozen stand recovers. Exchange-2 lunges touched only 8% (exchange-1: 56%).
User: "really good". Issues: advance learned to lunge (likely partly v30's strict 1.0 m/s shaping); step
left/right circle the opponent (the strip is 2 m wide and the reward is lateral speed relative to the opponent,
so after ~20 steps sideways it sprints in and orbits at ~0.6 m for full reward; v24 did the same).

**Change** (user design):
- **`chain_mode`:** every bout is a chain of (learner, opponent) segments: S = stand/stand (frozen v24),
  AR/RA = advance/retreat, LD/DL = lunge/dodge, LL = lunge/lunge.
- **Templates** (each mirrored half the time): A = S LD S DL; C = S RA LD S; D = A twice; E = AR RA S LD.
  **Random chains:** start S, 3–6 segments; after S: AR RA LD DL LL; after AR/RA: AR RA S LD DL LL; after an
  exchange: S or the opposite exchange immediately (counter-lunge); LL at half weight and always last.
  Template share 70% → 50% linearly over 3000 epochs.
- **Lengths:** lead-in S 20–40, later S 20–45, footwork 15–45; an exchange ends when the lunge ends (front-foot
  landing + 2, touch, or no lift by 15) or at 28.
- **Touches** are scored and the bout continues, except LL: first touch ends the bout, the touched fencer gets
  −20 (both if simultaneous); LL also ends when both lunges are over.
- **Strip:** crossing an end line = −20 (once) and ends the bout; a side line ends it. Start in the middle at the
  curriculum distance ± 0.15 m (curriculum continues from 1.7; only exchanges entered from S count).
- The dodge survive bonus (+20) is paid when the lunge ends without touching the dodger.
- **Footwork:** target 0.8 m/s, k=8, both ways; no advance stop rule. Steps left/right dropped (in no chain).
- **Episodes 300 steps**; no footwork timeout; `lunge_recover_as_stand` off (the chain handles it).
- **W&B `chain/*`:** template_p, templated_frac, completed_frac, end_{fall_S,fall_foot,fall_exch,oob_end,oob_side}_frac,
  pair_gap_start/end/change (advance/retreat segments), ll_{learner_hit,opp_hit,double,none}_frac, hit_rate_<template>.

**Code checks before launch** (v30 policy in the v31 env, 256 envs, episodes reset as in training):
- Template share 71% at start, 47% after the anneal; drill pairs matched the segment at every step (0 mismatches);
  segment lengths within range; exchanges end ~landing + 2 (p50 18–23 steps), cap 28.
- Survive bonus paid at DL ends (79–82); LL: touched learner −20 and the bout ended the same step (11/11, 15/15).
- End-line −20.0, paid once.
- Two bugs found and fixed: ending categories overlapped (a fall and an exit on the same step counted twice), and
  **the base env's out-of-bounds flag lags one step** (computed before positions refresh), so the end-line penalty
  could be paid twice and exits were double counted. After the fix the counters match the actual resets exactly
  (626 completed, 110 falls, 40 exits over 400 steps).
- Probe pitfall (again): probes must reset ended envs, or post-episode states pollute the counts.
- Starting point: ~14% of bouts end in a fall, 76% of those in stand segments (frozen stand after footwork or a
  counter-lunge). Watch `chain/end_fall_S_frac`.

- **Warm-start:** v30 @ 156000. Launch: `bash scripts/fencing/train_fencing_drills.sh C 6000` (tmux `fencing_v31`, GPU 1).

## v30 — lunge ends when the front foot lands; exchange-distance curriculum; faster footwork; v24 seed 1 warm-start

**v29 result:** frozen stand works (good guard everywhere), but the 15-step cap was too short. From 2.1 m v24's
lunges touch at step 21 (p90 26), so few could land; with a miss worth 0, v29 stopped lunging (exchange touches
5%, lunger moves −0.03 m, tip never closer than ~1 m to the chest) and the dodge had nothing to learn from.
Advance had perfect form but went 0.42 m/s (v24: 0.86): the old speed shaping still paid 73% at 0.42.

**Lunge timing measured** (v24, both fencers in frozen-v24 en garde, lunge vs a still guard, 256 envs):
front foot lifts at step 3–4 and lands at ~17–20 (a ~0.5 s lunge). Touched by landing + 2 steps: 77% at 1.6 m,
80% at 1.8, 68% at 2.0, 38% at 2.2, 3% at 2.4. Back in full en garde after landing (frozen stand): median 7–10
steps, p90 14–16, falls 2–5%, well inside the rest of the exchange + the 30–45-step mid stand (kept as is).

**Change** (on top of v29; user design):
- **`lunge_end_on_land`:** in an exchange the lunge ends 2 steps (`lunge_land_grace`) after the front (right) foot
  lands. The foot counts as lifted only after the right toe rises `lunge_lift_height=0.08` m above its height at
  the switch (contact force alone flickers: 85 "landings" by step 6 with a 9 mm median toe rise). An early tap of
  a real step still ends it (user: that's on the lunger). No lift by `lunge_lift_deadline=15` = miss. The lunge
  also ends on its touch. The fixed 15-step cap is gone. A miss still pays 0 for the rest of the exchange.
- **Exchange-distance curriculum:** exchange bouts spawn at `exch_dist` ± 0.15 m (uniform). Every 32 reward steps
  (~1 epoch) `exch_dist` moves 5 mm toward a 50% exchange-1 hit rate (up if above, down if below), over the last
  100 exchange-1 lunges, bounded to [1.6, 2.4] m, starting at 2.0. A hit = the lunger touched before its lunge
  ended. Exchange 2's distance is wherever exchange 1 left them. Not saved in checkpoints (resets on resume).
- **Footwork:** target speed 1.0 m/s, shaping exp(−12·shortfall²) (was 0.7 and −4).
- **W&B `curriculum/*`:** `exch_distance`, `exch1_hit_rate`, `lunge_land_step`, `lunge_touch_frac`, `lunge_no_lift_frac`.

**Checks before launch** (v24 seed 1 in the v30 env, 256 envs):
- Bug found and fixed: the curriculum distance was overwritten by the older strike spawn rule (gap at the switch
  was 2.03 m whatever the setting). After the fix: setting 1.6 → median 1.61 m, 2.4 → 2.48 m, 2.0 → 2.05 m.
- Curriculum direction: from 1.6 (hit rate 80%) it moved up; from 2.4 (3%) down; 5 mm per update.
- Bug found and fixed: the hit rate counted touches after the lunge had ended; now only touches before the end.
- Lunge end: stands down exactly 2 steps after landing; landing median step 20 (matches the standalone measure).
- Miss reward exactly 0; roles swapped 167/167; advance reward fast-poor-form 0.62 vs slow-perfect-form 0.37.
- At 2.0 m: exchange-1 lunge touched 87% (whole exchange); falls 28%, mostly the ex1 dodger in the mid stand
  (as in v29). At 1.6 m falls are 62% (close-range collisions), at 2.4 m 2%.

- **Warm-start:** v24 seed 1 @ 150000. Launch: `bash scripts/fencing/train_fencing_drills.sh C 6000` (tmux `fencing_v30`, GPU 1).

## v29 — frozen v24 stand for both fencers; v24 seed 1 warm-start

**Why:** v24's stand holds en garde (sword up, still, wide base, ~0 falls). From v25 the trained stand drifted
to a forward-loaded, narrowing, shuffling stance, fell sideways, and then used the sword as a cane (v28 results).
User: freeze the stand and let lunge/dodge/recovery coordinate with it.

**Change:**
- **`frozen_stand_checkpoint=paper_drills_s1 @ 150000`:** whenever a fencer's drill is `stand` (lead-ins, between
  exchanges, after a lunge), its action comes from v24 seed 1's stand. Both fencers. The learner's own stand output
  has no effect (those steps stay in the PPO batch as noise).
- **Standalone stand drill off** (`drill_probs` stand 0).
- **`footwork_form_mode=gated`:** advance/retreat = 0.8·speed·(0.5 + 0.5·form) + 0.2·facing (form pays only while moving).
- **`exch_lunge_miss_zero=True`:** a lunger that reaches the 15-step cap without touching gets 0 reward for the rest
  of that exchange.
- Kept: v25 lead-ins (20–40), v26 `dodge_guard_w`, v27 chain, v28 cap 15 / speed 0.7 / advance stop at 2 m, `form/*`.
  Dropped: v27 gap-hold term (stand reward no longer trains), v26 closer spawns, no sword-floor penalty.

**Checks before launch** (v24 seed 1 policy in the v29 env, 256 envs):
- Frozen stand used: with RANDOM learner actions the stand holds v24's guard (falls 1%, tip 1.12 m, base 0.34 m);
  without the freeze the same random actions fall 95%.
- Chain: roles swapped 147/147; both lunger types stand down at step 15; reward after a missed lunge = 0 exactly.
- Advance reward: walking (poor form) 0.86 vs standing still in perfect form 0.41 (beyond 2.3 m).
- Touches: exchange 1 lunger 62%, exchange 2 37%.
- **Falls 28–30%, almost all in the stand between exchanges, and all by the fencer that just dodged** (learner
  dodged in ex1: learner fell in 39/155; learner lunged: the opponent dodger fell in 20/73). The frozen stand
  recovers from lunges but not from where v24's dodge ends. The dodge has to learn to end recoverably.

- **Warm-start:** v24 seed 1 @ 150000. Launch: `bash scripts/fencing/train_fencing_drills.sh C 6000` (tmux `fencing_v29`, GPU 1).

## v28 — lunger stands down after 15 steps, en-garde advance/retreat; v25 @ 154000 warm-start

**Why:** v27's chained exchanges never touched and missed lunges kept reaching for the whole 28-step window
(user: "lunging is too long"). The stand sword collapsed late in v25 (see v27 results), and advance never had
fencing footwork (walks normally, crosses feet, walks into the opponent; user: "even v24's walk was awkward").

**Change** (on top of v27):
- **Warm-start from v25 @ 154000**, before the sword collapse (sword up at 3 m: 84% vs 3% at 156000).
- **`exch_lunge_max_steps=15`:** in an exchange, the lunger's drill becomes `stand` after its touch or 15 steps.
  The exchange window (28) and chain now run on an explicit `_exch_active` flag instead of the drill ids.
- **`footwork_form_w=0.4`, `footwork_speed=0.7`, `advance_stop_gap=2.0`:** advance/retreat =
  0.6·(0.7·speed + 0.3·facing) + 0.4·(0.5·split + 0.5·sword − rear-foot-ahead), split and sword as in the stand.
  Advance speed pays only beyond 2 m (blending to stillness over 0.3 m).
- **W&B `form/*`:** `stand_sword_up_far` (stand at >2.5 m, not in an exchange), `advance_sword_up`,
  `advance_feet_crossed`, `dodge_sword_up`. Sword up = tip 0.7–1.6 m and aimed (cos > 0.8).
- Chained eval: one fixed camera per bout.

**Starting point** (v25 @ 154000 in the v28 env, 228 chained bouts), by lunge cap:

| cap | falls | exchange 2 lunger touched |
|---|---|---|
| 15 | 13% | 39% |
| 20 | 18% | 41% |
| 28 (none) | 24% | 44% |

Exchange-1 lunges almost never land with this checkpoint (<1% at every cap; gap at the switch ~2.3 m). Advance
reward by gap: 0.56 inside 1.8 m vs 0.87 beyond 2.3 m (stop works). Stand sword up at 3 m: 86%.

**Watch:** `form/stand_sword_up_far` staying high; advance feet crossing and sword; exchange-1 touches; falls.

- **Warm-start:** v25 @ 154000. Launch: `bash scripts/fencing/train_fencing_drills.sh C 6000` (tmux `fencing_v28`, GPU 1).

### v28 results (2026-11-11, 160000 epochs)

User (videos): exchanges just stand and occasionally raise the sword, no lunging; advance/retreat barely move;
stand eventually loses balance; the dodge clip doesn't move because the opponent never lunges.

W&B over training (154000 → 160000): `form/stand_sword_up_far` 0.76 → 0.42 → 0.09 → 0.01 → 0.10 (the sword
collapse recurred from the same start point); `form/dodge_sword_up` 0.29 → 0.70 → 0.02; lunge reward 0.62 → 0.45;
advance sword up 0.55 → 0.83 and feet crossed 1%, but advance does not move.

**Sword as a cane** (standalone stand at 3 m, 175 steps, no timeout, 256 envs):

| checkpoint | fell | tip on floor | hand+sword contact force with tip down |
|---|---|---|---|
| v24 seed 1 | ~0% | 3% | 49 N |
| v25 @ 154000 | 10% | 10% | 103 N |
| v25 final | 0% | 91% | 70 N |
| v28 | 6% | 71% | 83 N |

The sword is collidable (geoms on the right-hand body). Resting the tip on the floor carries ~70–100 N and goes
with fewer falls; a fall ends the bout and loses the remaining stand reward, which outweighs the 0.25 sword term.
Likely cause of the collapse; not yet confirmed by a fix.

Why nothing moves (reward reading, unconfirmed by ablation): standing still in form earns 0.4·form + 0.18 facing on
advance/retreat; an exchange lunger that waits out 15 steps is switched to stand and paid ~1/step, more than the
lunge's ~0.5/step.

**Why the stand can't stay upright** (standalone stand at 3 m, 175 steps, 256 envs; medians at step 60):

| | v24 s1 | v25 @154000 | v25 final | v28 |
|---|---|---|---|---|
| fell | ~0% | 9% | 0% | 6% |
| fall direction | – | 21 of 24 sideways | – | 11 of 15 sideways |
| tip on floor | 0% | 7% | 94% | 71% |
| front–back foot split | 0.39 m | 0.40 m | 0.17 m | 0.43 m |
| sideways foot spacing (step 30 → 120) | 0.34 → 0.34 m | 0.30 → 0.21 m | 0.20 m | 0.25 → 0.21 m |
| body centroid ahead of feet midpoint | −0.04 m | +0.17 m | +0.03 m | +0.18 m |
| root speed | 0.01 m/s | 0.21 m/s | 0.04 m/s | 0.11 m/s |
| pelvis height | 0.88 m | 0.88 m | 0.91 m | 0.90 m |

v24 holds the en-garde form standing still on a wide sideways base, weight centred. By v25 @154000 (before the
cane) the weight sits ~0.18 m forward over the front foot, the feet drift into a line (sideways base narrows), it
keeps shuffling, and it falls sideways. The cane comes after: v25 final narrows the stance (split 0.17) and leans on
the sword. All versions stand tall (pelvis ~0.9 m); a real en garde is bent-kneed.
Unconfirmed hypothesis: from v25 most stand-drill steps are exchange lead-ins that end in a lunge or dodge, so
"stand" learned a forward-loaded ready pose that can't be held for long standalone stands (same drill input).

## v27 — chained exchanges (stand → exchange → stand → swapped exchange); v25 warm-start

**Why:** v26 (closer spawns) failed: both fencers walked in to ~1 m and the lunge stopped committing.
Back to v25's exchange setup, and make every exchange bout a two-exchange chain so fencers learn to
recover to guard and attack/defend from where the last exchange left them.

**Change** (all exchange bouts; `train_fencing_drills.sh` V25_ARGS):
- **`chain_exchanges=True`:** lead-in stand (20–40) → exchange 1 (28) → both stand `chain_mid_steps=[30,45]` →
  roles swap (lunger dodges, dodger lunges; new lunge target random) → exchange 2 (28). Max ~141 of 175 steps.
- **Touches in exchange 1 are scored but don't end the bout.** Exchange 2 ends as before (dodger hit or timeout).
- **Each touch counts once per exchange:** the dodger's −20 and its survive bonus use a latch (`_touched`),
  reset at each switch. The lunger's hit was already once-only (two-phase lunge).
- **The dodger's own touches score nothing** (unchanged; the offline dodge reward has no hit term).
- **`stand_gap_w=0.3`, `stand_gap_band=[1.9,2.4]`:** during an exchange bout's stand phases, +0.3 for a
  root gap inside the band, falling off over 0.2 m outside it. Band = v25's own gap at the switch.
- **`dodge_guard_w=0.15`** kept from v26 (dodger keeps sword and stance; v26's one gain).
- Spawn distance and `exchange_guard_steps=[20,40]` are v25's; v26's `exchange_spawn_half_dist` is dropped.

**Starting point** (v25 policy in the v27 env, 256 envs, 228 chained bouts):

| | exchange 1 | exchange 2 |
|---|---|---|
| gap at switch p10/p50/p90 | 1.86 / 2.17 / 2.44 m | 2.36 / 2.84 / 3.23 m |
| lunger touched | 9% | 16% |
| dodger touched lunger | 0% | 4% |

- Roles swapped correctly in 193/193 chains reaching exchange 2; no bout ended during exchange 1.
- Falls 28.5% of chains (v25 single exchanges: 0%). 46 of 65 are the dodger in exchange 2, usually the
  fencer that just lunged; 17 in the mid stand. Falls end the bout.
- Note: the "v25 gap 1.55 m" quoted for v26 was v25 in v26's closer env, not v25's own.

**Watch:** falls in exchange 2; gap at the exchange-2 switch moving into 1.9–2.4 m; whether the dodge
still only retreats.

- **Warm-start:** v25 @ 156000. Launch: `bash scripts/fencing/train_fencing_drills.sh C 6000` (tmux `fencing_v27`, GPU 1).

### v27 results and form audit (2026-11-10)

Chained eval (10 bouts, `dodge_eval_chain_v27.mp4`): no touches in any exchange; all bouts time out. User: the
lunge runs too long (28-step window, a missed lunge keeps reaching); camera jumps at each exchange.

**Stand sword collapsed late in v25** (standalone stand, 256 envs, same env for all checkpoints):

| checkpoint | sword ok at 3 m | at 2 m |
|---|---|---|
| v24 seed 1 | 100% | 100% |
| v25 @ 152000 | 88% | – |
| v25 @ 154000 | 84% | – |
| v25 @ 156000 (final) | 3% | 95% |
| v26, v27 | 19%, 12% | v27 95% |

The reward still pays ~0.8/step for the raised sword at 3 m, so this is the policy, not the reward. v26 and v27
inherited it from v25 @ 156000. Cause unconfirmed; guess: v25's dodge retreats to ~3 m with the sword down,
and that habit leaked into the 3 m stand.

**Advance never had fencing footwork** (all versions v20–v27): reward is speed toward + facing only. Feet cross
24–39% of steps (an ordinary walk), sword ok 0–13%, and since v22's standing opponent it walks into it (gap p10
0.2–0.9 m). v27 is the worst for form: feet crossed 39% (v25 17%), split +0.07 m (v25 +0.20).

## v26 — closer exchanges, dodge keeps its guard; v25 warm-start

**v25 result** (details: `DODGE_INVESTIGATION.md`, 2026-11-04):
- En garde works: full stance 91% by step 30 (v24 seed 1: 45%), median split 0.44 m.
- Dodger hit only 6%, lunge lands 5%, but by walking back 0.78 m from ~2 m in a 28-step window. Sideways 0.07 m.
- The dodge drops its sword and crosses its feet while retreating (split +0.45 → −0.53 m, one traced bout).

**Change:**
- **`exchange_spawn_half_dist=[0.6,0.75]`:** exchange bouts spawn closer; stationary lunges stay at 1.0.
- **`dodge_guard_w=0.15`:** adds `0.15·(sword + clamp(split/0.25, 0, 1))` per step to the dodge reward, at most 8.4 over a
  bout against ±20 for surviving or being hit.
- **`exchange_guard_steps=[30,40]`:** the sword is up 93% by step 30 (78% at step 20).

**Starting effect, before training** (v25 policy, 256 bouts each, lead-in 30–40):

| half-distance | gap at the switch p10/p50/p90 | dodger gets hit |
|---|---|---|
| 0.85 | 1.82 / 1.92 / 2.05 m | 18.8% |
| 0.7–0.85 | 1.61 / 1.80 / 1.95 m | 48.4% |
| 0.7 | 1.41 / 1.62 / 1.79 m | 73.8% |
| **0.6–0.75 (v26)** | 1.27 / 1.56 / 1.77 m | **70.7%** (median step 10) |

- The gap exceeds twice the half-distance because of lateral spawn jitter and drift during the lead-in.
- Lunge vs a live dodger at v26 range: lands 73.4% (median step 9).
- Survivors at v26 range still mostly retreat: 0.73 m back, 0.14 m sideways.
- Blades touch in 10 hit-steps of dodge lead-ins and 7 of lunge lead-ins, out of ~9,000 lead-in steps. No effect, since the drill is still stand.

**Watch:**
- The dodge has ~10 steps (0.33 s) to act, and the switch signal is simultaneous. If that is too short to learn, widen the range.
- `dodge_far_value=0.5` still pays more than a small off-line offset, so retreating past the 1.5 m gate can still pay
  (0.1/step). Not changed.
- Self-play: if both the dodge and the lunge stop changing, it has stalled.

- **Warm-start:** v25 @ 156000. Launch: `bash scripts/fencing/train_fencing_drills.sh C 6000`.

### v26 results (2026-11-04, 162000 epochs; 256 bouts, v25 and v26 policies in the v26 env)

| | v25 | v26 |
|---|---|---|
| Gap at switch, p10/p50/p90 (same spawn range) | 1.22/1.55/1.75 m | 0.82/1.07/1.35 m |
| Blade-contact steps during lead-in | 14 | 346 |
| Dodger got hit | 67% (median step 11) | 25% (median step 4) |
| Dodger move, along the gap | -0.36 m (back) | +0.17 m (toward opponent) |
| Dodger \|sideways\| / >0.2 m | 0.06 m / 7% | 0.12 m / 21% |
| Dodger split / tip height at step 27 | +0.27 m / 0.72 m | +0.30 m / 1.13 m |
| Lunge vs dodger, landed | 71% | 23% |
| Lunge vs dodger, forward | +0.68 m | +0.09 m |
| Lunge vs still, landed (no guard + guard) | 99.6% | 94.9% |

Verdict: failed as an exchange. Both fencers close to ~1 m during the stand lead-in, then barely move.
The lower got-hit rate is not dodging, and the lunge no longer commits against a dodger. The guard is
kept (v26's one real gain). W&B dodge 1.30 / lunge 0.59 hide this. Stand has no gap term, so nothing
holds distance; why the policy walks in has not been isolated.

## v25 — exchanges begin in en garde; v24 seed 1 warm-start

**v24 result** (`output/paper/metrics.csv`, 256 scripted bouts per seed; flat baseline in the last column):

| | seed 0 | seed 1 | seed 2 | flat |
|---|---|---|---|---|
| falls | 46% | 4% | 36% | 0% |
| time in en garde | 1% | 31% | 30% | 3.7% |
| bouts with a touch | 1% | 62% | 0% | 100% |

- Lunges launched after 40 steps of en garde land 96–100% (v23: 18%), with no falls.
- Falls cluster in the lunge right after advancing. The likely cause, lunging from beyond the trained
  1.8–2.2 m range, is untested.

**How fast the stand drill reaches en garde** (from an exchange spawn; `survey_engarde` criteria, learner):

| step | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| 10 | 22% | 39% | 6% |
| 20 | 45% | 44% | 7% |
| 40 | 56% | 48% | 10% |
| 60 | 71% | 50% | 9% |

- Sword up (>93%) by step 20 in every seed. The foot split is what limits it: median 0.23–0.31 m (seed 2: 0.16 m),
  with the criterion at 0.25 m, so only about half of seed 1's lead-ins reach full en garde.
- Seed 2 rarely reaches the stance at all, despite the 30% above. The two tests differ in schedule and spawn.

**Change:**
- **`exchange_guard_prob=1.0`, `exchange_guard_steps=[20,40]`:** in dodge bouts and lunges against a live dodger,
  both fencers hold the stand drill for a random 20–40 steps, then switch on the same step. The lead-in starts at 20
  because the sword is up by then in every seed. The 28-step window counts from the switch.
- **Fix:** the dodge survive bonus now also counts from the switch. Without this it would pay on every step past 28.
- **Lunge lead-in from v24 kept:** `lunge_guard_prob=0.5`, `[10,40]`. The paper recipe is unchanged, since `V25_ARGS`
  only applies without `EXP_NAME_OVERRIDE`.

**Starting effect, before training** (seed 1, 256 bouts each, timed from the switch):

| | from spawn | from en garde |
|---|---|---|
| dodger gets hit | 12.5% | **77.3%** (median step 20) |
| lunge lands vs a live dodger | 11.7% | **78.1%** (median step 20) |
| falls | 0% | 0% |

- Switch on the exact step in 256/256 bouts, no hits during the lead-in, survive bonus paid exactly once per survivor.
- The lunge from en garde is a real threat inside the window for the first time, so the dodge has something to learn from.

**Watch:**
- Half of each exchange bout is now lead-in, so dodge gets fewer training steps per epoch.
- `drills/stand` now also includes exchange lead-ins, so it isn't comparable to v24.
- Both fencers get the switch signal on the same step, so the dodger has no reaction delay.

- **Warm-start:** `paper_drills_s1` @ 150000 (lowest falls, best touch rate). Launch: `bash scripts/fencing/train_fencing_drills.sh C 6000`.

## v24 (paper recipe) — en-garde lead-in before lunges; v23 @ 144000 warm-start, 3 seeds

**v23 finding** (`phc/paper/eval_motion.py`, 256 bouts each, lunge from lunge range against a still opponent):

| lunge starts | bouts with a touch |
|---|---|
| from the spawn pose | 98% |
| after 15 steps of en garde | 64% |
| after 40 steps of en garde | 18% |

Training only ever started lunges from the spawn pose, so en garde → lunge, the sequence the strategy
and the paper rely on, mostly failed.

**Change:** `lunge_guard_prob=0.5`, `lunge_guard_steps=[10,40]`. Half of the lunge bouts against a still
opponent first hold the stand drill for 10–40 random steps, then switch to the lunge.
- The strike timeout, the stand/recovery timeout and the thrust-line capture count from the switch.
- Checked on v23: the switch lands on the exact step in 100% of guarded bouts; guarded lunges land 57%
  before any training on this.
- `drills/stand` now also includes these lead-in steps.

**Runs:** `scripts/fencing/paper/train_drills_warmstart.sh <seed>` (`GUARD=0` gives the plain v23 recipe),
seeds 0–2, 6000 epochs each, into `paper_drills_s<seed>/`.
Flat baseline: `scripts/fencing/paper/train_flat_baseline.sh`.
All runs: `scripts/fencing/paper/launch_paper_runs.sh`.

## v23 — lunge recovery handed to the stand drill; cheaper stepping in stand; v22 warm-start

**v22 result** (details: `DODGE_INVESTIGATION.md`, 2026-10-21):
- Stand: the feet split now, median 0.28 m (v21 0.00), but short of 0.45 m. It fidgets (still 0.95 → 0.60).
- Lunge: lands 100% at step ~20 and never falls. But it never recovers: the torso sags forward
  (spine_up at t65: 0.88 / 0.80 vs v21 0.94 / 0.92) until the 70-step cut, which looks like a fall.
  The recovery reward `0.5·still + 0.3·posture + 0.2·facing` pays for freezing in the deep lunge.
- Vs a dodger: lands 16% (v21 in the same env 23%).

**Change:**
- **`lunge_recover_as_stand=True` (user's design):** when a lunge lands against a still opponent,
  the bout's drill becomes `stand` for the rest of the bout, both the observation one-hot and the reward.
  - The bout then times out at `footwork_episode_length` (90), so ~70 steps of recovery.
  - Lunges against a live dodger are unchanged (28-step window, old recovery reward).
  - Smoke test with v22's policy: 100% switch at the hit, all bouts run to step 89, spine_up at t65 0.95.
  - **W&B:** `drills/stand` now includes post-lunge recovery steps, and `drills/lunge_*` holds only
    the steps up to the hit, so neither curve is comparable to v22's.
- **`engarde_split_shape=tri`:** split ramps up to 0.45 m, then falls linearly to 0 at 0.9 m. A deep
  lunge stance therefore has a gradient back toward guard (v22's Gaussian taper is ~0 there).
- **`engarde_weights`:** stand reward reweighted so stepping costs less:

  | term | v21 / v22 | v23 |
  |---|---|---|
  | planted (both feet > 50 N) | 0.25 | 0.20 |
  | split (feet 0.45 m apart, right ahead) | 0.25 | 0.35 |
  | sword (up, aimed at chest) | 0.25 | 0.25 |
  | still (root speed) | 0.15 | 0.10 |
  | facing | 0.10 | 0.10 |
  | left-foot-ahead penalty | — / −0.15 | −0.15 |

- **Unchanged from v22:** everything else.
- **Warm-start:** v22 @ 138000. Launch: `bash scripts/fencing/train_fencing_drills.sh C 6000`.

## v22 — stand-policy opponent, short footwork bouts, head-height fall ending, split ramp; v21 warm-start

**v21 result:**
- `drills/stand` rose 0.62 → 0.85 by ~20% of training, then plateaued.
- The sword came up (0.91–0.98), but the feet never split: −0.01 to 0.00 m for the whole bout.
  The split Gaussian (σ 0.15 around 0.45 m) is ~0 at feet-together, so it gave no gradient.
- **The frozen opponent topples** (ENV_AUDIT E8): Z=0 falls in 136 of 256 jittered stand bouts (median step ~106).
  The learner then steps its left foot toward the body on the floor (split −0.02 → −0.10 m).
  The user also saw advances walk into and knock over the opponent.

**Change:**
- **`frozen_opp_policy=stand`:** non-live opponents act with the synced learner snapshot's stand
  (en garde) drill instead of Z=0. Verified on v21 with the same jitter:
  - opponent falls 136/256 → **0/256**;
  - learner falls 28/256 → 0/256;
  - learner sword term at t=175: 0.35 → 0.90.
- **`footwork_episode_length=90`:** advance, retreat and stand time out at 90 steps (3 s) instead of 175.
  `step_left` / `step_right` stay at 175.
- **`fall_termination=True`, `fall_head_height=0.5`:** the bout ends when either fencer's head is below 0.5 m.
  This includes after warmup and in test (ENV_AUDIT E4).
  - It is not the upstream any-body < 0.15 m rule. On v21 that rule ended 209 of 216 bouts with both
    heads above 0.6 m (a lunging knee or the free hand near the floor). In a dodge bout that would also
    cost the dodger its survive bonus because of the lunger's knee.
  - With the head rule, the lowest head in normal play over ~700 steps × 256 envs was p0.1 = 0.64 m.
    Only real falls end bouts.
- **`engarde_split_shape=ramp`:** split pays split/0.45 linearly up to 0.45 m, then keeps the Gaussian taper.
- **`engarde_lfoot_fwd_w=0.15`:** penalty when the rear (left) foot is ahead of the front foot, full at 0.2 m.
- **`disc_coef=0`:** the discriminator no longer trains. It never affected the policy (`disc_reward_w=0`),
  and its demos were the single standing clip, so the `disc_*` graphs were meaningless.

**Seen, not fixed:** in `step_right` bouts the stand-policy opponent still falls in ~30% (54 of 175).
`step_left` is ~1%. Not yet investigated.

- **Unchanged from v21:** everything else.
- **Warm-start:** v21 @ 132000, copied into `fencing_drills_v22/`. Launch: `bash scripts/fencing/train_fencing_drills.sh C 6000`.

## v21 — en garde: the `stand` drill becomes a real ready stance; v20 warm-start

**v20 result** (`phc/eval_dodge_components.py`, 256 episodes; `verify_timing.py`):
- **Dodge survives 89%**, but only by stepping back ~0.9 m in 28 steps. It moves no distance sideways
  and stays on the attack line.
- **The lunge lands only ~12% against a dodger within 28 steps.** Against a still target it improved:
  97% land by step 25 (v19 91%).
- **The off-line reward is dead:** a constant 0.1/step. The 1.5 m gate never opens because the fencers
  stay 1.9–2.3 m apart. Facing and posture are identical across outcomes, so within a bout only the
  terminal ±20 separates success from failure.
- **Lunger falls:** 37% of 70-step chases, but all after step ~50 and none inside the 28-step window.

**Diagnosis (user):** both fencers spawn feet-together with the sword down.
- The attacker spends its first ~5–10 steps raising and aiming the sword.
- The dodger has no loaded stance to push off from.
- A survey (`phc/survey_engarde.py`) found **0 of 76,800 frames**, in any drill, with all of: both feet
  planted, feet split, sword up and aimed, and still.
  - `stand` is planted and still but feet-together with the sword on the floor (split 1%, sword 1%).
  - The lunge has the sword up (72–81%) but with the feet moving.
- So there's no ready stance to start bouts from, and a self-generated start-state bank is impossible
  with this policy.

**Change:**
- **`stand_engarde=True`:** the `stand` slot (index 2, so the drill count is unchanged and checkpoints
  stay compatible) now rewards
  `0.25·planted + 0.25·split + 0.25·sword + 0.15·still + 0.10·facing`:
  - planted: both feet bearing >50 N;
  - split: front (right) foot ahead of the rear foot, Gaussian around 0.45 m, σ 0.15;
  - sword: (blade·direction-to-opponent's-chest)² × Gaussian on tip height around 1.1 m, σ 0.3.
  - The posture bonus and free-arm penalty still apply as before.
  - Smoke test on v20's current stand: planted 1.00, still 0.98, facing 1.00, **split 0.00, sword 0.00**
    (tip at −0.03 m, on the floor). So it earns ≈0.5 of 1.0, and the rest only comes from taking the
    stance.
- **Drill mix:** `stand` weight 0.4 → 1.0 (≈18% of bouts) so the new stance gets practice. Dodge is
  still the largest share.

- **Unchanged from v20:** everything else.
- **Warm-start:** v20 @ 126000. Launch: `bash scripts/fencing/train_fencing_drills.sh C 6000`.
- **Next (v22):** once `survey_engarde.py` shows qualifying frames from `stand`, build a start-state
  bank from them and begin exchange bouts in en garde.

## v20 — boundary-observation fix + 28-step exchange window; v19 warm-start

**v19 result (re-measured on a symmetric env):** two-sided self-play made the lunge track, but the
dodge became a walk-back.
- The lunge lands ~44–47% against a live dodger.
- The dodger survives by retreating ~2.7 m over the 70-step bout.
- In real fencing a defensive step back is one step, so the drill was rewarding the wrong thing.

**Found while reconciling the evals** (full log in `DODGE_INVESTIGATION.md`): the strip-boundary
observation was **world-ordered**.
- The fencer at +y saw the two strip corners swapped ("the wall behind me is in front").
- The learner always trains at −y, so every self-play opponent so far (v17–v19 dodge attacker, v19
  dodging target, and agent 1 in all evals) ran with flipped boundaries.
- Effect: same network, mirrored starts: lunge 100% vs 77%, retreat 1.22 vs 0.72 m. This bug is from
  upstream (`3d99e8e`).

**Changes:**
- **`bbox_obs_facing_sorted=True`** (env default): corners are ordered by each fencer's own facing.
  - Agent 0's observation is bit-identical, so checkpoints stay valid.
  - Verified: mirrored observations identical, retreat bias 0.506 → 0.0005 m, all four side-swap
    match-ups symmetric.
- **`exchange_episode_length=28`** (0.93 s): dodge bouts and lunge-vs-live-dodger bouts end at 28
  steps; stationary lunges keep 70 (recovery phase).
  - Chosen from `phc/verify_timing.py` (v19):
    - A full-speed lunge on a still target lands 99.9% by step 28 (median 21).
    - The dodger can only get ~0.6–0.8 m away by then: one step, not a walk.
  - The dodge survival bonus fires at the new timeout.
  - Verified: dodge bouts end ≤28, lunge-vs-dodger at 28, lunge-vs-still at 70.
  - With v19's current speed, the lunge lands only ~10% against the dodger within 28 steps, so it must
    get faster.
- **Unchanged:** reward as v19 (rear-foot penalty off, ±20 win/lose), two-sided self-play 0.75,
  opponent sync every 500 epochs. **No fall penalty** (falls measured at 0.1–0.4% of bouts).
- **Warm-start:** v19 @ 120000. Launch: `bash scripts/fencing/train_fencing_drills.sh C 6000`.
- **Watch:**
  - the lunge's landing rate against a dodger within 28 steps (should rise from ~10%);
  - the dodger's step-back distance (should stay ≈ one step);
  - symmetry, via `phc/verify_roles.py`.

## v19 — two-sided self-play: the lunge also trains against a live dodger; v18 warm-start

**v18 result:** removing the rear-foot penalty made the sidestep bigger (mean 0.44 → 0.59 m) and
didn't turn it into a retreat (dy stayed +0.3–0.6 m). Still 0/10 hits, but still **left every time**,
so the pinned foot wasn't the cause.

**Diagnosis:** the lunge only ever trained against a **stationary** target: in lunge drills the
opponent is overridden to Z=0. It learned to strike where the target *is*, not to track it, so any
sidestep beats it and "always left" is never punished.
- Measured with v18 vs itself (`phc/verify_selfplay.py`): the lunge lands **100%** against a
  stationary target but only **35%** against a live dodger.
- (This doesn't match the dodge eval's 0/10; the setups differ in who is agent 0/1 and in counting
  follow-up attacks. To reconcile in the 256-episode eval.)

- **Change:** new `lunge_vs_dodge_prob` (drill sampler). In that fraction of lunge episodes the
  opponent actively dodges (the live snapshot, synced from the learner every 500 epochs) instead of
  standing still. Set to **0.75**; the remaining 25% stay stationary to protect basic accuracy.
  0 = old behavior.
  - Verified: 77.7% of lunge episodes got a live, unfrozen dodger; all stationary ones stayed frozen.
- **Why 25% stationary and not a KL anchor to the old policy:** with the fixed exploration sigma, the
  KL reduces to a squared distance between mean actions. It would anchor the moving-target states,
  which are exactly where we want change. Tracking a moving target should cover the stationary case
  anyway.
- **Other settings:** reward as v18 (footback 0), with `opponent_sync_frequency=500`.
- **Warm-start:** v18 @ 114000. Launch: `bash scripts/fencing/train_fencing_drills.sh C 6000`.
- **Watch:**
  - the lunge's landing rate vs a dodger (should rise);
  - the dodge's hit rate (may rise at first, which is fine);
  - whether "always left" breaks;
  - stationary-target accuracy in the drills recording;
  - cycling, so compare against v18 as a fixed reference, not only the latest version.

## v18 — dodge: remove the rear-foot-back penalty; v17 warm-start

**v17 result:** the first dodge that evades the real lunge. In the 10-bout eval it was hit 0/10
(v16: ~99%). It sidestepped left by 0.31–0.65 m in every bout while moving 0.3–0.8 m forward.

**Hypothesis:** it always goes left because the rear (left) foot is pinned by the foot-back penalty,
so the only way to get off the line is to move the right foot.

- **Change:** `dodge_footback_w` 0.25 → **0**. Everything else is identical to v17, including the
  reward and `opponent_sync_frequency=500`.
- **Risk to watch:** without the pin, nothing stops the dodge from becoming a retreat (out-of-bounds is
  ~6 m behind). In `record_dodge_eval.sh`, a consistently negative `dy` means it has started retreating.
  Also check whether `dx` now goes both left and right.
- **Warm-start:** v17 @ 108000. Launch: `bash scripts/fencing/train_fencing_drills.sh C 6000`.

## v17 — fix: the dodge's training opponent is now the learner (snapshot self-play); v16 warm-start

**Bug (T1 in `ENV_AUDIT.md`):** in drills training the dodge's lunging opponent is rl_games'
separate `agent_1_model`.
- With `switch_frequency=1e9` it was never synced from the learner. `save()` wrote it back unchanged
  and every warm-start reloaded it, so `Humanoid_op.pth` was bit-identical from drills-v3 to v16.
- Its lunge never lands: v16 was hit **0 of 1,024** times against it, vs **99%** against the
  learner's real lunge, which is what the evals and recordings use.
- So the dodge has had no real threat since v3. This explains:
  - v14/v15 drifting forward to farm the distance gate;
  - v16 freezing, the optimal policy when nothing ever lands.
- Lunges and footwork are unaffected (their opponent is overridden to Z=0).

**Fix:** new `opponent_sync_frequency` in `phc/learning/amp_self_play_agent.py`.
- The opponent gets a copy of the learner's actor/critic and obs/value normalization at the start of
  training, then every N epochs, and its stats are frozen between syncs. 0 = old behavior.
- Set to **500** in `train_fencing_drills.sh` (note the `+` prefix, since it's a new hydra key).
- **Verified with a real 4-epoch run** (sync every epoch): each saved `_op` is bit-identical to the
  previous epoch's learner (0.00 difference) and 0.366 away from the old frozen opponent.

- **Reward:** unchanged from v16 (hit −20 / survive +20 / evade_w 0.2 / far 0.5 / foot_back 0.25).
  Win/lose can finally bite, because hits now land in training.
- **Warm-start:** v16 @ 102000. Launch: `bash scripts/fencing/train_fencing_drills.sh C 6000`.
- **Expectation:** the dodge starts out hit very often against a real lunge (v16: 99%). Judge it by
  the hit-rate trend, using the realistic-opponent eval.

## v16 — dodge: constant out-of-range value, explicit win/lose dominant; v15 warm-start

**Motivation:** v15's dodge still moved forward. The code and sim were verified correct
(`phc/verify_dodge_reward.py`): the env reward matched an independent recomputation to 7e-7.
The cause was the reward itself:
- **The gate paid for closing in.** Bouts start 1.6–2.6 m apart, but the off-line term only paid
  inside 1.5 m. That made reward 0.82/step in range vs 0.18/step out of range, so getting close was
  worth 4.4x more per step.
- **Win/lose was not the main signal.** Measured over 1,913 dodge episodes, surviving beat getting
  hit by about 52 return, but the explicit hit penalty was only 5 of that (10%). The gated term alone
  was ~31 per surviving episode, and there was no explicit win.

**Changes:**
- **`dodge_far_value=0.5`:** beyond the 1.5 m gate, pay a constant 0.5 (in off-line units) instead
  of 0. That is about what an in-range dodger earns without really slipping (0.53), so closing in is
  roughly neutral, while a real slip in range is still worth up to 1.0. The gate is kept because
  distance matters.
- **`dodge_evade_w` 1.0 → 0.2:** scales the off-line term down.
- **Explicit win/lose:** `dodge_imhit_w` 5 → 20, plus the new `dodge_survive_bonus=20`, paid on the
  step the 70-step dodge episode times out without a hit.
- **`dodge_footback_w` 0.5 → 0.25:** keeps the anti-retreat pin, since out-of-bounds is ~6 m behind
  the dodger and wouldn't stop a retreat. At 0.25 it no longer outweighs win/lose (up to -17.5/episode
  vs -35).

Re-scoring v15's behavior with these weights, the explicit win/lose share of the
survive-vs-hit gap goes from 10% to 65%.

**Not done (on purpose):** no per-step "changing offset" reward, since it invites left-right
vibration. No explicit per-step survival reward either: per-step shaping is already positive, so it
acts as one.

- **Warm-start:** v15 @ 96000. Launch: `bash scripts/fencing/train_fencing_drills.sh C 6000`.
- **Note:** the env-audit issues (`ENV_AUDIT.md`) are still unfixed. None of them drives the
  forward drift.

## v15 — dodge: OFF-THE-LINE reward (replaces avoid_r); v14 warm-start

**Motivation:** v14's dodge got hit **9/10** under honest (swept) detection and moves **forward**
(eval: dy>0, dx≈0) instead of slipping. Diagnosed with `phc/measure_avoid_r.py`: avoid_r ("opp tip
far from my body") is **not** gameable-by-closing — it *falls* into the hit (214/215 episodes, slope
-0.077/step, 0.76→0.18) because got-hit ends the episode before the agent can get inside the point.
But it's a **weak** signal: high-by-default at range (per-episode mean avoid_r: got-hit 0.806 vs
survived 0.835 — barely separable), so it gives almost no gradient toward the actual slip. The agent
sits essentially **on** the thrust line (perpendicular offset only ~0.09–0.27 m into the hit).

- **Change:** new `dodge_offline` reward branch (priority over `dodge_pure`). Rewards the
  perpendicular offset of the learner's CLOSEST target from the opponent's thrust LINE (opp
  hand→tip, extended): `offline_r = clamp(min_target perp / dodge_offline_scale(0.4 m), 0, 1)`,
  gated on the opponent in range (gap<1.5 m). Dense, always-informative slip gradient that avoid_r
  lacked. **Closing is NOT penalized** (a slip-and-close is valid — the one v14 success closed).
  Keeps facing (0.2), im_hit (−5), and the rear-foot-back pin.
- **Only reward change vs v14** (`dodge_pure`→`dodge_offline`); other drills, phase-C probs and
  penalties unchanged; detector unchanged (hit_swept + swept `_check_hit_subset` from v14).
- **Warm-start:** from v14 @ 90000. ⚠️ **Caveat:** v14's dodge is a forward-attacker, so v15
  inherits that prior; the new dense off-line gradient should counter it, but if the forward drift
  persists, warm-start from v11 / a locomotion base or go fresh (`measure_avoid_r.py` on v11/base
  would confirm the prior's origin).
- **Verify:** `measure_avoid_r.py` (off-LINE offset should grow, got-hit rate fall) +
  `record_dodge_eval.sh` (dx should grow, GOT-HIT fall). Launch:
  `bash scripts/fencing/train_fencing_drills.sh C 6000`.

## v14 — retrain under the FIXED (swept) hit detector; v13 warm-start

**Motivation:** v1–v13 all trained under the tunneling hit detector (see the ENVIRONMENT FIX entry
below): fast committed thrusts didn't register, so the lunge learned SLOW contact. v14 is the first
drills version trained with the detector fixed on BOTH paths — `hit_swept=True` (episode/win
scoring) AND the lunge reward's own hit signal `_check_hit_subset` routed through the same swept,
thrust-gated, geometric test (gated to `hit_dist=0.15`, was a hardcoded 0.1). So a fast thrust that
reaches a target now earns `hit_r`.

- **Only change vs v13: the hit detector (env), not the reward weights.** All drill rewards, phase-C
  `drill_probs=[0.4,0.4,0.4,0.6,0.6,2.0,0.4,0.4]`, spawn jitter, foot/arm penalties are unchanged.
- **Warm-start:** from v13 @ 84000 (weights + opponent `_op` snapshot copied into the v14 dir);
  cumulative epoch counter continues. Launch: `bash scripts/fencing/train_fencing_drills.sh C
  max_epochs=90000` (= +6000; raise for longer).
- **Expectation / how to verify:** the lunge should shift from a slow reach toward a faster committed
  thrust (its `explosive_r` + per-step time penalty no longer fight an unrewarding hit signal).
  Confirm post-train with `phc/measure_tip_speed.py` — the registered-hit tip-speed distribution
  should climb above the old ≤5 m/s ceiling. If the lunge stays stuck slow (warm-start basin), retry
  warm-starting from v11 (pre-dodge-specialization) or a fresh phase A.

## ⚠️ ENVIRONMENT FIX — sword-tip TUNNELING in hit detection (affects ALL prior versions)

**What:** `check_sword_hit` (base `humanoid_fencing.py`) sampled the virtual sword tip ONCE per
30 Hz control step (`self.dt = control_freq_inv(2) × 1/60 = 33.3 ms`) and required that single tip
snapshot to be within `hit_dist` (0.15 m, measured to the target CENTER) AND a >50 N PhysX contact —
with NO CCD anywhere. So a fast thrust can cross a target's capture sphere entirely between two
samples and register nothing ("tunneling"). BOTH gates leak: the 30 Hz distance snapshot (33 ms) and
the 120 Hz contact force (thin blade, no CCD, 0.02 m contact offset).

**Proof (measured — LUNGE_UPPER drill, drills-v13, 128 envs; `phc/measure_tip_speed.py`):**
- Dead-center tunnel threshold: tip speed > 2·hit_dist/dt = **9.0 m/s** (lower for off-axis grazes).
- Real lunge tip speed reaches **p99 ≈ 22 m/s**; **2.2%** of frames move the tip > one full capture
  diameter (30 cm) in a single step.
- Every REGISTERED hit happened at tip speed **≤ ~5 m/s** — the detector was BLIND to fast committed
  thrusts and only "saw" slow lingering contact. This is the root cause of the blade-slap / slow-slug
  reward-hacking we kept patching downstream (thrust-only `tip_lead_margin`, etc.).

**Fix — `hit_swept` (single config bool; default False, scripts now set True):** the distance gate is
also evaluated against the tip's SWEPT PATH over the last control step (point-to-segment,
`prev_tip → cur_tip`), reset-safe (falls back to the instantaneous tip on any non-consecutive frame,
so a segment never spans an episode reset). A thrust is required — tip moved > `swept_min_disp`
(0.02 m) roughly along the blade axis (`align > swept_align_min` = 0.5) — so a broadside swing whose
tip grazes past does NOT score, and a STILL sword near the body has ~zero tip motion so it stays
silent (no phantom hits). The swept branch is geometric (no >50 N gate), so it also closes the
contact-force leak for committed thrusts. Control rate is untouched → PULSE/drills unaffected.

**Verified (same measurement, `hit_swept` False→True):** committed thrusts that reach a target and
register a hit: **2.3% → 55.2%**; total registered hit-frames **+112%**.

**Implication:** every scoring-dependent result before this (strategy scoring; the blade-slap→thrust
saga; dodge "safety", since the opponent's fast lunges also tunneled) is confounded and should be
re-evaluated with `hit_swept=True`. The env-reset-bug fix, passivity fixes, and footwork/spawn-
randomization work are orthogonal and stand.

## v13 — current: pure dodge via gated SLIP (not parry); v11 warm-start; 3000-epoch test

**Motivation:** v12's parry reward made the dodge reach its blade forward (see v12 outcome). Replace
it with a signal that rewards moving the BODY off-line, never the blade forward.

- **`dodge` reward (pure):** `0.2*facing + dodge_evade_w * avoid_r * gate - dodge_imhit_w*im_hit
  - dodge_footback_w*foot_back`. `avoid_r = 1 - exp(-2*threat_dist)` rewards the opponent's tip being
  FAR from your targets (i.e. you slipped the body off-line). **Gated** (`gate = gap <
  dodge_evade_gate=1.5 m`) so it only pays when the opponent is actually in range — fixes the old
  `avoid_r` far-farm (standing far no longer pays) AND, unlike the parry, it rewards moving the body,
  not the blade. Parry term removed (`dodge_parry_*` -> `dodge_evade_w=1.0`, `dodge_evade_gate=1.5`).
  Retreating turns the gate OFF (no reward) and trips the rear-foot penalty, so a slip beats a retreat.
- **Warm-start from `fencing_drills_v11`** (NOT v12): v12 collapsed to forward-lunge, so it's a bad
  base; v11's dodge (duel) is less committed to reaching forward. New dir `fencing_drills_v13`
  seeded from v11 @ 82000.
- **TEST RUN: 3000 epochs only** — just to see if the policy is trending the right way (slip, not
  reach), before committing to a full run.

**Command:** `bash scripts/fencing/train_fencing_drills.sh C
learning.params.config.max_epochs=85000`  (+3000 from epoch 82000).
**Verify:** `bash scripts/fencing/record_dodge_eval.sh` — success direction = blade does NOT extend
forward, body slips off-line, `GOT-HIT` trending down, no rear-foot retreat.

**Note:** if v11's forward-reach inertia is too strong to shed in 3000 epochs, warm-start instead
from a pre-duel checkpoint (v9-era, where the dodge wasn't attacking at all).

**Outcome:** _(fill in after the test run)_

---

## v12: PURE defensive dodge (parry/slip, no retreat; riposte = composition)

**Motivation:** the v11 "dodge" was a malformed riposte — the agent stepped the rear (left) foot
BACK while reaching the arm forward to touch. That's baked into the dueling reward: offense pulls
the tip forward, `-im_hit` is most cheaply satisfied by retreating, and applied *simultaneously*
they produce "back up + reach". A real riposte is sequential (parry, then step in). Fix: split the
roles. Make `dodge` a PURE defensive action; the riposte becomes the STRATEGY composing
`dodge -> lunge` (no new drill, so no obs-size change — and a pure dodge can't score, so it no
longer dominates `lunge` in the strategy's choices).

- **`dodge` reward (`+env.dodge_pure=True`), offense removed:**
  `0.2*facing + dodge_parry_w*parry - dodge_imhit_w*im_hit - dodge_footback_w*foot_back`.
  - **parry** (sparse, `dodge_parry_w=1.5`): +1/frame when the learner's blade (sampled hand/mid/
    tip points) comes within `dodge_parry_dist=0.15 m` of the opponent's blade — an active,
    non-farmable block signal (replaces the old farmable `avoid_r` distance reward).
  - **rear-foot-back penalty** (`dodge_footback_w=0.5`): penalizes the LEFT (rear) foot drifting
    backward from its spawn anchor (in the away-from-opponent direction). The torso may still lean
    back a little and the agent may move forward — but it can't retreat by stepping the rear foot,
    so the defense must be a parry/slip in place. Re-adds a per-agent `_left_foot_anchor_list`.
  - `im_hit` (`dodge_imhit_w=5.0`): got-touched penalty (defense signal).
- **More spawn randomization:** `lateral_spawn_jitter` 0.3->0.5 and new `heading_spawn_jitter=0.3`
  (yaw) so lunges arrive from more varied lines — so the dodges aren't all identical.
- **New dir `fencing_drills_v12`**, seeded from `fencing_drills_v11/*.pth` (v11 at epoch 82000,
  FROZEN). Phase C, warm-start.

**Command:** `bash scripts/fencing/train_fencing_drills.sh C
learning.params.config.max_epochs=88000`  (+6000 from epoch 82000).
**Verify:** `bash scripts/fencing/record_dodge_eval.sh` — success = defends WITHOUT stepping the
rear foot back (parry/slip, ideally blade-on-blade), varied across the randomized spawns, and NOT
reaching-while-retreating. (Riposte quality is then the strategy's job, tested later.)

**Watch:** (1) parry-farming — holding blades together to farm `parry_r` (gate on the opponent
lunging if seen); (2) pure-sparse learnability — if it won't learn from parry+im_hit alone, add a
*gated* "keep opp tip off my targets when close" term (not the old far-farm). Warm-start should carry it.

**Outcome:** FAILED — both fencers lunge forward. The offense removal + learner-hit-termination
removal were correct, but the **parry reward backfired**: rewarding "your blade near the opponent's
blade" (proximity) incentivizes extending your blade FORWARD to meet the incoming (lunging) blade,
and with the rear-foot-back penalty blocking retreat, forward is the only way to close that gap. So
the dodge reaches its sword out to "parry" — visually a lunge. Proximity is the wrong parry signal
(a real parry deflects sideways, not a forward poke). Fixed in v13.

---

## v11: dodge robustness — lateral spawns + randomized duel target (from v10)

**Motivation:** the dodge-eval diagnostic confirmed the v10 dodge is *one-directional* — a
consistent backward retreat to the same side, and weak against the LOW lunge. The retreat itself
is fine (fencing is linear; breaking distance is the textbook defense, so we do NOT penalize it or
force sideways dodging). The problem is it's overfit to one exact centerline, head-high lunge. v11
makes the defense generalize.

- **Lateral spawn randomization** (`+env.lateral_spawn_jitter=0.3`, base-env change): each fencer
  spawns with a per-env sideways x-offset, so the incoming lunge arrives off the centerline / at a
  varied angle (up to ~15-20 deg). The retreat/slip must then work from varied geometry instead of
  the identical head-shot. Gated by the config (default 0 = old centerline spawn).
- **Randomized learner duel target** (`_duel_target`, per env): the dueling-dodge offense is now
  `where(duel_target, lunge_reward(groin), lunge_reward(upper))` instead of always upper — so the
  counter isn't one canned high thrust, and (with the opponent already lunging up/low 50/50) both
  engage-high and engage-low get trained. Fixes "no defense against lunge lower."
- **New dir `fencing_drills_v11`**, seeded from `fencing_drills_v10/*.pth` (v10 at epoch 76000,
  left FROZEN). Phase C (dodge-focused), warm-start.

**Command:** `bash scripts/fencing/train_fencing_drills.sh C
learning.params.config.max_epochs=82000`  (+6000 from the copied epoch-76000 checkpoint).
**Verify:** `bash scripts/fencing/record_dodge_eval.sh` — want the defense to hold against BOTH
upper and groin lunges across the randomized spawns (not a fixed one-sided retreat that only beats
the head-shot).

**Known, NOT fixed here (documented):** the lunge target shift — the *reward* targets the nearest
of a body set while the *hit* uses the full torso column, so the upper lunge converges on the HEAD
(nearest along the rising arc) and the low lunge scores on the TORSO (the pelvis is too low to
reach). Emergent + a reward-target/hit-target mismatch, not a bug; narrow the target sets if a
foil-style chest target is wanted later.

**Outcome:** _(fill in after training)_

---

## v10: DUELING dodge (dodge + lunge in conjunction, warm-started from v9)

**Motivation:** dodge was the weakest drill — in isolation it's a one-sided, sparse reactive
task and the old reward (`0.6*avoid_r + 0.4*facing - im_hit`) let the agent farm `avoid_r` by
just standing far. Fix: make the dodge drill a real EXCHANGE where the learner both attacks and
defends, so the dodge is learned in context.

- **Reward (dodge drill, `+env.dodge_duel=True`):** `r_dodge = lunge_reward(upper_targets)
  - dodge_imhit_w * im_hit`. Dense **offense** = the existing lunge reward (keeps it committing
  to a real thrust), **sparse defense** = a per-frame "got touched" penalty (`dodge_imhit_w=5.0`).
  The dodge EMERGES from avoiding the opponent's touch while attacking — no farmable distance
  reward (the old `avoid_r`/`facing` are dropped for the duel). Matches real fencing: you read the
  opponent's whole-body commitment (in the obs), not the sword tip.
- **Opponent lunges** (option A): `_resample_drills` already sets the dodge opponent to lunge, so
  there's a competent incoming threat from step 0 (v9's lunge is good; warm-started).
- **Episode length 70** (`strike_episode_length` 90->70). VERIFIED: an isolated lunge lands at
  ~episode_step 44 (median; range 41-61, measured from a lunge-only recording). 70 is long enough
  for the incoming lunge to land + a counter, short enough that stalling/fleeing can't win (with
  the OOB penalty kept). The episode also ends on a touch by EITHER fencer (a point ends it).
- **Spawn-gap jitter** `dodge_spawn_jitter=0.2` (+/- 0.2 m) so the duel can't memorize one fixed
  timing/exchange.
- **New dir `fencing_drills_v10`**, seeded from `fencing_drills_v9/*.pth` (v9 at epoch 70000, left
  FROZEN). Phase C (dodge-focused) so the duel is heavily sampled; lunges kept for the opponent's
  threat + retention.

**Command:** `bash scripts/fencing/train_fencing_drills.sh C
learning.params.config.max_epochs=76000`  (resumes from the copied epoch-70000 checkpoint, +6000).
**Record:** `bash scripts/fencing/record_fencing_drills.sh`.

**Reward note (open fork):** offense is DENSE (lunge reward), defense is SPARSE (-im_hit). Dense
offense is deliberate — a fully-sparse duel (+hit - got_hit) risks the passive standoff that sank
the sparse strategy runs. To try fully-sparse instead, drop the lunge offense and reward only the
sparse hit events.

**Watch:** does a dodge motion actually emerge (agent evades the incoming lunge while landing its
own), or does it just trade hits recklessly (raise `dodge_imhit_w`) / turtle and never attack
(lower it)? Guard retention of the other drills.

**Outcome:** _(fill in after training)_

---

## v9: non-sword arm BACK (fencing form fix, warm-started from v8)

**Motivation:** strategy-v7 recordings showed a bad low-level habit — the agents **raise the
non-sword (left) arm forward** and use it to block; the only touches that landed hit that raised
arm, not the torso. In real fencing the free arm stays *behind*. This is a low-level form problem,
so we fix it in the drills rather than the strategy.

- **New experiment dir `fencing_drills_v9`**, seeded by copying all of `fencing_drills_v8/*.pth`
  (v8 trained to epoch 56000). Resumes from 56000. `fencing_drills_v8/` left FROZEN.
- **New reward term `arm_back_pen` (`+env.arm_back_pen=0.5`), applied to EVERY drill.** Penalizes
  the FORWARD-MOST of the non-sword arm chain (`L_Shoulder`, `L_Elbow`, `L_Hand`; sword is on
  `R_Hand`) being forward of the chest toward the opponent:
  `pen = 0.5 · clamp(max_j dot(joint_j−Chest, tar_dir) / 0.3, 0, 1)`. Zero when the free arm is
  at/behind the chest (natural stance), ramps to full when any joint is ≥0.3 m forward (raised into
  the strike zone / blocking). Uses the whole chain (not just the hand) because a hand-only penalty
  was gamed by tucking the hand into the armpit while the elbow juts forward. A real lunge throws
  the rear arm back too, so this reinforces form across all drills.
- Same as v8 otherwise (warm-start; checkpoint/config version, not a code-structure change).

**Command:** `bash scripts/fencing/train_fencing_drills.sh B
learning.params.config.max_epochs=62000`  (phase B = all drills, so the arm form is fixed across
the whole set; resumes from the copied epoch-56000 checkpoint, +6000).

**Watch:** does the free arm actually tuck back in a v9 recording? Guard that the arm penalty
doesn't distort the lunge (the sword arm is R_Hand, unaffected) or make dodge stiff. If the arm
stays raised, raise `arm_back_pen`; if the agent contorts to keep it back, lower it.

**Outcome:** _(fill in after training)_

---

## v8: dodge-focused fine-tune (warm-started from v7)

**Motivation:** dodge never learned under v7 (phase B, dodge at equal weight). Note: this is
NOT related to the strategy-net `win_frame_hit=45` bug — the drills use the *instantaneous*
`sword_hit_list` (single-frame) for the dodge hit/penalty (`humanoid_fencing_drills.py` lines
362, 438), never the 45-frame win accumulation. So dodge's failure is its own problem: it's a
hard reactive skill, `avoid_r ≈ 1` whenever the opponent is far (standing is rewarded most of
the time), and — structurally — the observation does NOT include the opponent's sword tip, so
the learner is partly blind to the incoming blade. v8 attacks the training-time budget half of
that (far more dodge reps); the obs blindness remains a known cap.

- **New experiment dir `fencing_drills_v8`**, seeded by copying all of `fencing_drills_v7/*.pth`
  (v7 trained to epoch 50000). Training resumes from epoch 50000. `fencing_drills_v7/` is left
  FROZEN (it was strategy-v1…v5's pinned low-level).
- **New phase C** (dodge-focused): `drill_probs=[0.4,0.4,0.4,0.6,0.6,2.0,0.4,0.4]` — dodge (idx 5)
  ~40% of samples, lunges kept high so the snapshot opponent stays a real lunging threat,
  basics/lateral low-but-nonzero for retention. Same reward code as v6/v7 (checkpoint/config
  version, not a code version).

**Command:** `bash scripts/fencing/train_fencing_drills.sh C
learning.params.config.max_epochs=56000`  (phase C; resumes from the copied epoch-50000
checkpoint, so max_epochs must exceed 50000 — 56000 = +6000).

**Watch:** dodge is the target, but guard retention — if advance/retreat/stand/step or the
lunges visibly degrade in a v8 recording, raise their `drill_probs` share. Dodge may still cap
low due to the opponent-sword-tip obs gap (a bigger, obs-size-changing fix, deferred).

**Outcome:** _(fill in after training)_

---

## v7: add dodge (warm-started from v6)

**Motivation:** v6 was trained phase A (no dodge) — `strategy-v1` was accidentally run on
it, so it was offense-only. v7 adds dodge WITHOUT touching v6 (which `strategy-v1` depends
on) by warm-starting a new experiment dir from v6's weights and training phase B.

- **New experiment dir `fencing_drills_v7`**, seeded by copying all of
  `fencing_drills_v6/*.pth` into it (v6 trained to ~epoch 40000). Training resumes from
  epoch 40000 and adds dodge (phase B). `fencing_drills_v6/` is left FROZEN as
  `strategy-v1`'s pinned dependency.
- **Same code as v6** (reward/env already support dodge). This is a checkpoint/model
  version, not a code version — reuses the `drills-v6` git tag; only the training config
  (phase B + warm-start) differs. Dodge can now learn against v6's competent lunge.

**Command:** `bash scripts/fencing/train_fencing_drills.sh B
learning.params.config.max_epochs=50000`  (phase B = all 8 drills incl dodge; resumes
from the copied epoch-40000 checkpoint, so max_epochs must exceed 40000).

**Outcome:** _(fill in after training)_

---

## v6: reintegration (full 8-drill set)

**Motivation:** the isolated lunge (v5) proved the motion is achievable. v6 puts the
v5 lunge reward back into the SHARED multi-drill policy to (a) confirm the lunge fixes
hold when the net also serves locomotion, and (b) test the real research question —
do the drills COMPOSE into fencing under the strategy net?

- Same reward code as v5-final (lunge reward: approach/explosive/thrust_align/aim/
  posture/split/hit/time/low_sword, two-phase recovery). No reward changes — only the
  drill distribution differs (full set vs lunge-only).
- New experiment dir `fencing_drills_v6` (v4/v5 checkpoints untouched).
- Phasing: `fresh` (phase A, no dodge) → `B` (add dodge, once lunge is a real threat).
- Per-drill strike settings carried over: `strike_spawn_half_dist=1.0`,
  `strike_episode_length=90`, `lunge_weights={posture:0.30}` (these only affect the
  lunge/dodge envs; locomotion drills use the global 1.5 spawn / 175-step episode).

**Watch:** reward-scale mismatch — the lunge's terminal +5 / two-phase dynamics share a
PPO batch with the smooth ~1/step locomotion drills; if locomotion degrades when lunge
is present, that's the cause (fix: per-drill advantage norm or reward rescale).

**Outcome:** _(fill in after training)_

---

## v5

**Lunge-isolated diagnostic** (separate experiment dir `fencing_lunge_only`, phase `L`,
`drill_probs=[0,0,0,1,1,0,0,0]`). Run to answer: is the lunge a reward problem or a
PULSE action-space limit? Iterations and findings:

- **Posture is reachable in PULSE.** With `+env.lunge_posture_weight=1.0`, the agent
  kept a straight back. => the upright lunge is NOT off-manifold; remaining issues are
  reward-shapeable. (`lunge_posture_weight` is now a config knob, default 0.20.)
- **Explosiveness term added.** Nothing rewarded strike SPEED, so the lunge was a slow
  reach/topple. Added `+0.30·explosive`: fast sword-tip speed toward the target, gated
  by `exp(-1.5·dist)` so it's the committed strike, not a wave from afar. Rebalanced
  lunge: `0.40·approach + 0.30·explosive + 0.15·thrust_align·gate + 0.10·aim +
  lunge_posture_weight·posture + 5.0·hit − 0.20`.
- **Two-phase lunge (recovery).** Observed: the agent reaches with the HAND, not a
  foot-forward lunge, and topples in. Fix: `lunge_two_phase=True` (default) — the
  episode no longer ends on the hit; it latches `_lunge_landed` and switches that env
  to a recovery reward `0.5·still + 0.3·posture + 0.2·facing` (return to balanced
  en-garde). A hand-reach-and-topple cannot recover, so requiring recovery pressures
  the agent into a real lunge stance. Episode ends on `strike_episode_length` timeout
  (use ~90 to fit lunge + recovery) or a fall.

- **Rear-foot pin.** Observed: with `lunge_posture_weight=1.0` it reaches+crouches
  (straight back, but no lunge step) — too close (1.75 m) to need a step, and posture
  at 1.0 over-rewards staying upright. Fixes:
  - Rear (left) foot PENALTY: `−0.30·(1 − exp(−5·foot_drift))`, drift from the foot's
    episode-start anchor. A penalty (not reward) so it can't be farmed by standing;
    it only bites on crouch-shuffle. Plants the back foot => front-foot lunge stance.
    (`L_Ankle`; flip to `R_Ankle` if the agent leads with the left foot.)
  - Training config (vs the `=1.0` diagnostic): `strike_spawn_half_dist=1.0` (2.0 m,
    so a stationary reach can't connect — must step) and `lunge_posture_weight=0.30`
    (upright still pays but doesn't dominate the time penalty / become a stand-farm).

- **Low-sword penalty.** With the foot pin + 2 m spawn, the agent learned to plant the
  sword as a "third leg" support strut to lean in. Penalty `−0.40·clamp((0.5 − tip_z)/0.5)`
  — bites only when the tip drops below 0.5 m (a ground-prop; pelvis target is ~0.9 m so
  a real groin thrust is unaffected). A penalty, so no new farm.
- **Foot SPLIT (replaces the rear-pin + front-forward pair).** The agent was leading with
  the LEFT foot (backwards for a right-arm lunge). Replaced both foot terms with one:
  `split·clamp((right_foot − left_foot)·tar_dir / 0.7, −1, 1)` — positive when the right
  foot is ahead (correct stance), negative when the left is. Net simplification: removed
  `_left_foot_anchor_list` + `_prev_foot_pos_list` tracking. **Result: a real lunge motion.**
- **Config consolidation.** All lunge reward weights now live in one dict
  `DEFAULT_LUNGE_WEIGHTS` (approach/explosive/thrust_align/aim/posture/split/hit/time/
  low_sword). Override a subset from the CLI: `+env.lunge_weights="{posture:0.3,split:0.5}"`.
  Replaces the scattered `lunge_posture_weight` / `lunge_split_weight` flags. The whole
  weight set is logged to W&B config as one object.

**Training command (post-consolidation):** `bash scripts/fencing/train_fencing_drills.sh L
learning.params.config.max_epochs=<cur+10000> +env.strike_spawn_half_dist=1.0
+env.strike_episode_length=90 +env.lunge_weights="{posture:0.30}"`

**Reproducibility:** set `+env.lunge_two_phase=False` to recover the v4-and-earlier
behavior (lunge episode ends immediately on the hit). The flag is logged in W&B config.

**Training command:** `bash scripts/fencing/train_fencing_drills.sh L
learning.params.config.max_epochs=<cur+10000> +env.strike_spawn_half_dist=1.0
+env.strike_episode_length=90 +env.lunge_posture_weight=0.30`

**Outcome:** _(fill in after training)_

---

## v4

**Motivation:** v3 collapsed to standing for all drills; the lunge walked-and-hovered
instead of thrusting.

**Reward Changes**
- Removed `head_stab` from locomotion drills (advance/retreat/step_left/step_right).
  It made standing a local optimum (a small step loses more head-stability than it
  gains in velocity). Now `0.70·velocity + 0.30·facing`. `stand` keeps `head_stab`.
  *→ fixes the standing collapse.*
- Lunge approach is now POTENTIAL-BASED shaping `Φ(s')−Φ(s)`, `Φ=exp(−0.7·dist)`
  (tip 0.7 + front-foot 0.3), replacing absolute `exp(−dist)`. Telescopes, so
  hovering near the target earns ~0. *→ fixes walk-and-hover.*
- Lunge hit is a large TERMINAL bonus `1.0 + clamp(force/300)` (1.0–2.0) at weight
  1.0, up from `0.5 + 0.5·force` at weight 0.4. Landing the strike now dominates.
- Sword "thrust line" captured at step `sword_ref_step=15` instead of at reset
  (agents spawn with the sword pointing at the ground).
- Small upright-POSTURE bonus (0.15) on every drill: `clamp((chest-pelvis).z, 0, 1)`
  = 1 when the spine is vertical, dropping as the torso folds forward. Fixes the
  bent-over torso when retreating / lunging (was toppling backward).
- Lunge AIM term (0.10), active only for the first `sword_ref_step` steps: rewards
  pointing the blade at the nearest target point, so the thrust line captured at
  step 15 is on-target. Hands off to `thrust_align_r` after step 15.
- Anti-farm rebalance of the lunge (the agent was standing and posing — pointing
  the blade at the low groin target and holding it — because dense per-step rewards
  accumulated over the episode beat the one-time hit, and hitting ends the episode):
  - lunge = `0.50·approach + 0.20·thrust_align·close_gate + 0.10·aim + 5.0·hit`.
  - removed `facing` from the lunge; removed `posture` from the lunges (it was an
    always-positive standing payout).
  - `thrust_align` is GATED to pay only while closing (`approach_r > 0`).
  - hit weight raised 1.0 → 5.0 so the strike dominates.
  - Net effect: standing earns ~0 (not negative — no suicide incentive), closing +
    hitting earns ~10. Only striking is profitable.
- Walk-and-drag fix (at 4k epochs the net defaulted to "walk forward + drag the
  sword" for every drill except stand):
  - Lunge approach is now TIP-ONLY (removed `foot_prog`). The foot term let the
    lunge farm approach by walking the foot toward the opponent with the blade
    dragging — never using the sword — which (together with advance) made
    "walk forward" the net's default. Now approach is earned only by bringing the
    sword TIP to the (raised) target, so the blade must be lifted and aimed.
  - Removed `facing` from step_left/step_right: rewarding facing while stepping
    laterally is the definition of orbiting. Pure lateral velocity only.
- Lunge MOTION quality (it landed hits but by hunching the back + slow creep, not a
  lunge): added `+0.20·posture` (upright spine — penalizes folding over to reach)
  and a `-0.20` per-step time cost (rewards hitting FAST = explosive). They cancel
  for an upright stand (~0, no farm/suicide) but a fast upright lunge scores far
  above a slow hunch.
- Sidestep still spiralled inward: gated the lateral reward by
  `exp(-3·speed_toward²)` so any forward/backward drift kills it → straight-line
  sidestep instead of walking forward around the opponent.

**Env / episode**
- `strike_spawn_half_dist=0.875` → strike drills spawn **1.75 m apart** (was 2.5 m).
- `strike_episode_length=50` → lunge/dodge time out fast (forces a lunge, not a walk-in).
- Global `episode_length=175` (was 200).

**Training:** fresh (no warm-start), for clean attribution of the redefined reward.

**Outcome:** 

---

## v3

8-drill net (added `step_left`, `step_right`), trained fresh.

**Outcome:** collapsed to standing for ALL drills (head_stab standing-trap); lunge
walked forward and hovered the tip just outside hit range to farm the absolute
approach reward without triggering the hit-termination.

---

## v2

6→8 drill net via warm-start surgery (`expand_drills_checkpoint.py`) from v1.

**Outcome:** lunge waved the sword in place (farmed the old velocity-thrust term from
distance); reward-component logging fixes; dodge didn't move (non-threatening
opponent + head_stab penalizing evasion).

---

## v1

First drills net: 6 drills (advance, retreat, stand, lunge_upper, lunge_groin, dodge).
Phase A (drills 0–4 vs frozen opponent) → Phase B (+dodge vs lunging opponent).

**Outcome:** locomotion drills worked; lunge "just walked forward" (old reward
rewarded body velocity toward opponent).

### v31 follow-up probes (2026-11-18)

- **Fixed-distance sweep** (v31 low-level, deterministic, frozen v24 stand, ±0.15 m jitter, ~2000 first exchanges each): first-exchange lunge hit rate 67% @ 1.6 m, 32% @ 1.8 m, 17% @ 2.0 m, 14% @ 2.2 m; no falls. The v31 lunge reaches ~1.7 m. **Decision for v32: fixed distance 1.8 m (±0.15), no distance curriculum.**
- **Touches during stand segments** in the chain recording are not a bug and earn no reward (the im_hit penalty is only in the dodge reward): 70–90% come from the ex-lunger, median 6–7 steps into the stand. Its arm stays extended and its blade rests on the opponent (same cause as the post-lunge recovery finding: split parks at ~0.53 m, hand stays ~0.7 m forward of the pelvis for 15–20 steps, back to guard only at ~40 steps).

## v32 — rehearsal + trained, KL-anchored stand + fixed 1.8 m (2026-11-23, run qjg0llt6, 156000 → 162000, v30 warm start)

- 30% of episodes are single isolated drills (`chain_single_p`; ~20% of experience, they are shorter); stand trained again with a KL anchor to v24's stand on stand samples (`stand_anchor_checkpoint`, `stand_anchor_w=1.0`, in `amp_self_play_agent._stand_anchor_loss`); exchange distance fixed at 1.8 m ±0.15.
- **Stand held:** KL to v24 0.74 → 0.07, stand reward 0.86 (= v31), falls in stand 0.5%. Advance/retreat/dodge rewards up.
- **Lunge collapsed against the dodger:** first-exchange hit rate 54% → 10%. Probe (fixed 1.8 m, ~2000 exchanges): the dodger backs off 0.33 m median (0.42 m on misses; v31 0.19 m), sideways only ~0.1 m, gap opens 1.99 → 2.22 m; hit rate 11% vs v31 31%. User: chain eval decent, but the dodge is a back-shuffle; wants a sharp backward step or upper-body evasion (not a sidestep).
- Side findings: exchanges start at ~2.0 m although bouts spawn at 1.8 m (gap drifts in the lead-in stand). Retreat-gait probe: retreat is only slightly less even than advance (speed CV 0.21 vs 0.15, no stalls), so the "choppy" look is not in speed/cadence/bob.

## v33 — delayed dodger curriculum (2026-11-24, run 8dmsaidw, from 162000, v32 warm start)

- In every lunge-vs-dodge exchange (chains and rehearsal) the dodger holds en garde (stand drill/reward) for d steps, then dodges; d per exchange = stochastic rounding of `dodge_delay`.
- Probe on v32 (hit rate vs delay): 0 → 11%, 3 → 21%, 6 → 43%, 9 → 66%, 12 → 75%, 15 → 80%. So d starts at 6 and moves 0.05 per epoch toward a 40% first-exchange hit rate (lunge hitting more → earlier dodge), bounds [0, 15]; logged as `curriculum/dodge_delay`.
- Env check: 0 violations (no dodge before the hold ends, held fencers always on stand, released exactly at the hold) in chains and rehearsal. No retreat budget (shelved).

### v33 results (2026-11-25, 162000 → 168000)

- Curriculum held the first-exchange lunge hit rate at 40% throughout; the dodger delay settled at ~4.9 steps (from 6). Stand stayed anchored (KL 0.07); falls in stand 1.0–1.6%.
- **Cross-play at a true 1.8 m** (single lunge-vs-dodge exchanges, en-garde lead-in, no spawn jitter, ~1620 exchanges per pairing; `crossplay.py`). Lunge hit rate:

| Lunger vs dodger | No delay | 4.9-step delay |
|---|---|---|
| v32 vs v32 | 2.0% | 70.1% |
| v32 vs v33 | 4.3% | 64.1% |
| v33 vs v32 | 10.3% | 94.4% |
| v33 vs v33 | 14.2% | 88.1% |

  - Same dodger, different lunge: v33's lunge hits +8–10 points with no delay and +24 with the delay. The lunge improved.
  - Same lunge, different dodger: v33's dodger concedes ~6 points fewer with the delay, 2–4 more without it. It adapted to the delayed start only.
  - Neither is a real dodge: with no delay the dodger runs back ~0.9 m over the exchange; with the 4.9-step delay at a true 1.8 m it has almost no chance (the lunge lands ~10 steps after it starts).
- **Gap drift:** in chains the gap drifts from the 1.8 m spawn to ~1.95–2.2 m during the en-garde stand before an exchange. In the v33 chain probe, hits started at 1.80 m and misses at 2.19 m (the lunge reaches ~1.7 m), so many misses are out of range, the dodger is paid the survive bonus anyway, and the delay curriculum was tuned against those drifted gaps.
- Dodge sharpness (chain probe, delay 4.9): peak backward speed ~0.6 m/s for both v32 and v33, head lean ~0–2 cm. No sharper dodge.

### Who drifts (probe, 2026-12-07)
Chain mode only (`chain_single_p=0`), true 1.8 m spawn, 256 envs × 1500 steps. Probe: `whodrifts.py` (scratchpad).
"Backs" means moving away from the opponent along the line between the fencers.
- **The lead-in stand (first stand of a bout) doesn't drift.** v33: gap 1.84 → 1.83 m. v32: the same.
- **Stands between exchanges carry on the previous segment's motion, whatever comes next.**
  - After a lunge/dodge exchange, the dodger keeps backing off (+0.31 to +0.46 m) and the ex-lunger keeps moving forward (−0.17 to −0.27 m).
  - The next segment (AR/DL/LD/LL/RA) doesn't change this.
  - So there is no sign of the stand anticipating its next role. Movement only looked tied to the upcoming role because templates alternate LD and DL.
- **Gap change per segment (v33, mean):**

  | Segment | Gap change |
  |---|---|
  | advance/retreat footwork | +0.14 m (the retreater outpaces the advancer) |
  | lunge/dodge exchange | +0.07 m |
  | stand | +0.05 m (≈0 for lead-ins, ≈+0.1 between exchanges) |

- **Conclusion:** drift builds up a little in every segment type, and nothing pulls the fencers back together. Nothing rewards closing distance.
- **v32 vs v33:** v32 shows the same pattern with a smaller stand carry-over, but mid-stand gaps already start at about 2.2 m.

### Lunge reach (probe, 2026-12-07): correction
- **Setup:** v33 lunge against a fencer fed the STAND drill (it doesn't dodge). Spawn gaps 1.4–2.6 m, ~6000 lunges. Probe: `reach.py` (scratchpad).

  | Gap at lunge start | Hit rate |
  |---|---|
  | 1.5–2.2 m | 99–100% |
  | 2.2–2.3 m | 90% |
  | 2.3–2.4 m | 48% |
  | 2.4 m and up | ≈0% |

- **The lunge reaches about 2.3 m root-to-root, not ~1.7 m** as stated in the v33 results above. That 1.7 m figure was wrong.
- So the drifted exchange gaps (2.0–2.2 m) were still within reach of a fencer who just stands. Lunges at those gaps missed because the dodger backed off, not because they started out of range.
- Drift still helps the dodger, since it shrinks the spare reach it has to escape (0.5 m at 1.8 m vs ~0.1 m at 2.2 m). But "many misses were out of range regardless" was wrong.
- **Fall check** (`reach2.py`, ~6500 lunges): the ~2.3 m reach is not a fall forward.
  - **No falls:** 0% at every gap. Over the lunge and the next 30 steps, the head never drops below ~1.14 m (it's 1.47 m standing).
  - **Long hits are real lunges:** at 2.2–2.4 m the head drops ~0.28 m (bent front knee), the root travels 0.35–0.43 m by the hit, and the front foot has landed before most hits (42–94%).
  - **Short hits are just an arm extension:** at ≤1.9 m the hit lands with no root travel.
  - **Caveat:** hits count within `hit_dist=0.15` m of a target body, which may add up to ~0.15 m to the measured reach.

### Reference dodge: chain_eval_v33, bout 1, first exchange (orange dodges), measured 2026-12-07
Replayed with the recorder's exact args (`trace_bout1b.py`, scratchpad). Frames match the original through this exchange; the later DL exchange diverges slightly.
- **Timeline:** the lunge starts at step 39 and the dodger is released at step 42.
- **Hips first (corrected):** steps 43–47, the hips pull back ~9 cm while the head stays put and drops ~5 cm. The torso tips forward; this is not an upper-body lean-back. (First written as "head leans back 10 cm": sign error.)
- **Crossover step back:** the front (right) foot steps back 0.47 m and ends behind the back foot (steps 47–52). Then the back foot steps back 0.65 m (steps 55–60), restoring the stance.
- **Fast:** peak backward speed 1.2–1.4 m/s. Typical v33 dodge p50 is 0.74 m/s (delay 4.9).
- **Distance:** 0.50 m back during the exchange; the gap goes 1.89 → 2.15 m and is still in counter range (~2.3 m). It then keeps going in the following stand (+0.36 m, total 0.86 m) to a 2.46 m gap, out of counter range.
- **Lunger:** a short lunge, root forward only 0.26 m, no touch.

### How often v33 dodges like the reference (probe `dodgefreq.py`, 2026-12-07)
Chains, 1.8 m spawn, ~4400 dodge exchanges per setting.
- **Reference-like** means: survived, crossover step, peak speed ≥ 1.0 m/s, 0.30–0.65 m back during the exchange.
  - 20% of dodges at delay 4.9, 16% at no delay. 93–95% of them are hips-first, so this is a common v33 dodge, not a one-off.
- **Counter range** (gap ≤ 2.3 m):

  | Dodges | When | Delay 4.9 | No delay |
  |---|---|---|---|
  | Survived | at exchange end | 71% | 52% |
  | Survived | 25 steps later | 50% | 35% |
  | Reference-like | at exchange end | 74% | 56% |
  | Reference-like | 25 steps later | 26% | 35% |

  An immediate counter fits most good dodges; one after the stand mostly doesn't.
- **Against shorter lunges, reference-like dodges are more common.** Lunger root travel 0.2–0.3 m: 37–42%; 0.4–0.6 m: 12–22%. This is confounded, because early touches cut the exchange (and the lunger's travel) short.
- **Crossover (user, 2026-12-07):** a front-to-back crossover isn't wanted; it would undermine the footwork. The good clip was mostly a left/right crossover. Don't reward it and don't penalize it, and keep it out of the reference criteria.

### Weaker-muscle lunger sweep (probe `weak_sweep.py`, 2026-12-07)
- **Setup:** v33 lunger vs a fencer fed STAND; ~3000 lunges per strength, gaps 1.6–2.5 m.
- **Strength b:** PD stiffness × b, damping × √b. The effort limit is effectively infinite (3.4e38), so stiffness is the real knob. Applied at runtime with `set_actor_dof_properties`; read back and confirmed.

| b | hit 1.6–1.9 | 1.9–2.1 | 2.1–2.3 | 2.3–2.5 | peak fwd speed | steps to hit | fell in lunge |
|---|---|---|---|---|---|---|---|
| 1.0 | 99.9 | 99.7 | 95.1 | 23.9 | 1.23 m/s | 15 | 0% |
| 0.9 | 100 | 99.7 | 96.7 | 30.8 | 1.24 | 16 | 0% |
| 0.8 | 99.8 | 99.5 | 93.3 | 30.8 | 1.23 | 16 | 0% |
| 0.7 | 100 | 98.7 | 84.1 | 24.1 | 1.16 | 16 | 0% |
| 0.6 | 99.3 | 96.7 | 54.0 | 8.2 | 1.04 | 15 | 0% |
| 0.5 | 84.2 | 89.4 | 34.7 | 0.8 | 0.98 | 15 | 0.4% |

- **Reading:** above b = 0.7 nothing much changes. At 0.6–0.5 the reach shrinks (~2.3 → ~2.1 m) and peak speed drops ~20%, but timing (~15 steps to hit) stays the same. No stand falls at any b.

### Weaker-muscle lunger vs the real v33 dodger (probe `weak_dodger.py`, 2026-12-07)
- **Setup:** single exchanges, 1.8 m ± 0.15, delay 0, ~3000 per strength.

| b | lunger touches | dodger back | dodger peak speed | gap at end (≤ 2.3 m) | lunger fell |
|---|---|---|---|---|---|
| 1.0 | 29.4% | 0.91 m | 1.51 m/s | 2.30 (50%) | 0% |
| 0.8 | 27.8% | 0.90 | 1.50 | 2.28 (57%) | 0% |
| 0.7 | 31.5% | 0.90 | 1.49 | 2.24 (71%) | 0% |
| 0.6 | 38.1% | 0.90 | 1.50 | 2.18 (84%) | 0% |
| 0.5 | 32.6% | 0.87 | 1.46 | 2.18 (85%) | 0.2% |
| 0.4 | 22.4% | 0.81 | 1.30 | 2.12 (86%) | 13.3% |

- **Reading:** the frozen v33 dodger runs back ~0.9 m whatever the lunge strength. Its dodge doesn't react to how strong the lunge is.
- A weaker lunge doesn't lower the touch rate. At 0.6 it's higher; unexplained.
- b = 0.4 makes the lunger fall 13% of the time, so the usable floor is ~0.5.
- The clean effect of weakening is a shorter reach (~0.2 m), so a smaller retreat would be enough. That's the only lever a weak-lunger curriculum gives.
- Single-exchange dodges here are the 0.9 m run-back; none is reference-like. Reference-like dodges show up in chains (`dodgefreq.py`).
- **Clips:** `output/renderings/drills/weak_lunger_v33_b{100,70,50}.mp4`. Same seed; 4 bouts vs a standing fencer, then 4 vs the dodger.
- **Probes and logs are now kept in `scripts/fencing/probes/`** (README there).

## v34 — counter-hit (riposte) reward (2026-12-08, from 168000, v33 warm start, +6000 epochs)

- User's retreat-budget idea: running away only pays if the dodger can still counter. In chains, a survived dodge is followed at once by the dodger's riposte (inserted into the chain, or the next segment already is that counter-lunge). No delayed dodger in ripostes; a dodged riposte doesn't trigger another.
- A riposte that touches pays the riposting fencer `counter_hit_bonus=15` on top of the normal lunge reward. Survive bonus 20 → 5 (5 + 15 = the old 20 when the counter lands). Got-hit penalty unchanged (-20).
- Everything else as v33, including the delay curriculum (starts at v33's final 4.9). `CHAIN_MAX_SEGS` 8 → 12 so inserted ripostes don't push template D's last segment off.
- Caveat: rehearsal (single-drill) dodge episodes have no riposte, so they still pay surviving alone (now 5).
- Env check (`probes/v34_check.py`, v33 policy, 512 envs × 600 steps): every survived non-riposte dodge was followed by the riposte unless the bout ended that step (0 other cases); 0 held dodgers in ripostes; 0 re-ripostes; bonus paid exactly on riposte touches (73/73). At the start (v33 policy) only ~9–10% of ripostes touch.
- New W&B: `chain/riposte_hit_rate`, `chain/riposte_hits_per_dodge`, `chain/riposte_opp_hit_rate`, `chain/riposte_n`, `chain/survived_dodges`.

### v34 results (2026-12-08, run gdq3xq9u, 168000 → 174000; W&B first vs last 10%)

| | start | end | v33 end |
|---|---|---|---|
| Learner riposte touches | 17% | 34% | – |
| Riposte touches per survived dodge | 9% | 21% | – |
| Opponent (snapshot) riposte touches vs learner | 10% | 35% | – |
| Dodger delay (curriculum, holds lunge hits at 40%) | 5.2 | 2.7 | 5.1 |
| Gap drift per footwork segment | +0.13 | +0.14 | +0.12 |
| Stand KL to v24 | 0.072 | 0.074 | 0.068 |
| Falls (stand / exchange) | 0.4% / 0.3% | 0.6% / 0.6% | 1.2% / 0.4% |

- The delay fell by about half while lunges still hit 40%, so the dodger survives with less head start. Drift unchanged. Training metrics only; no true-1.8 m cross-play or video yet.

### v34 cross-play at a true 1.8 m (2026-12-08, `probes/crossplay.py` with `CROSS=v33,v34`)

Single lunge-vs-dodge exchanges, en-garde lead-in, spawn 1.8 m ±0.15, ~3800 exchanges per cell. "In range" = gap at exchange end ≤ 2.3 m (lunge reach), i.e. the dodger could still counter.

| Lunger vs dodger | Delay | Lunge hits | Dodger back (p50) | End gap (p50) | In range |
|---|---|---|---|---|---|
| v33 vs v33 | 0 | 30.2% | 0.91 m | 2.30 m | 50.5% |
| v33 vs v34 | 0 | 64.8% | 0.53 m | 1.92 m | 100.0% |
| v34 vs v33 | 0 | 34.7% | 0.89 m | 2.44 m | 28.0% |
| v34 vs v34 | 0 | 54.2% | 0.52 m | 2.07 m | 98.9% |
| v33 vs v33 | 2.7 | 56.0% | 0.84 m | 2.22 m | 74.6% |
| v33 vs v34 | 2.7 | 77.5% | 0.51 m | 1.91 m | 100.0% |
| v34 vs v33 | 2.7 | 59.5% | 0.82 m | 2.28 m | 51.7% |
| v34 vs v34 | 2.7 | 74.1% | 0.49 m | 1.97 m | 99.6% |
| v33 vs v33 | 4.9 | 76.8% | 0.76 m | 2.14 m | 91.3% |
| v33 vs v34 | 4.9 | 89.4% | 0.47 m | 1.88 m | 100.0% |
| v34 vs v33 | 4.9 | 75.2% | 0.74 m | 2.18 m | 69.3% |
| v34 vs v34 | 4.9 | 88.0% | 0.46 m | 1.92 m | 99.9% |

- The v34 dodger stopped running: it backs off ~0.5 m (v33 ~0.9 m) and always ends in counter range. But at a true 1.8 m it gets hit about twice as often (no delay: 65% vs 30% against the v33 lunge). It traded the escape for staying close, not for a better evasion.
- In training the same delay (2.7) held lunge hits at 40%, versus 74% here. The difference is the gap drift (training exchanges start at ~2.0–2.2 m), so the 40% was measured at drifted gaps again.
- The v34 lunge is about the same as v33's (+3–4 points vs the v33 dodger at 0 and 2.7 delay, -1.6 at 4.9).
- Clip: `output/renderings/drills/chain_eval_v34.mp4` (delay 2.7, riposte rule on, segment label shows RIPOSTE; bout list in `probes/logs/chain_eval_v34.log`).

### Foot shuffle probe (2026-12-08, `probes/foot_jitter.py`)

User: the feet "vibrate and move", as if trying to slide but can't (shuffling). Advance/retreat look fine to them. Chains with the v34 recipe (600 envs × 900 steps, 30 Hz); env j uses v24 / v33 / v34 for both fencers. Per foot, both fencers. Slip = an ankle/toe body moving while that body touches the ground (> 25 N) at both ends of the step (heel/toe roll doesn't count). Micro-hop = air phase that never lifts ≥ 2 cm. Stand-exch = stand inside an exchange (post-lunge recovery, held dodger).

| Policy | Drill | Foot speed | Slip share | Micro-hop share | Real steps/s | Micro-hops/s | Contact flicker/s | Reversals/s |
|---|---|---|---|---|---|---|---|---|
| v24 | advance | 0.87 m/s | 17% | 18% | 1.33 | 0.98 | 4.7 | 0.5 |
| v33 | advance | 0.66 | 27% | 22% | 0.90 | 1.11 | 4.0 | 0.9 |
| v34 | advance | 0.64 | 27% | 21% | 0.98 | 1.13 | 4.3 | 0.8 |
| v24 | retreat | 1.00 | 23% | 12% | 1.39 | 0.82 | 4.6 | 0.8 |
| v33 | retreat | 0.87 | 31% | 15% | 0.77 | 0.85 | 3.3 | 0.6 |
| v34 | retreat | 0.72 | 33% | 19% | 0.69 | 0.88 | 3.2 | 0.3 |
| v24 | stand | 0.28 | 32% | 25% | 0.44 | 0.57 | 1.9 | 0.4 |
| v33 | stand | 0.27 | 37% | 22% | 0.42 | 0.50 | 1.7 | 0.3 |
| v34 | stand | 0.26 | 37% | 23% | 0.53 | 0.55 | 2.0 | 0.4 |
| v24 | lunge (upper) | 0.73 | 14% | 3% | 0.95 | 0.30 | 3.0 | 0.8 |
| v33 | lunge (upper) | 0.74 | 14% | 2% | 0.97 | 0.25 | 2.7 | 0.7 |
| v34 | lunge (upper) | 0.71 | 13% | 3% | 0.93 | 0.28 | 2.9 | 1.2 |
| v24 | dodge | 0.42 | 32% | 9% | 0.70 | 0.53 | 2.6 | 0.5 |
| v33 | dodge | 0.66 | 31% | 12% | 0.66 | 0.86 | 3.2 | 0.7 |
| v34 | dodge | 0.51 | 30% | 10% | 1.07 | 0.61 | 3.6 | 0.7 |
| v24 | stand-exch | 0.28 | 27% | 19% | 0.53 | 0.52 | 1.9 | 0.3 |
| v33 | stand-exch | 0.18 | 38% | 16% | 0.29 | 0.38 | 1.2 | 0.3 |
| v34 | stand-exch | 0.19 | 35% | 14% | 0.46 | 0.43 | 1.7 | 0.4 |

(lunge_groin ≈ lunge_upper. Full log: `probes/logs/foot_jitter.log`.)

- Shuffling is real and measurable. In stand, roughly 60% of foot motion is shuffle (37% slip + 23% micro-hops), and the feet still move 0.26 m/s while "standing". In dodges it's ~40%, in footwork ~45–50% (v33/v34), and in lunges only ~16%.
- It's mostly scooting, not vibrating in place: back-and-forth reversals are low (0.3–0.9 per second); the foot slides or makes tiny hops in one direction.
- It's old: v24 already had it in stand and dodge. Footwork got more slippy from v24 to v33 (advance slip 17% → 27%).
- No term in any drill's reward cares about how the feet move, only root speed, stance, sword and facing.
- v34's dodge takes more real steps than v33's (1.07 vs 0.66 per second) at the same slip share.
- A first pass measured slip at the ankle–toe midpoint (heel/toe roll counted as slip) and inflated the shares to ~45–55%; superseded by the table above.

## v35 — anti-shuffle (2026-12-08, from 174000, v34 warm start, +6000 epochs)

- User: "planted should only count if it's not moving". The stand's en-garde `planted` term (weight 0.20) used to pay for ground contact alone, so a foot scooting along the floor kept full credit while a real step lost it. Now each foot's credit = contact (> 50 N) × exp(-(slip / 0.1 m/s)²), slip = fastest horizontal speed of that foot's ankle/toe bodies touching the ground (> 25 N) (`planted_slip_v=0.1`). Applies wherever the stand reward does (lead-ins, S segments, post-lunge recovery, held dodger).
- Dodge: per-step cost 0.2 × mean over feet of clamp(slip / 0.3 m/s, 0, 1) (`dodge_slip_w=0.2`); about 2 per exchange of continuous scooting vs +5 survive / -20 hit.
- Everything else as v34 (riposte rule, survive 5 + counter 15); delay curriculum starts at v34's final 2.7.
- New W&B: `form/stand_foot_slip`, `form/dodge_foot_slip`, `form/advance_foot_slip`, `form/retreat_foot_slip` (mean m/s of ground-touching foot bodies).

Calibration on v34 (`probes/slip_calib.py`, 512 envs × 600 steps; slip only on frames where the foot touches the ground):

| Drill | Contact | Slip p50 | Slip p75 | > 0.1 m/s | > 0.3 m/s | Planted, old | Planted, sv 0.05 / 0.1 / 0.2 | Dodge slip cost (w = 1) |
|---|---|---|---|---|---|---|---|---|
| stand | 91% | 0.026 | 0.089 | 23% | 12% | 0.91 | 0.52 / 0.64 / 0.73 | 0.22 |
| dodge | 81% | 0.112 | 0.327 | 53% | 26% | 0.81 | 0.19 / 0.32 / 0.46 | 0.39 |
| advance | 79% | 0.110 | 0.461 | 53% | 30% | 0.79 | 0.18 / 0.31 / 0.44 | 0.39 |
| retreat | 88% | 0.087 | 0.343 | 46% | 26% | 0.88 | 0.26 / 0.41 / 0.54 | 0.40 |

- A planted foot moves ~0.01–0.03 m/s, so sv = 0.1 keeps ~93% credit for it and ~37% for a 0.1 m/s scoot. Under v34's behaviour the stand's planted term falls 0.91 → 0.64 (−0.05 reward per step).
- Touchdown/push-off frames also register as slip (p95 1–2 m/s), so a real step costs ~1–2 frames; scooting costs continuously.

### v35 results (2026-12-08, run j99rufco, 174000 → 180000; W&B first vs last 10%)

| | v35 start | v35 end | v34 end |
|---|---|---|---|
| Stand foot slip (m/s, all frames) | 0.237 | 0.242 | – |
| Dodge foot slip | 0.433 | 0.520 | – |
| Advance / retreat foot slip | 0.377 / 0.557 | 0.376 / 0.610 | – |
| Stand reward | 0.761 | 0.751 | 0.842 |
| Dodge reward (dense) | 0.068 | 0.118 | 0.198 |
| Stand KL to v24 | 0.075 | 0.078 | 0.074 |
| Dodger delay (curriculum, lunge hits held ~40%) | 1.70 | 1.19 | 2.68 |
| Learner riposte touches | 53% | 38% | 34% |
| Riposte touches per survived dodge | 39% | 23% | 21% |
| Gap drift per footwork segment | +0.15 | +0.18 | +0.14 |
| Falls in stand | 0.3% | 1.1% | 0.6% |

- **The anti-shuffle didn't work.** The terms were live (the stand reward dropped 0.86 → 0.76 on the first epochs, about twice the calibrated cost), but in 6000 epochs the policy never got it back: stand slip flat, dodge slip up 20%.
- Likely reason for stand: the KL anchor (weight 1.0) holds the stand to v24's, and v24 itself shuffles (32% slip in the foot probe). KL stayed at 0.075–0.078 throughout, so the stand barely moved. Not yet tested.
- Dodge: the slip cost (~0.08 per step) was outweighed; the dodge got better at surviving (delay 2.7 → 1.2 at 40% lunge hits) while sliding more.
- Drift and stand falls slightly worse.
- Clip: `output/renderings/drills/chain_eval_v35.mp4` (delay 1.2 = v35's final, riposte rule on; bout list in `probes/logs/chain_eval_v35.log`).
- User (watching the clip): v35 looks really good for lunging. v35 changed no lunge term (only stand's planted term, which also covers post-lunge recovery, and the dodge slip cost).

### v35 no-anchor test (2026-12-08, from v35 @ 180000, +2000 epochs, `EXP_TAG=_noanchor ANCHOR_W=0 DODGE_DELAY=1.2`)

- Question: is the stand KL anchor (to v24's stand, which also shuffles) what kept the slip-aware planted term from reducing stand slip in v35? Same recipe as v35 with `stand_anchor_w=0`. Watch `form/stand_foot_slip` and the stand reward. `anchor/stand_kl` is not logged when the weight is 0 (the loss returns early).

### Lunge size probe (2026-12-08, `probes/lunge_size.py`)

User: v35's lunges look bigger and more forceful, some too big (one fencer jumped forward and fell, chain_eval_v35 bout 1). Single exchanges at 1.8 m ±0.15, ~4580 lunges per row; target = a fencer fed STAND or the v34 dodger (delay 0). p50 (p90); window = exchange start to 30 steps after the lunge ends. Airborne = neither foot touching the ground.

| Lunger | Target | Hits | Root travel | Front-toe travel | Peak forward speed | Toe lift | Any airborne | Airborne ≥ 3 steps | Fell |
|---|---|---|---|---|---|---|---|---|---|
| v33 | stand | 99.8% | 0.34 (0.47) m | 0.50 (0.62) m | 1.10 (1.37) m/s | 0.28 (0.32) m | 0.2% | 0% | 0% |
| v34 | stand | 99.5% | 0.29 (0.36) | 0.49 (0.57) | 1.00 (1.20) | 0.26 (0.29) | 0.7% | 0% | 0% |
| v35 | stand | 100% | 0.36 (0.42) | 0.56 (0.65) | 1.18 (1.37) | 0.31 (0.35) | 1.2% | 0% | 0% |
| v33 | v34 dodger | 64.0% | 0.45 (0.53) | 0.63 (0.76) | 1.14 (1.40) | 0.31 (0.35) | 2.0% | 0% | 0% |
| v34 | v34 dodger | 53.6% | 0.29 (0.44) | 0.53 (0.61) | 0.88 (1.29) | 0.29 (0.31) | 0.7% | 0% | 0% |
| v35 | v34 dodger | 67.0% | 0.37 (0.50) | 0.63 (0.72) | 1.09 (1.41) | 0.37 (0.42) | 4.2% | 0% | 0% |

- User is right: v35's lunge is bigger and faster than v34's (root +7–8 cm, front toe +7–10 cm, peak speed +18–24%, toe lift +5–8 cm) and hits the same dodger more (67% vs 54%). v34's lunge had shrunk relative to v33; v35 restored it and lifts the front foot higher.
- Jumps: both feet leave the ground in 1–4% of v35 lunges (v34 0.7%), always briefly (never ≥ 3 steps / 0.1 s). No falls in ~9000 single-exchange lunges, so the jump-and-fall in the clip is rare (or chain-specific); not measured in chains.

### Code provenance (2026-12-08)

- Nothing was committed between v26 and commit e288759, so v27–v35 launched from uncommitted code, and W&B recorded only commit 5f0aed3 with no diff.
- e288759 reproduces v34, v35 and v35-noanchor (everything added later is off by default; v35-noanchor's code is exactly e288759) and very likely v32/v33 (not verified). The code for v27–v31 is not recoverable.
- `train_fencing_drills.sh` now saves `git_commit_*.txt` and `git_diff_*.patch` into the run folder at launch and warns when there are uncommitted changes.

### v35 no-anchor results (2026-12-08, run 8hqdopft, 180000 → 182000)

| | v35 (anchor on), last 2000 epochs | No-anchor, first 25% | No-anchor, last 25% |
|---|---|---|---|
| Stand foot slip (m/s) | 0.235 | 0.226 | **0.205** |
| Retreat / advance foot slip | 0.576 / 0.379 | 0.550 / 0.374 | 0.497 / 0.356 |
| Dodge foot slip | 0.473 | 0.476 | 0.429 |
| Gap drift per footwork segment | +0.17 | +0.16 | **+0.10** |
| Stand reward | 0.76 | 0.80 | 0.80 |
| Stand sword up (far) | 0.92 | 0.92 | 0.85 |
| Dodger delay (lunge hits held ~40%) | 2.9 | 5.0 | **10.1** |
| Riposte touches per survived dodge | 25% | 7% | 30% |
| Falls (stand / exchange) | 0.7% / 0.4% | 0.4% / 0.2% | 0.8% / 0.5% |

- With the anchor off, stand slip finally fell (−13% in 2000 epochs; flat for 6000 with it on), and retreat/dodge slip and gap drift fell too. So the anchor was blocking the anti-shuffle.
- But the lunge changed shape (`probes/lunge_size.py`, `LS_POLS=v35,v35_noanchor`, ~9200 lunges each, v34 dodger as the fixed target):

| Lunger | Target | Hits | Root travel | Front-toe travel | Peak speed | Toe lift | Both feet off the ground | Fell |
|---|---|---|---|---|---|---|---|---|
| v35 | stand | 99.9% | 0.36 (0.42) m | 0.56 (0.65) m | 1.18 (1.37) m/s | 0.31 (0.35) m | 0.8% | 0% |
| no-anchor | stand | 99.9% | 0.38 (0.50) | 0.34 (0.43) | 1.05 (1.28) | 0.15 (0.23) | 3.0% | 0% |
| v35 | v34 dodger | 66.3% | 0.37 (0.50) | 0.63 (0.72) | 1.09 (1.41) | 0.37 (0.42) | 4.7% | 0% |
| no-anchor | v34 dodger | **99.9%** | 0.51 (0.71) | 0.43 (0.56) | 1.26 (1.52) | 0.18 (0.28) | **22.3%** | 0% |

  - The front foot steps ~20 cm shorter and lifts half as high, while the hips travel further and faster and both feet leave the ground in 22% of lunges against the dodger: more of a hop/glide than a lunge. It hits the v34 dodger every time.
  - In training the dodger delay climbed to 10 steps to hold the lunge at 40%, so its own dodger also got much harder to hit (the two co-adapted).
- Clip: `output/renderings/drills/chain_eval_fencing_drills_v35_noanchor.mp4` (delay 1.2 as the v35 clip; one fall in bout 3).

## Open questions (2026-12-23)

1. **No-anchor lunge.** Does the no-anchor lunge still look like a lunge? Compare `chain_eval_fencing_drills_v35_noanchor.mp4` with `chain_eval_v35.mp4`. Measured: shorter front step, hips travel further, both feet off the ground in 22% of lunges vs the v34 dodger (v35: 5%), hits it 99.9%.
2. **Stand anchor.** How to keep the stand stable without pinning it to v24's footwork (v24 shuffles too)? Without the anchor, foot slip and gap drift fall, but the stand's sword discipline loosens (92% → 85%) and the lunge changes shape. Options: a weaker anchor, an anchor on everything but the feet, or no anchor with the stand-sword terms watched.
3. **Dodge at a true 1.8 m.** v34/v35's dodger stays in counter range but gets hit about twice as often as v33's (no delay: 65% vs 30% against the v33 lunge). Training numbers hide this because exchanges start at drifted gaps (~2.0–2.2 m). Related: what a real dodge is (reference: chain_eval_v33 bout 1, first exchange, a hips-first backstep).
