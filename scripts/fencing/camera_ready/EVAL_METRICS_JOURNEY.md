# Finding evaluation metrics that mean something (camera-ready, Dec 2026 – Jan 2027)

A running log of how we searched for fair, trustworthy metrics for "does our fencer beat the baseline, and does it
move like a human?". Each entry: what we tried, what broke, how we found out, what we changed. Newest at the bottom.
Numbers live in REVIEWS_AND_PLAN.md; this file keeps the reasoning.

## 0. Starting point (paper submission)
- **Win metric:** share of touches in head-to-head bouts, strategy vs a flat PPO baseline (SMPLOlympics reward).
- **Motion metrics:** fall rate, en garde fraction, foot sliding, jerk (smoothness), spine uprightness, stance width.
  Each was measured in the method's own self-play bouts.
- **Reviewers' complaints:**
  - the baseline was unfairly weak (single seed, 45-frame touch rule);
  - "human-like" is never measured;
  - results come with no seeds or error bars.

## 1. Retraining the baseline fairly exposed a broken metric (Dec 24–29)
- We gave the flat baseline our bout rules (2-frame touch, body contact ends the bout, falls) and 3 seeds.
- It never touched. Instead, its reward came from strike (contact force), rising to 15–30.
- Head-to-head against it, our fencer "lost" 31–89% of bouts to falls and going out of bounds, with almost no touches either way.
- So share of touches stopped being meaningful, because nobody scored. We switched to reporting how bouts end:
  touch, fall, out of bounds, contact, timeout.

## 2. Watching the video found an environment bug the numbers hid (Dec 31)
- Rendering one bout showed the baseline wrestling: an arm behind the neck, pulling, with its butt kept out.
- Our "body contact ends the bout" rule turned out to check only the distance between the pelvises (< 0.4 m).
  That rule dates back to last term's strategy-v4.
- It stayed hidden because our hierarchical policy can only pick fencing drills, so it never clinches.
  A flat policy that controls every joint, paid for contact force, found the loophole.
- **Fix:** real contact detection, using the collision capsules of every non-sword body part.
- **The test that caught my own mistake:** a 2 cm tolerance flagged 36% of normal fencing bouts. The median surface gap
  at detection was +5.6 mm, and the force on the chest came from the opponent's blade, not the off-hand.
  With the tolerance at 0, every detection is a real overlap.
- Retrained the baseline under the real rule. It stopped shoving and learned to fence (17–26% touches in self-play).
- The rule costs no measurable training time: 1,601 vs 1,569 steps/s.
- **Lesson:** a proxy rule that works for one policy class can be exploited by another.
  Always watch the videos, not just the numbers.

## 3. Jerk rewarded standing still (Jan 2)
- Two baseline seeds came out smoother than ours (jerk 9 and 22, against our 106–172).
- The video showed stiff, kicking, arm-flinging motion, not smooth motion.
- **Cause:** jerk is measured in self-play, and a policy that mostly stands still has near-zero jerk.
- Measuring it in head-to-head bouts wouldn't fix that, because a policy can stand still there too.
- Dimensionless jerk per movement would fix it. Decision: drop jerk for now.

## 4. An AMP-style discriminator against mocap saturated (Jan 2)
- **Mocap:** `sample_data/fencing_all.pkl`. Checked first: it's real two-person bouts, with fencers in a shared frame
  2.4 m apart, facing each other and keeping distance in correlated ways. A third device records a bystander.
  So "has an opponent" is not a confound.
- **Setup:**
  - train one classifier per method on mocap vs that method's motion;
  - features are short windows of joint positions and velocities, passed through the same skeleton for both sources;
  - windows are mirror-augmented so handedness isn't a cue;
  - testing is on held-out sessions and bouts.
- **Result:** AUC 1.000 for every seed of both methods.
- **Controls show the classifier works:** mocap vs mocap 0.44; fencers vs bystander 0.99.
- **Ablation:** a single frame of posture alone gives 1.000, and no single joint gives more than 0.83.
  So the sim-vs-human gap is spread across the whole body. That's the known failure mode of discriminator metrics.
- **A coverage number I retracted:** k-NN precision/recall first suggested our method covers 13x more of the human
  motion. With a different reference sample the difference vanished (5.4% vs 5.1%). Don't trust a metric until it's
  stable under resampling.

## 5. Looking for a comparison in one domain (Jan 2)
- **My idea:** motion FID with a frozen pretrained encoder (the HumanML3D evaluator), which gives graded distances
  instead of a saturating classifier.
  Still a real-vs-sim comparison, and it needs a guessed skeleton template.
- **John's idea:** use the PULSE encoder that our decoder comes from. Track the human mocap with PULSE in our own
  simulator, with the same body, sword and physics. That gives "human fencing reproduced by the same body".
  Compare the policies against that, in joint space and in PULSE latent space, where both methods act.
  This removes the sim-vs-real domain gap by construction. Chosen.
- **Not cheating, because:** it's evaluation only, reported once on fixed checkpoints, with nothing tuned against it.

## 6. PULSE-tracked mocap as the human reference (in progress)
- **Tracking worked only partly, and that is informative:** bystanders 14/15 clips; fencers 4/23 fully, with 49% of each
  clip tracked on average before failure. PULSE struggles with fencing, as predicted (fast lunges near balance limits).
  We use the segments before each failure (~5.5 min).
- Had to run upstream PULSE in a separate clone: SMPLOlympics turned the base class multi-agent and broke single-agent
  tracking. Patching the base class that every training run depends on wasn't worth the risk.
- A run-time gotcha: a symlinked checkpoint folder let the eval write its log/.hydra files into our real checkpoint
  directory. Caught it, removed them, switched to a copy.
- **Result 1 — the discriminator still saturates** (AUC 1.000), even against human fencing reproduced in our own
  simulator. So it's a genuine motion gap, not a sim artifact. Neither method moves like the tracked humans.
- **Result 2 — the graded measures separate the methods, and this time they survive resampling:**
  - joint-space coverage: ours 15% vs 8%, higher in 9/10 resamples and for every seed pair;
  - latent Fréchet distance: ours closer in 10/10 resamples (5.7 vs 7.9);
  - latent precision: 4% vs 0.1%.
  One seed pair is roughly tied on Fréchet.
- **Honest framing:** both are far from human (a standing bystander is closer than either), but ours is consistently
  closer. Lesson: when a classifier saturates, use graded distributional measures, with a human-vs-human ceiling and
  resampling, and check they're stable before trusting them.
