# H2: results draft

20 December 2026. New experiment only. Follows `RESULTS_GUIDE.md`; decision rules (its section 4) unchanged.
Sample: 3 seeds × 20 episodes of 10 s, averaged within seed first. Intervals are 95% Welch intervals of the difference between seed means. All results are from simulation.
Degraded hardware at test = the `hw_only` fixed values (torque 0.7, latency 27.5 ms, IMU noise 0.05 and bias); each terrain keeps its own friction (laterite 0.3, debris 0.5, uneven 0.8).

Regenerate: `scripts/aggregate.py`, then `scripts/fig_h2.py`. Files here: `table_terrain.tex`, `fig_c_terrain` (PDF and PNG), `h2_differences.csv` (all policy pairs, BC and scratch), `h2_per_seed.csv`.

## Verdict

| Hypothesis | Rule | Outcome |
| --- | --- | --- |
| H2 | Intervals exclude zero for distance **and** tracking error, on debris **and** uneven ground, with degraded hardware | **Not supported as a whole.** Debris: supported. Uneven: partly supported (tracking error only). Reported per terrain, as the rule requires |

Comparison: degraded policy (π_D, `combined_bc`) against clean policy (π_C, `clean_bc`), the same pair as H1.

| Terrain, degraded hardware | π_D (m) | π_C (m) | Distance difference (95% interval) | Tracking error difference, m/s (95% interval) | Falls, π_D / π_C | Rule |
| --- | --- | --- | --- | --- | --- | --- |
| Debris | 7.50 | 3.32 | +4.19 (2.09 to 6.29) | −0.296 (−0.537 to −0.055) | 15% / 2% | Met |
| Uneven | 3.51 | 3.09 | +0.42 (−1.09 to 1.94) | −0.239 (−0.468 to −0.011) | 77% / 7% | Tracking error only |
| Laterite (inside training friction range, does not count) | 5.84 | 3.51 | +2.33 (−0.40 to 5.06) | −0.236 (−0.512 to 0.040) | 17% / 3% | Neither |

## H2: draft text

**Debris.** With degraded hardware on debris, the degraded policy walked farther than the clean policy (7.50 m against 3.32 m, +126%). The difference was 4.19 m (95% interval 2.09 to 6.29, 3 seeds each), and its tracking error was lower (0.171 against 0.467 m/s; difference −0.296, interval −0.537 to −0.055). Every degraded seed walked farther than the best clean seed (6.66 to 8.22 m against at most 4.41 m). It fell in 15% of episodes against 2%, a difference we could not tell from zero. This is one simulated debris field with one set of hardware values.

**Uneven ground.** With degraded hardware on uneven ground, we could not tell the two policies apart on distance (3.51 m against 3.09 m; difference 0.42 m, interval −1.09 to 1.94). The degraded policy's tracking error was lower (0.237 against 0.476 m/s; difference −0.239, interval −0.468 to −0.011), but it fell in 77% of episodes against 7% (difference −70 points, interval −92 to −48). Tracking error is measured only until a fall, so this advantage partly reflects the shorter episodes, and does not show a better walk. Only one of three degraded seeds walked farther than the best clean seed (3.96 against 3.93 m). H2 is therefore only partly supported on uneven ground, on tracking error alone.

**Laterite** (friction 0.3, inside the friction range used in degraded training, so not new ground). The degraded policy averaged 5.84 m against 3.51 m, but the interval of the difference included zero (−0.40 to 5.06), as did that for tracking error.

**Scratch policies** show the same pattern: on debris 5.93 m against 2.60 m (difference 3.34 m, interval 0.30 to 6.37; tracking error −0.358, interval −0.593 to −0.123); on uneven ground 2.30 m against 2.27 m (difference 0.03 m, interval −2.24 to 2.30), with lower tracking error (−0.299, interval −0.440 to −0.158) and falls in 93% of episodes against 13%.

**BC only** barely moved with degraded hardware: 0.53 m on debris, 0.45 m on laterite and −0.61 m on uneven ground (it drifted backwards). No percentages are given against it.

**Nominal hardware on the terrains.** As on flat ground (H1), the degraded policy did much worse when the hardware was nominal: 3.04 m against 9.04 m on debris, 1.80 m against 7.77 m on uneven ground and 3.93 m against 8.99 m on laterite, falling in 95%, 100% and 77% of episodes. Nominal hardware lies outside its training range.

**Completion** (5 m forward within 0.5 m of the line, no fall). With degraded hardware, π_D completed 30% of debris episodes and 5% of uneven-ground episodes; π_C completed 0% and 2%. Neither policy is close to completing the uneven-ground task with degraded hardware.

## Suggested Results paragraph (four-sentence form)

> With degraded hardware on debris, the degraded policy walked farther than the clean policy (7.50 m against 3.32 m) and tracked the commanded speed more closely (0.171 against 0.467 m/s). The differences were 4.19 m (95% interval 2.09 to 6.29) and −0.296 m/s (−0.537 to −0.055), 3 seeds each, and every degraded seed beat the best clean seed. On uneven ground with degraded hardware, distance did not differ clearly (3.51 against 3.09 m; interval −1.09 to 1.94), and the lower tracking error came with far more falls (77% against 7% of episodes). The advantage therefore carried over to debris but not clearly to uneven ground, in one simulated version of each terrain.

## Points for the Discussion

- **H2 answer.** The flat-ground advantage (H1) carried over to debris but not to uneven ground. Uneven ground with degraded hardware is where π_D breaks: it falls in most episodes (Guide §6.6, "where it breaks").
- **Terrain difficulty.** Not tested. The advantage was largest on debris, not on the hardest terrain, so the old claim that the advantage grows with terrain difficulty should be removed (A1b).
- **Trade-off.** π_D loses heavily on nominal hardware on every terrain, as on flat ground. This is the same trade-off as H1 (Tan et al.).
- **Tracking error caveat.** Tracking error flatters policies that fall early. On uneven ground it is the only measure that favors π_D, so it should not be presented alone there.
- **Delivery scenario.** Completion with degraded hardware stays low on uneven ground for both policies (5% and 2%), so neither would reliably finish a 5 m stretch of such ground in 10 s.

## Data status

All policies needed for H2 (BC only, clean and combined, BC and scratch, seeds 1–3) have all three terrain-with-degraded-hardware conditions, 20 episodes each. The ablation policies' terrain-hardware evaluations are incomplete: the queue (`training_logs/eval_queue_eval_suite_terrain_hw.out`) stopped at about 21:06 UTC on 20 December, during `fric_only_bc_s2`; it does not affect H2.
