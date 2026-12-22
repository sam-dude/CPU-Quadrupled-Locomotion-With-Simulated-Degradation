# H1 and H3: results draft

20 December 2026. New experiment only. Follows `RESULTS_GUIDE.md`; decision rules (its section 4) unchanged.
Sample: 3 seeds × 20 episodes of 10 s, averaged within seed first. Intervals are 95% Welch intervals of the difference between seed means. All results are from simulation on flat ground.

Regenerate: `scripts/aggregate.py`, then `scripts/fig_h1_h3.py`. Files here: `table_main.tex`, `fig_a_h1`, `fig_b_friction`, `fig_d_h3` (PDF and PNG), `learning_curves.csv`.

## Verdicts

| Hypothesis | Rule | Outcome |
| --- | --- | --- |
| H1 | Intervals exclude zero for distance **and** tracking error, combined condition | **Supported** |
| H3 | More distance or fewer falls than scratch, clean and combined conditions | **Supported on averages** (BC walked farther in all four comparisons), **but uncertain**: every interval includes zero. See "Decision on H3" |

## H1: draft text

With combined degradation (degraded hardware, friction 0.4), the degraded policy walked farther than the clean policy (8.77 m against 3.93 m, +123%). The difference was 4.84 m (95% interval 2.70 to 6.98, 3 seeds each). Its velocity tracking error was also lower (0.131 against 0.407 m/s; difference −0.276, interval −0.496 to −0.057). Every degraded seed beat the best clean seed on both measures. No policy of either type fell, so falls do not separate them; distance does. This is one simulated condition on flat ground.

With degraded hardware alone, the result was similar: 7.80 m against 3.47 m (difference 4.33 m, interval 2.20 to 6.45), and tracking error 0.130 against 0.449 m/s (difference −0.319, interval −0.589 to −0.048).

The policies trained from scratch show the same pattern in the combined condition: 7.91 m against 3.13 m (difference 4.78 m, interval 2.52 to 7.04).

**The cost.** On clean hardware the order reversed. The degraded policy walked 2.77 m against 9.08 m (difference −6.30 m, interval −8.53 to −4.08) and fell in 97% of episodes, against 10% for the clean policy. It also fell in 83% to 95% of episodes across the friction sweep, which uses clean hardware (Figure B). The same policies fell in 12% of episodes once the hardware was degraded at the same friction of 0.8, so friction does not explain the failure.

## H3: draft text

| Policy | Test | BC (m) | Scratch (m) | Difference (95% interval) | Falls, BC / scratch |
| --- | --- | --- | --- | --- | --- |
| Clean | Clean | 9.08 | 8.20 | +0.88 (−1.04 to 2.80) | 10% / 20% |
| Clean | Combined | 3.93 | 3.13 | +0.81 (−1.41 to 3.02) | 0% / 0% |
| Degraded | Clean | 2.77 | 1.42 | +1.36 (−0.55 to 3.26) | 97% / 100% |
| Degraded | Combined | 8.77 | 7.91 | +0.86 (−0.05 to 1.77) | 0% / 5% |

H3 was supported on average performance: policies started from BC walked farther than those trained from scratch in all four comparisons, by 0.81 to 1.36 m, and never fell more often. The evidence is weak, however. Every interval includes zero, for falls as well as distance, so three seeds cannot rule out that the gain is due to chance.

The training curves show no head start: over the first 0.25 million steps the two starts overlap for both policies. In degraded training, two of the three BC seeds later pulled ahead of all scratch seeds; the third did not.

PPO added a lot to BC. BC only walked 4.55 m on clean hardware and 0.65 m in the combined condition, without falling. This is why survival alone is a poor measure.

## Points for the Discussion

1. **The degraded policy is specialized, not more robust.** It is better on the hardware it was trained for and much worse on clean hardware. Its training never included clean hardware: torque was 0.6–0.8 of maximum and delay 15–40 ms, against 1.0 and 0 ms in the clean test. The clean test is therefore outside its training range. That is a likely reason, not a tested one; the torque factor also scales the size of the commanded movement. Including clean hardware in the training range is an obvious next test.
2. **The combined test sits inside the training range** (torque 0.7, delay 27.5 ms, friction 0.4). H1 shows adaptation to expected faults, not to unseen ones.
3. **Distance above 8 m means walking faster than commanded** (0.8 m/s for 10 s). Read it together with tracking error.
4. **Completion is low everywhere.** In the combined condition it was 40% for the degraded policy and 3% for the clean policy (difference 37 points, interval −26 to 99). Every degraded-policy episode passed 5 m there; the misses came from drifting more than 0.5 m sideways.
5. **Efficiency in the combined condition:** cost of transport was 0.77 against 1.49 (difference −0.72, interval −1.17 to −0.27). The difference in foot slip was unclear (1.07 against 2.94 m per m, interval −3.85 to 0.12).

## Limits to state

- Three seeds; H3 intervals are wide.
- **H3 applies to BC under this training setup, not to BC in general.** PPO started with a large exploration noise (standard deviation 1.0, the library default), while actions are clipped at ±0.5. About 62% of joint commands were therefore at the limit at the start of training, which largely hid the behavior learned by BC. This may explain why the curves show no head start, and may understate what BC can add. We did not test a lower starting noise (OI-41).
- Tracking error stops at a fall, so it flatters policies that fall early. This matters for the degraded policies on clean hardware, not for the H1 result, where nobody fell.
- Seed 2 of both degraded policies was trained on the colleague's PC; the other core runs were trained on the Mac. All were evaluated on the Mac.
- Figure B tests friction with clean hardware only, so for the degraded policy it mostly shows the clean-hardware failure, not a friction limit.

## Decision on H3

Bunmi, 20 December 2026, after seeing the results: apply the H3 rule as written ("more distance or fewer falls"), which does not require intervals to exclude zero. H1's rule does require it, so the two verdicts do not carry the same strength. The intervals are therefore reported beside the H3 verdict.
