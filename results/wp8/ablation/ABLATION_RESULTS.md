# Ablation: which fault matters

20 December 2026. New experiment only. Follows `RESULTS_GUIDE.md`; decision rules (its section 4) unchanged.
Every policy: 3 seeds × 20 episodes of 10 s, averaged within seed first. 95% Welch intervals of differences between seed means.
"Alone" = single-fault policy minus clean policy π_C. "Left out" = all-faults policy π_D minus the policy trained without that fault. Both are written as the **benefit** of training with the fault: positive distance and positive tracking-error reduction mean the fault helped.

Regenerate: `scripts/aggregate.py`, then `scripts/fig_ablation_terrain.py`. Files: `fig_e_faults` (combined condition; Figure E), `fig_e_faults_hw`, `fig_e_faults_debris_hw`, `fig_e_faults_uneven_hw`, `fig_ablation_terrain` (all fault policies on the three terrains with degraded hardware), `fault_effects.csv`, `terrain_ablation_differences.csv`, `terrain_ablation_per_seed.csv`.

Machines: seed 1 trained and evaluated on the Mac; seeds 2–3 of the single-fault, hardware-only and friction-only policies trained and evaluated on the colleague PC (Linux), except their terrain-hardware tests for seed 2 (Mac); leave-one-out seeds 2–3 trained on the colleague PC, main suite evaluated on Colab, terrains with degraded hardware on the Mac. Same suite and hashes everywhere.

## Verdict

| Claim | Rule | Outcome |
| --- | --- | --- |
| One fault matters most | Its interval is clear of the others, both alone and left out | **"The factors could not be ranked reliably."** No fault's interval is clear of all others, for distance or tracking error, in the combined, hardware-only or any terrain-with-degraded-hardware condition |

## Combined condition (degraded hardware, friction 0.4): Figure E

| Fault | Distance, alone | Distance, left out | Tracking error reduced, alone | Tracking error reduced, left out |
| --- | --- | --- | --- | --- |
| Torque | **+2.33 (0.28 to 4.38)** | **+2.43 (1.72 to 3.14)** | **+0.240 (0.029 to 0.452)** | **+0.059 (0.024 to 0.094)** |
| Latency | +2.06 (−0.16 to 4.29) | +2.14 (−0.28 to 4.56) | +0.195 (−0.003 to 0.394) | +0.023 (−0.145 to 0.190) |
| IMU noise | +0.02 (−3.04 to 3.08) | +0.37 (−0.51 to 1.24) | +0.002 (−0.304 to 0.308) | −0.020 (−0.057 to 0.017) |
| IMU bias | +1.06 (−0.85 to 2.97) | +0.17 (−0.43 to 0.76) | +0.106 (−0.082 to 0.295) | −0.016 (−0.049 to 0.017) |
| Hardware (all four) | **+4.12 (1.96 to 6.28)** | – | **+0.314 (0.091 to 0.536)** | – |
| Friction | +0.47 (−4.20 to 5.13) | – | +0.047 (−0.423 to 0.518) | – |

Bold: the interval excludes zero.

**Draft text.** Torque was the only fault whose benefit was clear both when trained alone and when left out: alone it added 2.33 m in the combined condition (95% interval 0.28 to 4.38) and leaving it out cost 2.43 m (1.72 to 3.14), with lower tracking error in both comparisons. Latency gave a similar average (2.06 m alone, 2.14 m left out), but both intervals include zero, and its intervals overlap those of torque, so the faults could not be ranked reliably. For IMU noise and bias, every interval includes zero. Training with all four hardware faults gave 4.12 m (1.96 to 6.28); training with friction alone gave no clear gain (0.47 m, −4.20 to 5.13). This is one simulated condition on flat ground, 3 seeds per policy.

With degraded hardware only (friction 0.8), leaving out torque cost 3.19 m (1.53 to 4.84) and leaving out latency 3.29 m (1.86 to 4.71); neither fault's gain alone was clear (torque −0.03 m, −3.80 to 3.73; latency 1.59 m, −0.57 to 3.74).

**Interaction.** The single-fault gains do not add up to the combined gain. In the combined condition, the four hardware faults plus friction sum to 5.93 m against 4.84 m for π_D; the four hardware faults sum to 5.47 m against 4.12 m for the hardware-only policy. With degraded hardware only, the sums fall short instead (3.18 against 4.33 m). Following the guide (§6.3), give no fixed shares.

**Friction in training.** Against π_D, the hardware-only policy walked 0.72 m less in the combined condition (interval −1.33 to −0.10), with slightly lower tracking error (−0.037 m/s, −0.072 to −0.003). Adding friction to training helped distance a little at friction 0.4; friction alone did not help.

## Terrains with degraded hardware

Leaving one fault out (against π_D; same as before, these had 3 seeds already):

| Fault left out | Terrain | Distance lost, m (95% interval) | Tracking error, m/s (95% interval) | Falls, without fault / π_D |
| --- | --- | --- | --- | --- |
| Torque | Laterite | **0.74 (0.31 to 1.17)** | **+0.077 (0.025 to 0.129)** | 2% / 17% |
| Torque | Debris | **2.44 (0.82 to 4.06)** | **+0.135 (0.056 to 0.214)** | 0% / 15% |
| Torque | Uneven | −0.14 (−1.18 to 0.90) | **+0.185 (0.096 to 0.275)** | **8% / 77%** (−68 points, −90 to −47) |
| Latency | Laterite | 0.40 (−1.70 to 2.49) | +0.030 (−0.163 to 0.223) | 13% / 17% |
| Latency | Debris | **2.84 (0.56 to 5.13)** | +0.080 (−0.039 to 0.198) | 37% / 15% |
| Latency | Uneven | 1.23 (−0.28 to 2.73) | **+0.096 (0.004 to 0.187)** | 95% / 77% |
| Noise | Laterite | 1.23 (−3.90 to 6.36) | +0.057 (−0.177 to 0.291) | 37% / 17% |
| Noise | Debris | 1.19 (−0.54 to 2.93) | +0.016 (−0.050 to 0.082) | 28% / 15% |
| Noise | Uneven | **0.95 (0.02 to 1.88)** | +0.053 (−0.036 to 0.141) | 87% / 77% |
| Bias | Laterite | −0.39 (−1.57 to 0.80) | −0.033 (−0.086 to 0.020) | 12% / 17% |
| Bias | Debris | 0.97 (−0.66 to 2.59) | +0.030 (−0.049 to 0.109) | 30% / 15% |
| Bias | Uneven | 0.39 (−1.00 to 1.77) | +0.010 (−0.050 to 0.070) | 82% / 77% |

Tracking error column: increase when the fault is left out (positive = the fault helped).

Falls on uneven ground with degraded hardware, every policy (3 seeds): torque only **93%**, no latency 95%, no noise 87%, no bias 82%, all faults 77%, hardware only 72%, friction only 45%, bias only 32%, noise only 20%, clean 7%, no torque 8%, latency only 0%.

**Draft text (torque on uneven ground).** Training with the torque fault helped on laterite and debris but not on uneven ground. On uneven ground with degraded hardware, the policy trained with torque alone fell in 93% of episodes, against 7% for the clean policy (difference +87 points, interval 69 to 104), and the policy trained with every fault except torque fell in 8%, against 77% for π_D (−68 points, −90 to −47), while walking as far (3.65 against 3.51 m; −0.90 to 1.18). Every policy trained with torque fell in most episodes there; of those trained without it, only friction only (45%) and bias only (32%) fell in more than a fifth. All three no-torque seeds fell rarely (5–15%), including seed 1, trained on the Mac like π_D seeds 1 and 3. The torque factor also scales the action amplitude during training (OI-26), which is consistent with, but does not show, a cause.

## Points for the Discussion

- **Ranking.** Torque is the only fault with a clear benefit both alone and left out in the combined condition, but its intervals overlap latency's, so we report that the faults could not be ranked reliably, and describe torque as the only fault with a clear effect in both comparisons.
- **Where π_D breaks.** The weakness on uneven ground (H2) tracks the torque fault in training: a specific, testable explanation, from one terrain and 3 seeds.
- **Interaction.** Gains are not additive and change sign across terrains (torque helps on debris, causes falls on uneven ground), so no fixed shares.
- **Noise and bias** showed no clear effect anywhere except a 0.95 m loss without noise on uneven ground.

## Data notes

- Colleague archive `batch2_seed3_6runs-20261220T220334Z-1-001.zip` (in the repo root) is cut off: the eval archive inside is complete; the training archive is truncated. Recovered: full training folders for T, L and friction-only s3 (completed, 2 500 000 steps, resumed once); for hardware-only s3 only the final checkpoint (hash matches the evaluated model); N and B s3 have eval results only. Learning curves, run records and manifest rows for these are missing until the training archive is sent again. Not needed for any result above.
- The Mac's partial seed-3 runs (T, L, friction-only, hardware-only at about 1.35M steps) moved to `runs_mac_partial_s3/`; never evaluated.
