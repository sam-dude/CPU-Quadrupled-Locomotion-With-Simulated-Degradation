# Progress report

A running record of the work on the GUIDELINE.md experiments: what has been done, what was built, which decisions were made and why, and what is next. Newest entries go at the top of section 3. Plan: `docs/IMPLEMENTATION_PLAN.md`. Values: `PARAMETER_REGISTER.md`. Conflicts and pending decisions: `OPEN_ITEMS.md`. Per-run training progress (steps, reward, speed) is logged automatically to `training_logs/training_progress.txt`; this file is the human summary.

Last updated: 2026-12-19. Training started: **yes** (2026-12-19 08:50 UTC, tiers 1–4; Mac seeds 1–2, Colab seed 3).

## 1. Status at a glance

| WP | Work package | Status | Notes |
| --- | --- | --- | --- |
| WP0 | Register and open items | Done | `PARAMETER_REGISTER.md`, `OPEN_ITEMS.md` created |
| WP1 | Per-factor degradation model | Done | Smoke test 4 passes; friction fix confirmed in Webots R2027a (OI-11 closed) |
| WP2 | Observation and timestep | Done | 34-D layout asserted; `basicTimeStep 32` in every world |
| WP3 | Seeding and run records | Done | Kill-and-resume test passes in Webots; seed values proposed, to confirm |
| WP4 | Unified trainer | Done | `controllers/go1_train`; offline check and Webots run pass |
| WP5 | BC data and BC variants | Done | `runs/bc/bc_s{1,2,3}`: Unitree-style trot with heading hold, disturbance during collection; BC walks 13–15 m straight in 32 s. Eval-suite rollout in WP6 |
| WP6 | Frozen evaluation suite and metrics | Done | `configs/eval_suite.json`, `utils/eval/`, `scripts/run_eval.sh`: E0–E3, push, T1–T3, 30/60 s; metrics check 24/24; smoke on all 5 worlds |
| WP7 | Launcher and parallel queue | Done | `scripts/launch_run.sh`, `scripts/run_queue.py`, `configs/tiers.json`; throughput 663 / 749 / 914 aggregate steps/s at 1 / 2 / 4 instances (Mac, 8 cores) |
| WP8 | Aggregation and figures | In progress | `scripts/aggregate.py` → `results/wp8/<actions>/`; `scripts/eval_queue.py` running (waits for free Mac slots) |
| WP9 | Smoke tests | Done | `scripts/smoke_all.sh`: HANDOVER §10 tests 1–9 + 4 offline checks, all pass (`training_logs/smoke_20261219T084452Z/`) |
| – | Training progress log | Done | `utils/logging/progress_log.py` |

## 2. Decisions made

| Date | Decision | Reason | Reference |
| --- | --- | --- | --- |
| 2026-12-17 | Keep the 34-D observation; correct the paper's 52-D description later | All existing code, BC data and policies use 34-D | Plan §7 #1, OI-01 |
| 2026-12-17 | Model latency by interpolating between buffered observations | At 32 ms steps, rounding turns 15–40 ms into a fixed 0 or 1 step; interpolation keeps the sampled delay meaningful at no extra cost. Stated as an approximation in the paper | Plan §7 #2, §7.1, OI-02 |
| 2026-12-17 | No action delay; observations only | Matches existing runs; stated as a limitation | Plan §7 #3, OI-03 |
| 2026-12-17 | Frozen evaluation values E0–E3 (torque 0.7, latency 27.5 ms, IMU 0.05, friction 0.8/0.6/0.4/0.2/0.1) | Every policy tested on identical settings; hardware values are training-range midpoints | Plan §7.2, EV-01–EV-04 |
| 2026-12-17 | Deterministic actions at evaluation; stochastic check on the core four | Matches deployment practice; literature mixed | Plan §7 #5 |
| 2026-12-17 | Own machine now; Colab CPU later after a headless Webots test | Available capacity | Plan §7 #6 |
| 2026-12-17 | Drop the executed-action BC variant | Executed and reference actions differ only by clipping; record the clip ratio instead | Plan §7 #7, §7.3 |
| 2026-12-17 | IMU noise and bias on roll, pitch, yaw only (not gyro) | Follow the paper | OI-22 |
| 2026-12-17 | Use Webots R2027a for every run | R2025a fails at startup on macOS 27 | OI-23 |
| 2026-12-17 (reversed 2026-12-18) | Keep the root `mass 12` physics block (25.1 kg simulated robot) | Comparability with past runs and the paper; removing it changes inertia, torque headroom, push strength and possibly the env's position readings. Stated in the paper | OI-27 |
| 2026-12-18 | BC init copies the BC weights into a PPO model built from `base.json` | Hyperparameters and optimiser never come from the BC file, so both inits are identical apart from the weights. Same result as the old `PPO.load`, whose saved values were the SB3 defaults | WP4 |
| 2026-12-18 | Stop at exactly 2 500 000 env steps by cutting the last rollout | Keeps n_steps 2048; the 1440 extra steps are collected but not used, last update at 2 498 560 | WP4, PP-15 |
| 2026-12-18 | Checkpoint every 20 480 steps (was 5000) | Resumable checkpoints are full model + RNG state; at most ~40 s of training lost on a crash | PP-16 |
| 2026-12-18 | Robot mass corrected to the Unitree URDF (13.1 kg): root `physics` made near-massless in all worlds | Every part already matched Unitree's `go1.urdf`; the extra 12 kg with identity inertia froze roll and pitch and is not from Unitree. No past data exists (H1), so comparability did not hold | OI-27 |
| 2026-12-21 | Drop tier 5 (reward exploitation): not run, not in the paper; old exploitation figure removed | Outside H1, H2 and the ablation; supplement-only in the results guide; 5M steps × 1 seed would cost about 2 days on the Mac and could only be exploratory | OI-25, H5 |
| 2026-12-17 | Keep the torque factor's action-amplitude scaling | Existing behaviour of every past degraded run; described in the paper | OI-26 |

## 3. Log

### 2026-12-21: photo figure; figure sizes
- `scripts/fig_photos.py` → `results/wp8/frames/fig_photos.pdf`: the author's two photos (repo root `img2.png` = a, uneven; `img1.png` = b, laterite) replace `image2.png`; caption credits the author, town and date still `\pend{}`.
- Every figure capped at 0.4 × text height (`keepaspectratio`), so figure plus caption stays under half a page; Figure D (6.3×5.0 → 6.3×3.7 in) and terrain ablation figure (7.2×6.6 → 7.2×4.4 in) re-laid out so text stays readable. Preview rebuilt.

### 2026-12-21: terrain frames figure
- `controllers/go1_snapshot` + `scripts/snapshot_terrains.sh` (renders one episode, camera follows the trunk, camera overlays hidden; not an evaluation) and `scripts/fig_terrain_frames.py` → `results/wp8/frames/fig_terrain_frames.pdf`: π_D with degraded hardware, 5 frames (0–10 s) per terrain, rows a/b/c. Episodes: non-fall episode nearest the non-fall median (laterite combined_bc_s2 seed 767021384; debris s1 1436939482; uneven s3 947677769).
- Manuscript: replaces the single debris image (`image3.png`, `fig:debris`) with this figure (`fig:terrain_frames`); journal logo copied from the Overleaf v7 folder. Photo figure waits for the third photo.

### 2026-12-21: abstract and conclusion updated
- `MANUSCRIPT_main.tex` (backup `MANUSCRIPT_main_before_abstract.tex`): abstract and conclusion rewritten with the new results (H1 combined condition, H2 debris/uneven, clean-hardware falls, torque, BC, 1.6–5.3 h per run); old 27.6%/12.2%/0.014% claims removed. Remaining `\pend{}`: photo permission, data link.

### 2026-12-21: Discussion and implications updated
- `MANUSCRIPT_main.tex` (backup `MANUSCRIPT_main_before_discussion.tex`): opening now answers H1 and H2; new paragraphs on terrains, which faults matter, gait and cost, training cost; Delivery, Inspection, deployment table (rows 1 and 3), Surfaces and Cost paragraphs rewritten with the new results (old 19.7/27.2/45.8% and 5.2–5.7 h removed); limitations updated (tracking error on uneven ground, push and long tests used clean hardware); torque-vs-movement-scaling test added to "Testable in simulation". Preview rebuilt. Remaining `\pend{}`: abstract, conclusion, photo permission, data link.

### 2026-12-21: Results section complete
- All figure and table scripts rerun on the final aggregate; H1/H3, H2 and ablation outputs unchanged. `fig_ablation_terrain.py`: shared y-axis clipped debris distances above about 7 m; fixed.
- New `scripts/tables_gait_cost.py` → `results/wp8/gait_cost/`: gait and efficiency table (π_C vs π_D, clean / hardware only / combined; stride = speed ÷ gait frequency) and training-cost table (36 manifest runs; M1 3.7 h, 190 steps/s; i7-13700F 1.6 h, 423 steps/s; BC about 15 s collection + 6 s training).
- `MANUSCRIPT_main.tex` (backup `MANUSCRIPT_main_before_results_complete.tex`): H2 subsection (table and Figure C), individual-factor subsection (fault table, Figure E, terrain-ablation figure), gait/efficiency and training-cost subsection; Methods placeholders on training time and run completion filled. Results now has no `\pend{}`. Builds with tectonic (logo, image2, image3 missing from `figures/`, pre-existing). Discussion, abstract and conclusion still have `\pend{}` items.

### 2026-12-21: manifest tidy
- `RUN_MANIFEST.csv`: the 4 Mac partial seed-3 rows (T, L, fric_only, hw_only `_bc_s3`) relabelled `interrupted` → `superseded`, `run_dir` pointed at `runs_mac_partial_s3/`. Their `run_record.json` files are unchanged; the queues read those, not the manifest.

### 2026-12-20: colleague seed-3 results merged; ablation complete
- `batch2_seed3_6runs-20261220T220334Z-1-001.zip` is truncated (no zip directory). Recovered with bsdtar: the eval archive inside is complete (6 runs × 16 conditions × 20 episodes, both suite hashes match, final 2.5M models); the training archive is cut off (full folders for T, L, fric_only s3; final checkpoint only for hw_only s3; nothing for N, B s3). Ask the colleague to resend the training archive (learning curves, run records, manifest rows).
- Mac partial seed-3 runs moved to `runs_mac_partial_s3/`. Every policy now has 3 seeds in all 16 conditions. Re-aggregated.
- Fault ranking (agreed rule): "the factors could not be ranked reliably": no interval clear of the others in any condition. Torque is the only fault with a clear benefit both alone (+2.33 m, 0.28 to 4.38) and left out (+2.43 m, 1.72 to 3.14) in the combined condition. Gains not additive.
- Uneven ground with degraded hardware: torque only falls 93%, no torque 8%. `results/wp8/ablation/ABLATION_RESULTS.md` (replaces TERRAIN_ABLATION.md), Figure E and terrain ablation figure from `scripts/fig_ablation_terrain.py`.

### 2026-12-20: terrain ablation (interim)
- Terrain-hardware evaluations complete for all 39 finished policies (20 episodes, suite hash f212b43f0775da70), including the 8 Colab tier-4 runs. Re-aggregated.
- `scripts/fig_ablation_terrain.py` -> `results/wp8/ablation/` (figure, differences, per-seed); draft `TERRAIN_ABLATION.md`. Single-fault policies still 2 seeds, so ranking not judged.
- Found: on uneven ground with degraded hardware, policies trained with the torque fault fall often (all faults 77%, torque only 92%, hardware only 90%); without it 8% (no_T, difference -68 points, -90 to -47) at equal distance. Torque training helps on laterite and debris.

### 2026-12-20: Colab tier-4 evaluations merged
- Reviewed `go1/runs_eval/` (Colab, synced 21:32 UTC): the 8 `no_{T,L,N,B}_bc_s{2,3}` runs each have all 13 main-suite conditions × 20 episodes, suite hash `796a9b51676404d7` (v3, same as the Mac), model SHA-256 matching the local `step_002500000` checkpoints; queue ended with no failures. Evaluated on Colab Linux (other runs on the Mac). No terrain-hardware supplement.
- Moved `runs_tier4_colab_eval/*` to `runs/` with their eval folders; Colab queue log in `training_logs/eval_queue_colab_tier4.out`. Re-aggregated: leave-one-out now has 3 seeds in the main suite.
- Interim (main suite, against `combined_bc`): leaving out torque costs 2.43 m in the combined condition (interval -3.14 to -1.72) and 3.19 m with hardware only; latency 3.29 m with hardware only (interval excludes zero), 2.14 m combined (includes zero); noise and bias: intervals include zero. Fault ranking not judged: single-factor policies still have 2 seeds (seed 3 on the colleague PC).
- Terrain-hardware queue restarted 21:41 UTC (`-n 4 --once`) after it was killed about 21:14 UTC; a chained second pass runs the 8 merged runs once it exits.

### 2026-12-20: H2 analysed
- `scripts/fig_h2.py` makes Figure C and the terrain table from `results/wp8/deterministic` (re-aggregated with the terrain-hardware results); draft text in `results/wp8/h2/H2_RESULTS.md`. Manuscript not edited.
- H2 not supported as a whole (rule needs debris and uneven). Debris with degraded hardware: supported, 7.50 vs 3.32 m (difference 4.19, 95% interval 2.09 to 6.29); tracking error -0.296 (-0.537 to -0.055). Uneven with degraded hardware: partly supported, tracking error only (-0.239, -0.468 to -0.011); distance 3.51 vs 3.09 m (-1.09 to 1.94), and π_D falls in 77% of episodes vs 7%.
- Terrain-hardware eval queue for the ablation runs stopped about 21:06 UTC during `fric_only_bc_s2` (no process running at 21:33). Not needed for H2.

### 2026-12-20: ablation section in the manuscript
- Decided (Bunmi): H1 and H2 are the main results; H3 moves into a new "Ablation studies" section with the individual degradation factors (pending). Introduction, training conditions and Discussion wording updated to match. Numbers unchanged.

### 2026-12-20: H1 and H3 results added to the manuscript
- `~/Downloads/handover/MANUSCRIPT_main.tex`: whole old Results section removed; new main table, H3 table and Figures A, B, D (copied to `figures/`) added with captions and references. H2, factor contributions, gait and training cost are `\pend{}` placeholders. Discussion opening rewritten for H1 and H3; limitations added. Remaining old numbers (abstract, delivery and cost paragraphs, one table cell, limitations opening, conclusion) are marked `\pend{}`.
- Previous version: `MANUSCRIPT_main_before_H1_H3_results.tex` in the same folder.

### 2026-12-20: H1 and H3 analysed
- All 12 core policies and BC only have the full main suite (3 seeds x 20 episodes). `scripts/fig_h1_h3.py` makes Figures A, B, D and the main table; draft text in `results/wp8/h1_h3/H1_H3_RESULTS.md`. Manuscript not edited.
- H1 supported: combined condition, degraded 8.77 m vs clean 3.93 m (difference 4.84, 95% interval 2.70 to 6.98); tracking error 0.131 vs 0.407 m/s (-0.276, -0.496 to -0.057).
- H3 supported on averages, but uncertain: BC averages 0.81-1.36 m farther in all four comparisons, every interval includes zero. Decided by Bunmi after seeing the results: apply the rule as written, which does not require intervals to exclude zero; intervals are reported beside the verdict.
- Limitation added to the H3 draft: the initial PPO exploration noise largely hides the BC behavior (OI-41), so H3 covers BC under this setup only.
- Found: degraded policies fall in 97% (BC) and 100% (scratch) of episodes on clean hardware, which is outside their training range (torque 0.6-0.8, latency 15-40 ms).

### 2026-12-20: decision rules for H1-H3 agreed
- Bunmi agreed section 4 of `RESULTS_GUIDE.md` (what counts as support for H1, H2, H3, the terrain-difficulty claim and the fault ranking) before the trained policies' new results were compared. The rules are fixed from here.

### 2026-12-20: tracking error and BC-only added to the analysis
- `scripts/aggregate.py`: `track_err_mps` now in pairwise, attribution and core figures (column `better` = lower/higher); BC-only runs (`runs/bc/bc_s1-3`) included as `bc_only`, first 20 of their 50 episodes (same seeds, condition settings and checkpoints as the PPO runs); no percentage when the baseline walked under 0.5 m. Checked: 20 episodes per seed throughout, BC-only values recomputed independently and match. `--out` option added.
- `scripts/eval_bc_terrain_hw.sh` started: BC-only on T1–T3 with degraded hardware, starts only below 2 running Webots. The terrain-hardware queue now starts only below 3: with both queues at cap 4 they raced for one slot and 5 ran at 17:05 UTC for a short time (results unaffected; simulation time does not depend on load). Log `training_logs/eval_bc_terrain_hw.out`.

### 2026-12-20: results guide written
- `~/Downloads/handover/RESULTS_GUIDE.md`: tables, figures, decision rules and wording for the new results, from Tan 2018, Lee 2020, Kumar 2021, Lai 2023 and Weddington 2026. Layout sketches (invented values): `scripts/fig_results_layouts.py`. Decision rules (section 4) await Bunmi's agreement.
- Found: `aggregate.py` leaves tracking error, a primary outcome, out of `HEADLINE`, so pairwise and attribution tables lack it; BC-only runs are not aggregated. To do.

### 2026-12-20: overview figure added; reward decision
- Overview diagram (`scripts/fig_overview.py` -> `~/Downloads/handover/figures/overview.pdf`) placed after the Contribution paragraph (`fig:overview`). Layout conventions taken from the overview figures of Hwangbo 2019, Lee 2020, Kumar 2021 (RMA), Ji 2022 and Lai 2023 (TERT); drawing is original.
- OI-42 decided: progress reward kept as is.

### 2026-12-20: terrains with degraded hardware added (OI-43)
- Decision (Bunmi): T1–T3 also run with degraded hardware. Supplement `configs/eval_suite_terrain_hw.json`, 3 conditions (`T1_laterite_hw`, `T2_debris_hw`, `T3_uneven_hw`): hw_only fixed values, terrain's own friction, same 20 episode seeds. Frozen suite v3 and its hash unchanged, so finished evaluations stay valid.
- `GO1_EVAL_SUITE` selects the suite file (`utils/eval/suite.py`, `scripts/eval_queue.py`); `aggregate.py` reads both. Smoke (clean_bc_s1, 2 episodes per terrain): all ran, friction read back 0.3/0.5/0.8.
- Second queue started (n = 1, shared cap of 4 Webots): log `training_logs/eval_queue_eval_suite_terrain_hw.out`. Manuscript Methods, H2 and limitations updated to match.

### 2026-12-20: manuscript revision, part 1 (methods and literature)
- `~/Downloads/handover/MANUSCRIPT_main.tex` and `references.bib` revised for C1–C6, D1 (abstract only; title kept), D2–D5, D8, and parts of A5, E5 and F. Original kept as `MANUSCRIPT_main_before_revision.tex`. Methods now describe the new pipeline (34-D observation, foot-space trot, suite v3).
- Results, Discussion numbers and Conclusion numbers are still the old experiment, marked `\pend{}` in red; replace them together when evaluation ends.
- New open items: OI-42 (progress reward past 5 m), OI-43 (terrains evaluated with nominal hardware).

### 2026-12-20: WP8 started; evaluation suite cut to 20 episodes
- First eval attempt (3 parallel, 50 episodes, Mac also running 4 trainings) ran about 12× slower than unloaded: 546 s for one 10 s condition, about 3 h per policy. Stopped; partial outputs moved to `runs/<id>/eval/aborted_suite_v2_50ep_20261220/` (clean_bc s1/s2, clean_scratch s1).
- Decision (Bunmi): suite v3 with 20 episodes (first 20 of the 50 seeds), all 13 conditions kept. Evaluation runs only when the Mac has free capacity.
- `scripts/eval_queue.py`: evaluates every completed run (final checkpoint), tier order, and starts an eval only while fewer than 4 Webots instances are running. It keeps polling for runs that finish later. Log `training_logs/eval_queue.out`. Started 13:47 UTC.
- `scripts/aggregate.py`: episode → per-seed mean → mean, SD, 95% t-CI; Welch CI for differences; bootstrap-over-seeds CI for % gain (no p-values, so no Holm); attribution (gain over clean, single-factor share of combined, leave-one-out marginal, sum-of-singles vs combined and vs hw_only); median-distance representative episodes plus one matched episode seed per condition; figures (core four across conditions, friction sweep, attribution). Tested on mocked BC results. t quantiles come from a table (no scipy in .venv).
- 15:19 UTC (Bunmi): Mac training paused to free slots for evaluation. Seed-3 queue stopped; T, L, fric_only and hw_only s3 sent SIGTERM at about 1.34–1.36M steps (checkpoints 1.33–1.35M; status `interrupted`). N_bc_s3 and B_bc_s3 have not started. To resume: `run_queue.py run --tiers 1 2 3 --seeds 3 -n 4 --date 20261219`. Eval queue started 4 evals at 15:20 (20 episodes confirmed).
- 18:25 UTC: the colleague's second archive (`[16 runs]go1_results_20261219T184016Z.tar`) has all 8 tier-4 runs for seeds 2–3 (no_T/L/N/B_bc_s2/s3), completed 19 Dec 18:37 UTC on the colleague PC. They were unpacked and their manifest rows merged (`RUN_MANIFEST.csv`, 40 rows). The other 8 runs in the archive are the seed-2 runs imported earlier. It does not contain the paused Mac seed-3 runs. The Colab tier-4 training queue was stopped (it duplicated these runs; no_L and no_T s2 were at about 1.6M steps). Colab's Drive sync had not been running.
- The 8 tier-4 runs are being evaluated on Colab (Bunmi). They are kept out of the Mac eval queue in `runs_tier4_colab_eval/` and go back into `runs/` with their eval results. Bundle `go1_colab_eval_tier4.tgz` (8 final models plus the current eval code and suite v3) goes to `MyDrive/go1/`. The Colab cell unpacks it, runs `eval_queue.py -n 2 --once` under xvfb, and rsyncs results to `MyDrive/go1/runs_eval/` every 5 min, stamping `last_sync_utc.txt`.
- 19:00 UTC: the 6 remaining seed-3 runs (T, L, fric_only, hw_only, N, B `_bc_s3`) go to the colleague PC: bundle `dist/go1_colab_s3_20261220T175724Z.tar.gz` (training code identical to the 19 Dec bundle) and `notebooks/colleague_runs_s3.ipynb` (N = 6). They train from 0 there, so each run stays on one platform. The Mac partial runs (about 1.35M steps) are not resumed. Move them aside when the results come back. `pack_for_colab.sh` now skips `runs_*`, `results/`, `*.tar` and `.DS_Store`.

### 2026-12-20: eval notebook for the colleague PC (seed-3 runs)
- `notebooks/colleague_eval_s3.ipynb`: the colleague evaluates the 6 seed-3 runs on their PC after training. It waits for the training queue, builds `~/go1_work/go1_eval` from the s3 bundle (eval code checked by SHA-256 against the current tree: suite v3, terrain-hardware supplement, suite.py, metrics.py, go1_eval.py, eval_queue.py, run_eval.sh), links the 6 run folders, runs a 1-episode smoke test, then `eval_queue.py -n 6 --once` for `eval_suite.json` and `eval_suite_terrain_hw.json` under one xvfb (two attempts). Results go into the run folders; the pack cell writes `go1_eval_results_<UTC>.tar.gz` (eval folders, eval logs, `EVAL_REPORT.json/.txt`) to the Windows Desktop; it unpacks onto `runs/`. Expected about 1 h.

### 2026-12-20: tier-4 seeds 2–3 on Colab
- Decision (Bunmi): the 8 outstanding tier-4 runs (`no_{T,L,N,B}_bc_s{2,3}_20261219`) run on Colab, via colab-mcp: `run_queue.py run --tiers 4 --seeds 2 3 -n 2 --retries 20 --date 20261219`, manifest `RUN_MANIFEST_colab.csv`, Drive sync every 5 min to `MyDrive/go1/runs/`.
- Bundle: the only one on Drive is `go1_colab_20261219T075016Z.tar.gz`. Its training code, configs and worlds match the current tree; only `run_queue.py` is older (no run adoption, retries default 2, so `--retries 20` is passed).
- First launch did not start (the `pgrep -f "run_queue.py run"` guard matched its own shell); relaunched 13:17 UTC, no_T_bc_s2 and no_L_bc_s2 training.
- Found: every run on every machine logs `condition=clean` in the START line of `training_progress.txt`. Cosmetic only: `progress_log.py` takes the label from `DegradationSpec.from_env()`, but the trainer passes the spec from `config.json` straight to `Go1Env` (`trainer.py:126`), and each run's `config.json` and metrics CSVs carry the right condition. Fix after training finishes (pass `config["condition"]` to the logger); training unaffected.
- Expected: ~6.4 h per run at N = 2, ~26 h for all 8, longer than a Colab session; after a recycle rerun the mount, unpack, setup, restore (`rsync` Drive runs back), sync and queue cells. Tier 4 seeds 2–3 are Linux physics.

### 2026-12-20: colleague's seed-2 results imported
- Unpacked `colleague_pc_go1_results_20261219T165137Z.tar`. The 8 completed seed-2 runs (B, L, N, T, combined_bc, combined_scratch, fric_only, hw_only; each with a `step_002500000` checkpoint, git clean) copied to `runs/` and their rows appended to `RUN_MANIFEST.csv` (now 32 rows).
- The 8 partial tier-4 runs (`no_*_bc_s2/s3`, 0–31k steps) were not imported; they need a fresh run. Colleague logs, machine report and their manifest are in `training_logs/colleague_pc/`.
- Seed 2 for tiers 1–3 is complete (clean s2 from the Mac, the rest Linux/WSL2).

### 2026-12-20: Mac queue done; Colab's seed-3 runs moved to the Mac
- Mac queue finished 01:01 UTC: 16/16 completed, 2.5M steps each.
- Colleague results (`colleague_pc_go1_results_20261219T165137Z.tar`, not yet unpacked): 8 seed-2 runs completed with final checkpoints (combined_bc/scratch, hw_only, fric_only, T, L, N, B). The 8 tier-4 runs (`no_*_bc_s2`, `no_*_bc_s3`) were packed about a minute after they started (0–31k steps), so they are still outstanding. Colleague PC: i7-13700F, 24 threads, 8 runs in parallel, about 99 min per run.
- Colab results were not found locally. Decision (Bunmi): run Colab's 10 seed-3 runs (tiers 1–3) on the Mac instead: `run_queue.py run --tiers 1 2 3 --seeds 3 -n 4 --date 20261219`, started 07:28 UTC, log `training_logs/queue_mac_s3.out`. Seed 3 for tiers 1–3 is now Mac physics, not Linux.

### 2026-12-19: third machine (colleague's Windows PC) and new split
- `notebooks/colleague_runs.ipynb` (generated; Windows + WSL2 Ubuntu 22.04): one-time setup lines (xvfb, Webots R2027a .deb, Jupyter), then Run All: download bundle (gdown from a Drive link, or Windows Downloads), `.venv` via `colab_setup.sh`, speed test at 1/2/4(/6) runs picks N (capped by RAM), background queue with status every 10 min, results packed to the Windows Desktop as `go1_results_<UTC>.tar.gz` (runs, logs, `RUN_MANIFEST_colleague.csv`, `MACHINE_REPORT.json/.txt`: Windows version, CPU, cores, RAM, GPU, power plan, WSL kernel/distro, visible CPUs/RAM, Webots, throughput). Per-run `hardware.json` is written by the trainer as on the other machines.
- Split (42 runs): Mac 16 = seed 1 tiers 1–4 + `clean_bc_s2`, `clean_scratch_s2` (already started); Colab 10 = seed 3 tiers 1–3; colleague 16 = the other 12 seed-2 runs + tier-4 seed-3 runs (`no_*_bc_s3`). Seed 2 now spans two machines (Mac for clean_*, colleague for the rest), and seed 3's tier 4 differs from seed 3's tiers 1–3; record machine per run when aggregating.
- Mac and Colab queues replaced with these lists (running runs adopted, none restarted). New bundle `dist/go1_colab_20261219T114522Z.tar.gz` (includes the notebook and the new queue; excludes `RUN_MANIFEST*`).
- Disk watcher (`training_logs/disk_watch.log`, 3 h) after another near-full disk at 10:46 UTC (0.6 GB free), then 25 GB free again.

### 2026-12-19: Mac crashes, queue retries
- `clean_bc_s1` (363k steps) and `clean_bc_s2` (146k) stopped: Webots exited 1 with the trainer still running, no Python traceback. The system log shows APFS `ENOSPC` (disk full) from the trainer and Webots at both crash times (09:27:59, 09:48:12 UTC). 28.8 GB was free afterwards; what filled the disk briefly is not found (no large new files). Checkpoints intact (resume loses < 20 480 steps).
- `run_queue.py`: retries 2 → 20; a failed run is relaunched at the front of the queue, not the back; runs whose `launch_run.sh` is alive are adopted (watched, not started twice); free disk checked every 10 min, warning under 5 GB. Tested offline with a fake launcher.
- Old Mac queue process stopped (its 4 runs kept running) and replaced; new queue adopted all 4, crashed runs resume next. Colab still runs the old queue (2 retries).

### 2026-12-19: WP9 smoke tests, Colab run, training started
- `scripts/smoke_all.sh` runs HANDOVER §10 tests 1–9 in order plus the offline checks (observation, trainer, BC, metrics); outputs only to `training_logs/smoke_<UTC>/`.
- Result (Mac): all pass. Webots R2027a headless; 488.9 steps/s for one instance (reference 150.5 / 129.0); degradation 12 conditions × 2 modes; fresh BC seed 1: expert sanity 3.11 m forward, held-out loss 1.7e-4, rollout 5/5 no falls, 15.5–15.9 m; 20k PPO kill + resume; eval suite 5 eps/condition on all four worlds.
- Test 3 uses the expert's 180-step (5.8 s) forward check, not 10 s. Test 3 and 5+6 first showed FAIL because the checker read stage logs that are not kept in the output folder; the BC run itself passed (`bc_record.json`), and the checker now reads the record.
- Colab: driven through colab-mcp (needs Chrome; Safari blocks the page's local connection). Runtime has 2 CPUs, 12 GB. Webots runs headless as root under xvfb. Setup needs `MPLBACKEND=Agg` (Colab's inline backend breaks the .venv's matplotlib). Throughput 145.0 steps/s (1 instance), 108.8 per instance / 217.6 aggregate (2): N = 2. Drive sync every 5 min to `MyDrive/go1/runs/`.
- Training started 08:50 UTC: Mac `run_queue.py run --tiers 1 2 3 4 --seeds 1 2 -n 4` (28 runs, log `training_logs/queue_mac.out`); Colab seeds 3, N = 2 (14 runs). 2.5M steps per run: about 3 h per run on the Mac (~21 h for 28 runs), about 6.4 h per run on Colab (~45 h for 14; resumes from Drive after a recycle).
- Started with SD-03/SD-04 as proposed and OI-28/OI-29 kept as is (matching past runs).

### 2026-12-19: WP7 launcher and parallel queue

- `scripts/launch_run.sh <run_id>`: one headless Webots run of `worlds/train.wbt` (macOS app with `--minimize`; Linux `xvfb-run -a` when there is no DISPLAY), 48 h timeout, log per launch in `runs/<id>/webots_<UTC>.log`. Writes `controllers/{go1_train,go1_eval,go1_bc}/runtime.ini` pointing at `.venv/bin/python3` (OI-24); gitignored because the path is per machine.
- `scripts/run_queue.py run --tiers ... -n N`: builds run ids from `configs/tiers.json` (inits per tier, condition order, checked against each condition file's `tier`) and `configs/seeds.json`; reuses an existing run folder so a re-queued run resumes; skips runs whose `run_record.json` says completed; relaunches failures up to `--retries` (2). Queue log in `training_logs/queue_<UTC>.log`. Tiers 1–5 = 43 runs. Named `run_queue.py` (not `queue.py`) so it does not shadow the stdlib `queue` module.
- `scripts/run_queue.py throughput`: combined/BC, 20 480 steps per instance, temp config/runs/manifest/log dirs. All 7 runs completed; logs clean.

| Parallel | Steps/s per instance | Aggregate steps/s | Wall incl. startup |
| --- | --- | --- | --- |
| 1 | 662.6 | 662.6 | 45 s |
| 2 | 374.5 | 749.1 | 70 s |
| 4 | 228.4 | 913.8 | 105 s |

- Eval runs now log like training runs: `utils/eval/suite.py` writes `eval_start`, one `eval_cond` per condition (survival, completed, forward distance, wall time) and `eval_end`/`eval_failed` to `training_logs/training_progress.{txt,jsonl}` and `<eval out>/progress.jsonl`, under the name `<run folder>:eval_<world>` (e.g. `bc/bc_s1:eval_flat`). `scripts/run_eval.sh` keeps one Webots log per launch (`<out>/<world>_<UTC>.log`) instead of overwriting `<world>.log`. Smoke run (E0_clean, 2 episodes) logged all three events.
- At 4 parallel, a 2.5M-step run takes about 3.0 h. All 43 runs (110M steps) take about 33 h; tier 1 (12 runs) takes about 9 h. **N = 4 on the Mac** (H7, decided 2026-12-19).
- Colab offload prepared, not yet run: `scripts/pack_for_colab.sh` (working tree + BC checkpoints, 21 MB, to `MyDrive/go1/go1_colab.tar.gz`), `scripts/colab_setup.sh` (Webots R2027a .deb, xvfb, uv Python 3.10 `.venv`, CPU torch), `notebooks/colab_runs.ipynb` (unpack, set up, restore runs from Drive, 5-min sync to Drive, throughput test, background queue). `run_queue.py run --seeds` splits machines by seed so the machine is balanced across conditions. Colab writes `RUN_MANIFEST_colab.csv`; merging it into `RUN_MANIFEST.csv` is still to do. Untested: Webots running as root under xvfb on Colab, and Colab's steps/s.

### 2026-12-19: BC-only results on the frozen suite (v2), seeds 1–3, 50 episodes each
| Condition | Survival | Completion | Forward m (seed range) | Power W | CoT |
| --- | --- | --- | --- | --- | --- |
| E0 clean | 1.00 | 0.00 | 4.54 (4.48–4.67) | 45.9 | 0.79 |
| E1 hardware | 1.00 | 0.00 | −0.06 (−0.33–0.18) | 31.6 | – |
| E2 μ 0.6 / 0.4 / 0.2 / 0.1 | 1.00 | 0.06 / 0.25 / 0 / 0 | 4.80 / 4.95 / 4.46 / 1.30 | 39 / 31 / 23 / 24 | |
| E3 combined | 1.00 | 0.00 | 0.63 (−0.44–1.64) | 21.1 | – |
| Push 120 N lateral | 0.70 | 0.00 | 3.30 | 45.8 | |
| T1 laterite / T2 debris / T3 uneven | 1.00 / 0.98 / 0.89 | 0 / 0.21 / 0 | 4.71 / 4.54 / 3.40 | 34 / 36 / 47 | |
| 30 s / 60 s | 1.00 | 0.24 / 0.09 | 13.8 / 27.6 | 46 | 0.78 |
- BC walks at its expert's 0.45 m/s and stays up on every flat condition, but makes no progress under hardware degradation (E1, E3): torque 0.7 plus latency stops the gait. Completion is near 0 because 10 s at 0.45 m/s is just under the 5 m gate (OI-37). 30 % of lateral pushes cause a fall; T3 causes 11 % falls (all tilts).
- Slip per metre is now undefined below 0.5 m forward (it diverged for E1/E3); recomputed in the stored results. Slip speed: E0 0.13 m/s, E1/E3 0.16–0.21 m/s.

### 2026-12-19: previous training runs read
- `training_runs/` (85 folders) holds the original runs: the paper's π_C, π_D and the 5M reward-exploitation run, all seed 42, 2.5M steps, on the pre-fix robot. Summary in `docs/PREVIOUS_RUNS.md`.
- Every paper number traced to its evaluation file; the clean 18.17 m used 1000-step episodes (OI-21 confirmed).
- Found: exploitation penalty values 0.16 (power) and 0.035 (torque), which the repo code cannot set (OI-25); π_C debris row copied from the uneven row (OI-38); slip printed as % but is a ratio (OI-39); evaluation spread as large as the reported gap (OI-40).
- OI-25 decided (Bunmi): tier 5 uses 0.16 / 0.035, no pilot. Added `configs/conditions/exploit.json` (combined, 5M) and the two reward weights as env settings; condition files can now carry env and training overrides. Config check: exploit resolves to 0.16 / 0.035 / 5M, other conditions unchanged.

### 2026-12-18: WP6 frozen evaluation suite
- Suite in `configs/eval_suite.json` (EV-11 to EV-17): E0, E1, E2 (0.6/0.4/0.2/0.1), E3, lateral push, T1 laterite, T2 debris, T3 uneven, 30 s and 60 s on a new 100 m floor. 50 seeds, deterministic; stochastic pass via `GO1_EVAL_ACTIONS`.
- Decisions (Bunmi): seeded start yaw and joint offsets with a full world reset (yaw ±0.1 rad, narrowed from ±0.3 for the 5 m-wide floors); long tests in `eval_long.wbt`; push 120 N lateral 96 ms at 3 s; completion = no fall, ≥ 5 m forward, ≤ 0.5 m off the line.
- 27 metrics with written definitions in `utils/eval/metrics.py`; raw per-step CSV and per-episode CSV per condition. Offline check `scripts/check_metrics.py` passes; it caught the debounce lag inflating stance slip (slip now uses raw contact).
- Smoke (BC s1, 2 episodes): all worlds run, terrain friction read back (0.3/0.5/0.8), a condition rerun alone matches to 2.6e-11. BC E0: 4.5–4.8 m in 10 s, no falls; E1 and E3: no forward progress (−0.8 to −0.1 m).
- New: OI-33 (fixed), OI-34 (training floor shorter than a training episode), OI-35 (fall height on uneven terrain), OI-36 (slip at foot centre), OI-37 (completion gate vs BC pace).
- Follow-up (Bunmi): OI-34 flat floors lengthened to 100 m × 10 m (training world included); OI-35 closed, all 13 T3 falls of BC s1–s2 are tilts, none from the height test; OI-36 slip now from contact points (net step displacement of the foot material at the contact, zero for rolling; an instantaneous-velocity version overcounted chatter); OI-37 gate kept. Long tests moved to `eval_flat.wbt` (suite v2). Old BC results kept in `runs/bc/bc_s*/eval_superseded_suite_v1/`; BC suite rerun.

### 2026-12-18: disturbance during BC collection; WP5 done
- `collection.disturbance` (`configs/bc.json`, on): smoothed noise on the executed command only (turn noise SD 0.2 on the steering command, per-joint action noise SD 0.05, Ornstein-Uhlenbeck, τ 0.5 s, reset each episode, generator seeded from `bc_data`). The label stays the expert's clean action, so the data contains the expert's heading corrections. Offline check added.
- Found: the training env runs in direction-command mode, where `success` is always False, so BC rollouts can never "reach the target". The earlier BC successes only happened because of the flag bug. BC is now judged by trunk distance forward, distance off the line and final heading (in `bc_record.json`).
- Sweep on seed 1 (turn 0.2/0.4 × action 0.05/0.10): every setting made the BC policy walk straight, ~15 m in 32 s. Stronger noise made the expert fall in collection (up to 15 of 23 episodes). Chosen: turn 0.2, action 0.05.
- WP5 final, seeds 1–3, BC-only rollout (training env, clean, 32 s): forward 13.1–15.5 m (expert pace 0.48 m/s ≈ 15.4 m), off the line 0.1–3.2 m, final heading within 12°, no falls. Without disturbance: seed 1 −3.9 to 0.1 m and up to 118°, seed 3 1.3–5.9 m. Held-out loss 1.5–2.2e-4 (was 2–7e-5; noisier data).

### 2026-12-18: heading correction for the expert trot (fixed worlds)
- `heading_turn()` + `turn` in `get_unitree_trot_reference`: heading hold by differential stride, like a yaw command in Unitree's controller. turn = clip(−kp·yaw error, ±0.5); left legs stride (1 − turn)·L, right legs (1 + turn)·L. Yaw error from the clean observation vs the episode's start yaw. Config `collection.heading_correction` (`kp` 1.0, `kd` 0, `max_turn` 0.5). Holds heading only; no steering back to the line (BC cannot observe position). Webots viewer: `GO1_BC_STAGE=play` (labels show trunk vs Robot-node gap).
- Gain sweep (seed 1, expert only): kp 0 → 0/9 reach target, 9.7 m off the line at episode end, 0.50 m/s; kp 1 → 34/34, 0.15 m off, 0.48 m/s; kp 2 → 32/32, 0.09 m, 0.45 m/s; kp 4 → 29/29, 0.07 m, 0.41 m/s, more clipping. Chosen kp 1.
- WP5 with kp 1, seeds 1–3: expert reaches the target in 34/34, 35/35, 16/20 episodes (seed 3: 4 truncations), 0.48 m/s. BC held-out loss 2–7e-5. BC-only rollout: 0/15 reach the target. Seed 2 walks 10–14 m forward but 0.5–2.6 m off the line; seed 3 1.3–5.9 m forward; seed 1 turns up to 118°, one fall. BC copies the expert well on held-out data but does not hold heading on its own.
- Possible next step for BC: perturb the executed actions during collection (noise injection) so the closed-loop expert's corrections appear in the data. DAgger does not fit directly, because the expert's action depends on its clock phase, not only on the state.

### 2026-12-18: two bugs found while improving BC; WP5 rerun on the fixed worlds
- **BC rollout env was misconfigured** (my WP5 code): flags were written as `"true"`, Go1Env reads `"1"`, so BC rollouts ran with contact sensors, the direction command and target guidance off. Fixed (same formatter as the trainer); offline check added. The trainer was not affected. Every BC rollout result above, including the 25 kg 5/5, is invalid.
- **Robot root 353 m below the trunk in every world since the initial commit (OI-31)**: the env's position, distance, success and height all came from that root. The 25 kg setup's frozen roll and pitch came from the 12 kg hanging on a 353 m rigid link. Fixed in all 13 worlds (root at the trunk, trunk mass split between root and trunk, spawn 0.34 m). All expert and BC comparisons in the two entries below were run on the broken world and are invalid.
- Push check on the fixed world: 12 N for 2 steps gives a peak 0.008 m/s on a standing robot, 120 N 0.19 m/s, 400 N 1.5 m/s with 0.9 m slide; trunk and root pushes now equal.
- WP5 rerun (`unitree_foot`, episode starts recorded): the expert walks stably (roll/pitch SD 0.03/0.017 rad) at 0.49–0.50 m/s along the start heading but veers (yaw SD 0.15–0.20 rad) and never reaches the 5 m target within 0.35 m (9/9 episodes truncated at 1400 steps). BC copies it closely (held-out loss 1–2e-5); BC rollouts: seed 2 forward 1.4–6.7 m, seeds 1 and 3 backward 0.3–3.4 m, no successes.
- Next: give the expert heading feedback (Unitree's controller has balance and yaw feedback); a closed-loop expert also gives BC correction labels (e.g. DAgger).

### 2026-12-18: Unitree-style expert trot (OI-30 trial)
- New expert option `unitree_foot` (`bc_pipeline.get_unitree_trot_reference`): foot-space trot after Unitree's `unitree_guide` (period 0.45 s, stance ratio 0.5, diagonal pairs, cycloid swing 0.08 m high; step 0.18 m = 0.8 m/s × 0.225 s), converted to joint angles with Go1 leg geometry (0.213 / 0.213 m, checked against the world and `go1.urdf`). Open loop: Unitree's balance feedback is not reproduced. Selected by `collection.expert` in `configs/bc.json` (default still `joint_sine`). The collection summary now records the expert's own episode outcomes and speed.
- Trials in Webots, 13.1 kg robot, seeds 1–3, output in `runs/bc_trial/`:

| Expert | Warm-up skipped per episode | Expert success | Expert speed (m/s) | Yaw SD (rad) | Steps clipped | BC rollout success (of 15) | BC mean distance (m) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| joint_sine | 120 steps | 40–46 % | 0.87–1.22 | 1.48–1.64 | 62 % | 9 | 0.6 to 4.9 |
| unitree_foot | 120 steps | 83–87 % | 0.72–0.74 | 0.02–0.03 | 17 % | 3 | −16.7 to 7.5 |
| joint_sine | 0 | 41–65 % (1 fall) | 0.24–1.48 | – | – | 10 | 2.2 to 4.3 |
| unitree_foot | 0 | 91–100 % | 0.78–0.79 | – | – | 8 | −0.5 to 1.5 |

- The Unitree-style expert walks far better (near the 0.8 m/s command, almost no yaw, few clipped steps). BC fits it closely (held-out loss ~4e-6) but the closed-loop BC policy is weak. It is not the training env's 0.3 rad clip: rollouts at 0.45 rad gave the same result. Recording the first 120 steps of each episode removed the backward runaway (BC never saw a start from standing before); BC still reaches the target in only 2–3 of 5 episodes per seed.
- Not decided: which expert, whether to record episode starts, and whether ~50 % BC success is enough for a PPO initialisation.

### 2026-12-18: robot mass corrected, WP5 rerun
- Checked against Unitree's `go1.urdf`: every part mass and inertia in the worlds matches; the root `mass 12` (identity inertia) does not exist in the URDF. BC plot (`scripts/plot_bc_data.py`) showed roll and pitch almost frozen on the 25 kg robot.
- Root `physics` replaced in all 13 worlds by a near-massless body (0.001 kg, inertia 1e-4). Removing it entirely makes the robot static in Webots. Mass check: 13.1 kg, no inertia warning. Offline checks: PASS.
- WP5 rerun (old outputs in `runs/bc_25kg_20261218/`): the robot now rolls and pitches realistically, but the trot tuned for 25 kg is unstable at 13.1 kg (spinning, long foot gaps, 62 % of steps clipped); BC-only rollout reaches the target in 3–4 of 5 episodes per seed. Logged as OI-30. WP5 is back to in progress until the trot is retuned or the data accepted.

### 2026-12-18: WP5 BC data and BC checkpoints
- `configs/bc.json`: the BC recipe (trot, collection, training, rollout) taken from the old collect and train controllers; hash stored with every BC output.
- Collection (`bc_pipeline.collect_reference_trajectory`) now saves per step: observation, reference action, executed action, push flag, push magnitude, time since push, episode id, step in episode, clip ratio. The env returns `executed_action` in the step info (after every clip and the torque scaling). Push RNG = `bc_data` stream. Records exactly 10 000 steps (before, per-reset warm-ups made the dataset smaller).
- BC training: whole trajectories held out (20 % of episodes), held-out loss every epoch, seed from the `bc_training` stream (init, split, minibatch order), network from `base.json`.
- `utils/experiment/bc.py` + controller `controllers/go1_bc` (world `worlds/bc.wbt`) + `scripts/run_bc.sh <seeds>`: collect and train, then a separate Webots launch for the BC-only rollout. Output `runs/bc/bc_s<seed>/` (dataset, `go1_bc_policy.zip`, `.meta.json`, `bc_record.json`), the path the trainer already reads.
- Offline check `scripts/check_bc.py` (stand-in env): 27 checks. Result: PASS. Earlier checks rerun: PASS.
- Webots R2027a, seeds 1–3 (~25 s each): 10 000 samples, 16–20 trajectories, ~115 push events. Executed ≠ reference on 34.4 % of steps (39–49 % of pushed steps), all from the residual clip; mean difference 0.028, max 0.12 (normalised). Final BC loss train 4–5e-5, held-out 3–10e-5. BC-only rollout (training env, clean, deterministic, first 5 eval seeds): 5/5 reach the 5 m target for every seed, ~425 steps. Real checkpoints load strictly into the trainer's PPO.
- Push check (`training_logs/bc_push_check_*.json`): pushing the root `Robot` node works (it has physics, OI-27), so the original push target is kept. But 12 N moves the standing robot by only 0.03 m/s (OI-28).
- New open items: OI-28 (BC pushes are tiny), OI-29 (collection clip 0.45 vs training 0.3).
- BC-only rollout on the full frozen eval suite is left to WP6.

### 2026-12-18: WP4 unified trainer
- `configs/base.json`: frozen recipe (env vars, k_c, every PPO value explicit, 2.5M budget, checkpoint interval, BC checkpoint path per seed). Speed target fixed at 0.8 (OI-12). `configs/conditions/*.json`: the 12 conditions, only degradation factors differ.
- `utils/experiment/config.py`: run id `<condition>_<bc|scratch>_s<seed>_<date>` → resolved config (base + condition + seed) and env vars.
- `utils/experiment/trainer.py` + thin controller `controllers/go1_train` (world `worlds/train.wbt`). Reads `GO1_RUN_ID`; same PPO for both inits; BC init loads the weights of `runs/bc/bc_s<seed>/go1_bc_policy.zip`; resumes from checkpoints (WP3); stops at exactly the target; final model in `runs/<id>/checkpoints/final`.
- k_c: scaled terms in `config.json`; the step and episode where k_c reaches 1.0 go to `run_record.json` (`kc_reached_end`) and the progress log.
- BC stage time recorded separately (`bc_stage` in `run_record.json`, `bc_stage_s` in the manifest); BC training now writes `<checkpoint>.meta.json` with its wall time.
- Check `scripts/check_trainer.py` (offline, stand-in env): 30 checks incl. PPO values = SB3 2.7.1 defaults (closes OI-15), exact stop, BC weights loaded, same seed → same initial weights across conditions. Result: PASS.
- Webots R2027a run (`combined`, scratch and BC with a fake BC checkpoint, 6000-step test budget): both stop at exactly 6000, BC weights load into the 34-D env, k_c reach logged, ~510–525 steps/s. Result: PASS, `training_logs/trainer_check_20261218_182602.json`.
- Old trainers `go1_train_ppo_from_bc`, `go1_train_ppo_base` left in place as reference (OI-16).
- Noticed: training episodes last 1001 steps with `MAX_EPISODE_STEPS 1000`; not changed.

### 2026-12-18: WP3 seeding and run records
- `utils/experiment/seeding.py`: one base seed → named streams (network_init, ppo_sampling, env_randomisation, bc_data, bc_training, evaluation) via `SeedSequence(base, spawn_key=crc32(name))`, so adding a stream never shifts the others and conditions with the same seed are paired. PPO is built with `seed=None`; SB3's own seeding would reseed the env from the PPO seed.
- `configs/seeds.json`: base seeds 1, 2, 3 (tier 5: 1) and 50 fixed evaluation episode seeds. Proposed; confirm before training (SD-03, SD-04).
- `utils/experiment/run_record.py`: run id `<condition>_<init>_s<seed>_<YYYYMMDD>`; `runs/<run_id>/` with `config.json` (+ hash, resume refused if it changes), `hardware.json` (CPU, cores, RAM, peak RSS of the controller, OS, Webots/Python/package versions, headless flag, hashed machine id, git commit and dirty flag), `run_record.json` (one segment per process lifetime); `RUN_MANIFEST.csv` row upserted under a file lock. A segment killed without a clean exit is closed as interrupted at the next start and logged to the progress log.
- `utils/experiment/resume.py`: checkpoint = model + VecNormalize (if used) + python/numpy/torch RNG + env state (degradation RNG, `episode_count` that drives the speed and penalty curricula) + step count; taken right after a PPO update so no partial rollout is lost. `train_resumable()` starts or resumes from `checkpoints/latest.json`. A resumed run restarts the current episode, so it is equivalent but not bit-identical to an uninterrupted one.
- `Go1Env`: `set_degradation_rng`, `get_resume_state`, `set_resume_state`. Metric CSVs and `monitor.csv` now append on resume. `build_ppo_callbacks` can drop SB3's checkpoints.
- `requirements.lock.txt`: pinned 3.10 environment (OI-24).
- Smoke test `scripts/smoke_resume.py`: 20k-step run SIGKILLed after the 8 192-step checkpoint, then resumed. Stand-in env: PASS. Real Go1Env in Webots R2027a (`controllers/go1_smoke_resume`, `worlds/smoke_resume.wbt`): PASS, resumed at 8 192, completed at 20 480, ~600 steps/s single instance.
- Note for WP4: with n_steps 2048 SB3 stops at the first rollout boundary past the target (2.5M → 2 500 608); decide how to get exactly 2.5M.

### 2026-12-18: WP2 observation and timestep
- Every world re-saved by Webots R2027a itself (`scripts/upgrade_worlds.sh` with the new `controllers/go1_save_world`, which saves before the first step). Changes: version header, number formatting, default fields dropped, float rounding below 1e-7; no node moved. Webots drops `#` comments on save, so the terrain worlds lost their section comments.
- `basicTimeStep 32` set in every world's `WorldInfo`. Webots omits it on save because 32 is its default, so the script adds it back.
- New `utils/envs/observation.py`: the 34-D layout (order, device, units, degradation per block), joint and sensor names, `assert_observation`, `assert_timestep`. `Go1Env` reads `basicTimeStep` at start-up, stops if it is not 32 ms, prints it and returns it in the reset `info`; it asserts every observation.
- BC pipeline: collection checks and saves the observation labels with the dataset; BC training refuses a dataset whose size or order differs from the env.
- `docs/OBSERVATION_MAPPING.md` generated from the code.
- Unit check `scripts/check_observation.py` (offline): layout, env build order, BC checks, R2027a header and timestep in every world, mapping doc up to date. Result: PASS.
- Runtime check in R2027a (`controllers/go1_check_observation`, `worlds/check_observation.wbt`): timestep 32 ms; in a clean episode every block equals its device reading exactly; with IMU noise and bias on, roll/pitch/yaw change (up to 0.16 rad) and the gyro does not. Result: PASS, `training_logs/observation_check_20261218_113300.json`.

### 2026-12-17: OI-27 robot mass checked at runtime
- New check controller `controllers/go1_check_mass` and world `worlds/check_mass.wbt`. Reads every body's mass from Webots at runtime; also a rough free-fall push estimate.
- Result: 25.1 kg simulated. The root `Robot` node has its own `mass 12` (no inertia, so Webots uses identity inertia) on top of the real part masses (13.1 kg). Present in all seven worlds since the initial commit, so all past runs used a robot about twice as heavy as a Go1.
- Decision: keep the root `physics` as is (see section 2).
- Decision: OI-26 kept as is.

### 2026-12-17: OI-11 friction check in Webots R2027a (PASS)
- New check controller `controllers/go1_check_friction` and world `worlds/check_friction.wbt` (copy of `world.wbt` with that controller). Sets each friction value through the WP1 code, reads it back from WorldInfo, then pushes the standing robot forward for 2 s and measures the slide. Labels on screen show each value and result.
- Result: every value (off, 1.0, 0.6, 0.4, 0.2, 0.1, three sampled) read back exactly; turning friction off restored 0.8. With a 120 N push the robot held (3 mm) at μ ≥ 0.4 and slid 7.0 m at 0.2, 10.7 m at 0.1, 5.8 m at a sampled 0.23. At 400 N the slide rose steadily from 11 m (μ 1.0) to 43 m (μ 0.1). Friction now changes the physics.
- The first attempt pushed the root `Robot` node, which has no physics; the push now goes to the `trunk` body.
- Created `.venv` with Python 3.10 (the pinned version) and SB3 2.7.1 (matches the register); Webots finds it through `PATH`.
- New open item OI-27: robot mass in the world file looks like ~25 kg (real Go1 ~12 kg), to confirm.
- Note: Webots windows started with `--no-rendering` show a black view; this is expected for headless runs.

### 2026-12-17: training progress log
- Added `utils/logging/progress_log.py`. Every PPO run writes start, progress every 10 000 steps (steps, %, steps/s, ETA, episodes, mean reward and length, losses), end, or interrupted (process exit or SIGTERM) to its own `progress.jsonl` and to the shared `training_logs/training_progress.{txt,jsonl}`.
- BC training (`train_bc_from_dataset`) logs start, every epoch's loss and end to the same files.
- Wired into `build_ppo_callbacks`, so both existing trainers use it with no other change.
- Tested on a short CartPole PPO run (not yet on Go1 in Webots).

### 2026-12-17: WP1 per-factor degradation model
- New `utils/envs/degradation.py`: five independent factors (torque, latency, IMU noise, IMU bias, friction); `sample` mode for training (uniform per episode) and `fixed` mode for evaluation; the 12 attribution conditions (`clean`, `combined`, `hw_only`, `fric_only`, `T`, `L`, `N`, `B`, `no_T`, `no_L`, `no_N`, `no_B`).
- `Go1Env` takes a `degradation_spec`; otherwise reads `GO1_DEGRADATION_CONDITION`, `GO1_DEGRADATION_FACTORS` and `GO1_DEGRADATION_MODE`. The old `GO1_DEGRADATION_MODEL_ACTIVE` flag still works and turns on all five factors.
- Latency now uses an interpolated buffer. Gyro no longer perturbed.
- Friction now written to the `go1_foot`/`floor_mat` `ContactProperties` (fixes OI-11); restored to the world value when friction is off. The env raises if the friction factor is on and that contact pair is missing (all seven worlds have it).
- Degradation draws use the env's own `np.random.Generator` (seed from `GO1_DEGRADATION_SEED` or `reset(seed)`), not global `np.random`. WP3 will replace this with named streams.
- Every episode's values are logged in the step `info` and the reset `info` (`deg_*` keys).
- `scripts/smoke_degradation.py` (smoke test 4): checks 12 conditions × 2 modes × 200 episodes, latency interpolation, IMU and the legacy flag. Result: PASS.
- Found: the torque factor also scales the action amplitude in `step()`; logged as OI-26.
- Condition list taken from plan §5, since `GUIDELINE.md` is not in the repo; still to check against GUIDELINE.

### 2026-12-17: WP0, decisions and runtime checks
- Created `PARAMETER_REGISTER.md` and `OPEN_ITEMS.md` from the code at commit `2d3d251`.
- Settled decisions 1–7 (section 2).
- Runtime check in Webots R2027a: timestep is 32 ms; friction randomisation was a no-op in all past degraded runs (OI-11).
- Pinned Python 3.10 (`.python-version`, OI-24).

## 4. Open before training

- OI-10: nominal friction value.
- OI-28, OI-29, OI-30: BC push size, collection clip, expert trot at 13.1 kg (WP5).
- OI-18, OI-20: definitions for the randomisation baseline and clip-ratio threshold.

## 5. Next

1. Watch both queues (`training_logs/queue_mac.out`; Colab cell 8 / `MyDrive/go1/runs/`); restart Colab cells 1–5 and 7b after a runtime recycle.
2. Merge `RUN_MANIFEST_colab.csv` and `RUN_MANIFEST_colleague.csv` into `RUN_MANIFEST.csv` (still to build); unpack the colleague's results into `runs/`.
3. WP8 aggregation and figures on the first finished runs.
4. Record SD-03/SD-04 and OI-28/OI-29 as decided (kept as proposed) in the register and open items.
5. After the current experiment is done: train the third policy on clean-to-degraded hardware (OI-44), 3 seeds, exploratory.

- 2026-12-21: Figures restyled. Every panel now has a y-axis label. Seed dots replaced by bars (mean, ±1 SD error bars; Figs A, C, D-bottom), lines with ±1 SD bands (Figs B, D-top) and bars with 95% Welch CIs (Fig E). The terrain ablation is now a heatmap (policy × terrain, mean ± SD per cell, darker = better). Captions updated in MANUSCRIPT_main.tex (backup: MANUSCRIPT_main_before_figure_restyle.tex).

- 2026-12-21: Colleague tar go1_results_20261220T211254Z merged (training files for B/N/hw_only s3; nothing overwritten). Check: 14 conditions x 3 seeds + BC-only, all with final checkpoints; 16 eval conditions x >=20 episodes each, none missing. Re-aggregated: per-seed values identical to before (evals were already present). Figures and preview PDF rebuilt.
- 2026-12-21 (correction): Training-cost table (tab:cost) had excluded the six Intel seed-3 runs (B, L, N, T, hw_only, fric_only). Added their completed rows to RUN_MANIFEST.csv. Each crashed once and was resumed, so wall_s = logged segment-0 training time + segment-1 wall time, excluding the pause. Table now covers 42 runs (Intel: 22 runs, 1.6 h (1.4-1.7), 445 steps/s); manuscript text updated in 3 places (backup MANUSCRIPT_main_before_cost_update.tex).

### 2026-12-22: Reviewer items B5, B6, C1, C2, C4, C6, D1, D2, D6–D8, E1, E2, E4 in `sam_draft_main.tex`

- `scripts/tables_reviewer_extras.py` → `results/wp8/reviewer_extras/`: push, 30/60 s endurance, trajectory deviation, contact transitions, full contact ratio, Table-8 stride, foot-trajectory figure (seed 1, matched episode, E3). All from existing `episodes.csv`/`steps.csv.gz`; no new simulation.
- Stride: per-episode `stride_m` (distance / touchdowns per foot) equals the table's speed / frequency to 3 dp, so only the caption changed.
- Cost table corrected from logs: i7 22 runs (was 16), 445 (418–509) steps/s, 1.4–1.7 h; max concurrent runs 4 (Mac) and 8 (i7) from segment times; PyTorch 2.14.1; torch threads not set or logged.
- Backup: `~/Downloads/handover/sam_draft_main_before_reviewer_fixes.tex`.
