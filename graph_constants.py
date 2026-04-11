# graph_constants.py
# Single source of truth for all training and evaluation log paths.
# Update paths here and all graph generation scripts will pick them up.

# ── Training runs ──────────────────────────────────────────────────────────────
BC_RUN_DIR           = r"C:\Users\USER\Robotics\R1 Training\training_runs\run_bc_20260328_160926"

PI_C_TRAIN_DIR       = r"C:\Users\USER\Robotics\R1 Training\training_runs\run_clean_policy_from_bc_20260328_162902"
PI_D_TRAIN_DIR       = r"C:\Users\USER\Robotics\R1 Training\training_runs\run_degraded_policy_from_bc_20260402_221943"
PI_D_R1_TRAIN_DIR    = r"C:\Users\USER\Robotics\R1 Training\training_runs\run_deg_robust_r1_20260409_175127"
# PI_D_HISTORY_DIR   = r""  # fill after overnight run

# ── Flat terrain evaluations (M_D) ─────────────────────────────────────────────
PI_C_FLAT_EVAL       = r"...\evaluation_paper_summary_degraded_20260403_105422.json"
PI_D_FLAT_EVAL       = r"...\evaluation_paper_summary_degraded_20260403_103009.json"

# ── OOD terrain evaluations ────────────────────────────────────────────────────
PI_C_LATERITE_EVAL   = r"..."  # fill with actual path
PI_D_LATERITE_EVAL   = r"..."
PI_C_DEBRIS_EVAL     = r"..."
PI_D_DEBRIS_EVAL     = r"..."
PI_C_UNEVEN_EVAL     = r"..."
PI_D_UNEVEN_EVAL     = r"..."

# ── Stage 1 clean baseline (M_C) ───────────────────────────────────────────────
PI_C_CLEAN_EVAL      = r"..."  # Stage 1 evaluation in M_C

# ── Labels (used in plot titles and legends) ───────────────────────────────────
LABEL_PI_C           = "π_C (clean)"
LABEL_PI_D           = "π_D (degraded)"
LABEL_PI_D_R1        = "π_D R1 (energy-aware)"
LABEL_BASELINE       = "π_C in M_C"