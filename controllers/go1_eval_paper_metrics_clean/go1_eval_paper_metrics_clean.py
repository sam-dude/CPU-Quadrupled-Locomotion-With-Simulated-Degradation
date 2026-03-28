import runpy
import sys
from pathlib import Path


def main() -> None:
    script_path = (
        Path(__file__).resolve().parents[1]
        / "go1_eval_paper_metrics"
        / "go1_eval_paper_metrics.py"
    )

    # Webots treats each controller folder as an entrypoint.
    # This wrapper forces clean-environment evaluation defaults while
    # still allowing additional CLI args to be appended by the caller.
    sys.argv = [
        str(script_path),
        "--condition",
        "clean",
        "--force-clean-env",
        "--skip-config-gate",
        *sys.argv[1:],
    ]
    runpy.run_path(str(script_path), run_name="__main__")


if __name__ == "__main__":
    main()
