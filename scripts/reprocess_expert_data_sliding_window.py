from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _build_windowed_observations(observations: np.ndarray, window_size: int) -> np.ndarray:
    sample_count = int(observations.shape[0])
    windowed = [observations[i - window_size + 1 : i + 1] for i in range(window_size - 1, sample_count)]
    return np.stack(windowed, axis=0)


def _resolve_input_paths(input_path: Path | None, pattern: str) -> list[Path]:
    if input_path is not None:
        if input_path.is_dir():
            return sorted(input_path.glob(pattern))
        return [input_path]
    return sorted(Path().glob(pattern))


def _reprocess_dataset(
    dataset_path: Path,
    output_path: Path,
    window_size: int,
    output_format: str,
    overwrite: bool,
) -> tuple[int, int, tuple[int, ...], tuple[int, ...]]:
    if window_size < 2:
        raise ValueError("window_size must be >= 2")

    if dataset_path.resolve() == output_path.resolve() and not overwrite:
        raise ValueError("Output path equals input path. Pass --overwrite to allow in-place writes.")

    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file: {output_path}")

    dataset = np.load(dataset_path)
    try:
        if "observations" not in dataset.files or "actions" not in dataset.files:
            raise KeyError(f"Expected keys 'observations' and 'actions' in {dataset_path}")

        observations = np.asarray(dataset["observations"], dtype=np.float32)
        actions = np.asarray(dataset["actions"], dtype=np.float32)

        if observations.shape[0] != actions.shape[0]:
            raise ValueError(
                f"Mismatched sample counts in {dataset_path}: "
                f"observations={observations.shape[0]}, actions={actions.shape[0]}"
            )

        if observations.shape[0] < window_size:
            raise ValueError(
                f"Not enough samples in {dataset_path}: "
                f"need >= {window_size}, found {observations.shape[0]}"
            )

        stacked_window_obs = _build_windowed_observations(observations, window_size)
        aligned_actions = actions[window_size - 1 :]

        if output_format == "flatten":
            output_observations = stacked_window_obs.reshape(stacked_window_obs.shape[0], -1)
        elif output_format == "stack":
            output_observations = stacked_window_obs
        else:
            raise ValueError(f"Unsupported output_format: {output_format}")

        output_payload: dict[str, np.ndarray] = {
            key: dataset[key] for key in dataset.files if key not in {"observations", "actions"}
        }
        output_payload["observations"] = output_observations.astype(np.float32)
        output_payload["actions"] = aligned_actions.astype(np.float32)
        output_payload["sliding_window_size"] = np.array([window_size], dtype=np.int32)
        output_payload["sliding_window_flattened"] = np.array(
            [1 if output_format == "flatten" else 0], dtype=np.int32
        )
        output_payload["source_sample_count"] = np.array([observations.shape[0]], dtype=np.int32)
        output_payload["output_sample_count"] = np.array([output_observations.shape[0]], dtype=np.int32)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(output_path, **output_payload)

        return (
            int(observations.shape[0]),
            int(output_observations.shape[0]),
            tuple(observations.shape),
            tuple(output_observations.shape),
        )
    finally:
        dataset.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Reprocess expert trajectory datasets with a temporal sliding window. "
            "Converts Obs[t] -> Action[t] into [Obs[t-k+1], ..., Obs[t]] -> Action[t]."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("training_runs"),
        help=(
            "Input file or directory. If a directory is provided, --pattern is used to locate files. "
            "Default: training_runs"
        ),
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="run_traj_*/trajectory_data.npz",
        help="Glob pattern used when --input is a directory. Default: run_traj_*/trajectory_data.npz",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=3,
        help="Number of consecutive observations in each input window. Default: 3",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default="trajectory_data_window3.npz",
        help="Output filename for each processed dataset when not overwriting in place.",
    )
    parser.add_argument(
        "--output-format",
        choices=["flatten", "stack"],
        default="flatten",
        help=(
            "flatten: output observations as [samples, window * obs_dim]. "
            "stack: output observations as [samples, window, obs_dim]."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files. Use with --in-place to replace source datasets.",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Write converted data back into each source file path.",
    )

    args = parser.parse_args()

    input_path = args.input
    if input_path.is_dir():
        dataset_paths = _resolve_input_paths(input_path, args.pattern)
    else:
        dataset_paths = _resolve_input_paths(input_path, "")

    if not dataset_paths:
        raise FileNotFoundError(f"No trajectory datasets found for input={input_path} pattern={args.pattern}")

    converted = 0
    failed = 0

    for dataset_path in dataset_paths:
        output_path = dataset_path if args.in_place else dataset_path.with_name(args.output_name)
        try:
            in_count, out_count, in_shape, out_shape = _reprocess_dataset(
                dataset_path=dataset_path,
                output_path=output_path,
                window_size=args.window_size,
                output_format=args.output_format,
                overwrite=args.overwrite,
            )
            converted += 1
            print(
                "Converted "
                f"{dataset_path} -> {output_path} | "
                f"samples {in_count} -> {out_count} | "
                f"obs_shape {in_shape} -> {out_shape}"
            )
        except Exception as exc:
            failed += 1
            print(f"Failed {dataset_path}: {exc}")

    print(f"Done. converted={converted} failed={failed}")


if __name__ == "__main__":
    main()