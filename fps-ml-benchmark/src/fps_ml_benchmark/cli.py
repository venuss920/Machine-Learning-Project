"""Command-line interface."""

import argparse

from .data import load_dataset
from .experiment import run_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark regression and regression-to-classification models."
    )
    parser.add_argument(
        "--dataset",
        choices=["fps", "california", "diabetes"],
        default="fps",
        help="Dataset to use.",
    )
    parser.add_argument(
        "--data-path",
        default="data/fps_benchmark.arff",
        help="Local ARFF path (required for --dataset fps).",
    )
    parser.add_argument("--target", default="FPS", help="Target column for the ARFF dataset.")
    parser.add_argument(
        "--mode",
        choices=["all", "regression", "classification"],
        default="all",
        help="Which experiment to run.",
    )
    parser.add_argument("--output-dir", default="outputs", help="Directory for metrics.")
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--random-state", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    X, y = load_dataset(args.dataset, args.data_path, target=args.target)

    print(f"Dataset: {args.dataset}")
    print(f"Features: {X.shape[1]} | Samples: {X.shape[0]}")
    print(f"Target: {args.target if args.dataset == 'fps' else y.name}")

    regression_results, classification_results = run_experiment(
        X,
        y,
        output_dir=args.output_dir,
        mode=args.mode,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    if not regression_results.empty:
        print("\\nRegression results (sorted by test RMSE):")
        print(regression_results.to_string(index=False))

    if not classification_results.empty:
        print("\\nRegression-to-classification results:")
        print(classification_results.to_string(index=False))

    print(f"\\nResults saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
