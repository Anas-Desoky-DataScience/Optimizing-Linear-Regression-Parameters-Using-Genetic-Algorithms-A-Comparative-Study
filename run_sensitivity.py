"""Run one-factor-at-a-time GA sensitivity experiments."""
from __future__ import annotations
import argparse
from src.sensitivity import run_sensitivity


def main():
    parser = argparse.ArgumentParser(description="Run GA hyperparameter sensitivity analysis.")
    parser.add_argument("--dataset", choices=["synthetic", "diabetes"], default="synthetic")
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--output", default="results/sensitivity")
    parser.add_argument("--quick", action="store_true", help="Use smaller populations and fewer generations for a smoke test.")
    args = parser.parse_args()
    summary = run_sensitivity(args.output, args.dataset, args.runs, args.quick)
    print(summary.to_string(index=False))
    print(f"\nSensitivity outputs saved to: {args.output}")


if __name__ == "__main__":
    main()
