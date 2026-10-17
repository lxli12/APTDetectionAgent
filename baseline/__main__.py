"""基线统一入口：python -m baseline --system ocr_apt ..."""

import argparse
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser(description="Run a full-system baseline")
    parser.add_argument("--system", choices=["ocr_apt"], required=True)
    parser.add_argument("--dataset", choices=["CADETS_E3"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--protocol", choices=["normal_validation", "official"], required=True
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs/baselines.yaml",
    )
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("/root/autodl-tmp"))
    parser.add_argument(
        "--stage", choices=["all", "detect", "investigate"], default="all"
    )
    args = parser.parse_args()
    from baseline.ocr_apt.pipeline import run

    run(args, yaml.safe_load(args.config.read_text())[args.system])


if __name__ == "__main__":
    main()
