"""基线统一入口：python -m baseline --system ocr_apt ..."""

import argparse
from pathlib import Path


from apt_detection_agent.preprocessing.dataset import source_TRAIN, source_TEST
from apt_detection_agent.utils.configuration import load_yaml, project_paths, resolve_root_paths


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run a full-system baseline")
    parser.add_argument(
        "--system", choices=["ocr_apt", "orthrus", "velox", "nodlink"], required=True
    )
    parser.add_argument(
        "--dataset", choices=sorted(set(source_TRAIN) | set(source_TEST)), required=True
    )
    parser.add_argument(
        "--protocol", choices=["normal_validation", "official"], required=True
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs/baselines.yaml",
    )
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=project_paths()["data_root"])
    parser.add_argument(
        "--output-root",
        type=Path,
        help="Baseline products root (default: configured result/baseline)",
    )
    parser.add_argument(
        "--stage", choices=["all", "detect", "investigate"], default="all"
    )
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], help="Native baseline device"
    )
    parser.add_argument(
        "--cpu-threads", type=int, help="Native baseline CPU thread limit"
    )
    args = argparse.Namespace(**resolve_root_paths(vars(parser.parse_args(argv))))
    if args.cpu_threads is not None and args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    if args.system == "ocr_apt":
        if args.device or args.cpu_threads:
            parser.error("Configure OCR-APT model.gpu and cpu_threads in the YAML")
        from baseline.ocr_apt.pipeline import run
    else:
        from baseline.native_pipeline import run

    run(args, load_yaml(args.config)[args.system])


if __name__ == "__main__":
    main()
