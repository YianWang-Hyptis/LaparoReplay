import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
from replay.viewer import options as viewer_options


def main():
    parser = argparse.ArgumentParser(description="Train, render and evaluate a sequence")
    parser.add_argument("-s", "--source_path", required=True)
    parser.add_argument("-m", "--model_path", required=True)
    parser.add_argument("--test-only", "--test_only", action="store_true")
    parser.add_argument("--disable_temporal_metrics", action="store_true")
    parser.add_argument("--benchmark", action="store_true", help="Measure full-video rendering FPS")
    viewer_options(parser)
    args = parser.parse_args()
    if args.test_only and args.benchmark:
        parser.error("--benchmark requires the video split")
    root = Path(__file__).resolve().parent
    if not args.test_only and not args.disable_temporal_metrics:
        weights = root / "submodules/RAFT/pretrained/raft-things.pth"
        sha = "fcfa4125d6418f4de95d84aec20a3c5f4e205101715a79f193243c186ac9a7e1"
        if not weights.is_file() or hashlib.sha256(weights.read_bytes()).hexdigest() != sha:
            parser.error(
                f"Install the official RAFT Things weights at {weights} or use --disable_temporal_metrics"
            )
    for script in ("train.py", "render.py", "metrics.py"):
        command = [sys.executable, str(root / script), "-m", args.model_path]
        if script == "train.py":
            command += ["-s", args.source_path]
            if args.viewer is not None:
                command += [
                    "--viewer",
                    str(args.viewer),
                    "--viewer-frame",
                    str(args.viewer_frame),
                    "--viewer-every",
                    str(args.viewer_every),
                ]
        elif args.test_only:
            command.append("--test-only")
        elif script == "render.py" and args.benchmark:
            command.append("--benchmark")
        elif script == "metrics.py" and args.disable_temporal_metrics:
            command.append("--disable_temporal_metrics")
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
