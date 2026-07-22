"""Write an environment manifest without loading a model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from env_manifest import collect_manifest, write_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--prompt-data", type=Path)
    parser.add_argument("--model-path", type=Path, action="append", default=[])
    args = parser.parse_args()
    manifest = collect_manifest(
        experiment_id=args.experiment_id,
        project_root=args.project_root,
        config_path=args.config,
        prompt_path=args.prompt_data,
        model_paths=args.model_path,
    )
    write_manifest(args.output, manifest)
    print(f"Manifest written: {args.output.resolve()}")


if __name__ == "__main__":
    main()

