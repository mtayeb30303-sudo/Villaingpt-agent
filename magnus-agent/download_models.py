from __future__ import annotations

import argparse
import fnmatch
import os
import shutil
from pathlib import Path

import yaml
from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "config" / "models.yaml"


def matches(filename: str, patterns: list[str]) -> bool:
    basename = Path(filename).name

    return any(
        fnmatch.fnmatch(filename, pattern)
        or fnmatch.fnmatch(basename, pattern)
        for pattern in patterns
    )


def build_plan(
    models: list[dict],
    only: str | None = None,
    pattern_override: str | None = None,
) -> list[dict]:
    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    plan = []

    for model in models:
        download = model.get("download", {})

        if not download.get("enabled"):
            continue

        if only and only.lower() not in model["id"].lower():
            continue

        patterns = (
            [pattern_override]
            if pattern_override
            else download.get("include", [])
        )

        print(f"Inspecting {model['repo']}...")

        try:
            info = api.model_info(
                model["repo"],
                files_metadata=True,
                token=token,
            )
        except Exception as exc:
            print(f"  ERROR: {exc}")
            continue

        files = []

        for sibling in info.siblings:
            if not matches(sibling.rfilename, patterns):
                continue

            size = getattr(sibling, "size", None)

            if size is None and getattr(sibling, "lfs", None):
                size = sibling.lfs.get("size")

            files.append({
                "filename": sibling.rfilename,
                "bytes": int(size or 0),
            })

        unknown = [
            item["filename"]
            for item in files
            if item["bytes"] == 0
        ]

        if unknown:
            try:
                details = api.get_paths_info(
                    model["repo"],
                    unknown,
                    token=token,
                )
                lookup = {
                    item.path: int(item.size or 0)
                    for item in details
                }

                for item in files:
                    if item["bytes"] == 0:
                        item["bytes"] = lookup.get(
                            item["filename"],
                            0,
                        )
            except Exception as exc:
                print(f"  Size lookup warning: {exc}")

        total = sum(item["bytes"] for item in files)

        plan.append({
            "model": model,
            "patterns": patterns,
            "files": files,
            "total_bytes": total,
        })

        print(
            f"  Selected {len(files)} files, "
            f"{total / 1_000_000_000:.2f} GB"
        )

    return plan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
    )
    parser.add_argument(
        "--dest",
        default=str(ROOT / "models"),
    )
    parser.add_argument("--only", default=None)
    parser.add_argument("--pattern", default=None)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--min-total-gb",
        type=float,
        default=100.0,
    )
    parser.add_argument(
        "--allow-under-100",
        action="store_true",
    )
    args = parser.parse_args()

    config = yaml.safe_load(
        Path(args.config).read_text(encoding="utf-8")
    )
    models = config.get("models", [])
    destination = Path(args.dest).resolve()
    destination.mkdir(parents=True, exist_ok=True)

    plan = build_plan(
        models,
        args.only,
        args.pattern,
    )
    total = sum(item["total_bytes"] for item in plan)
    total_gb = total / 1_000_000_000

    print()
    print(f"Planned download: {total_gb:.2f} GB")
    print(f"Destination: {destination}")

    free_gb = (
        shutil.disk_usage(destination).free
        / 1_000_000_000
    )
    reserve_gb = 15.0
    required_gb = total_gb * 1.05 + reserve_gb

    print(f"Free space: {free_gb:.2f} GB")
    print(f"Required with overhead: {required_gb:.2f} GB")

    if (
        total_gb < args.min_total_gb
        and not args.allow_under_100
    ):
        raise SystemExit(
            f"Selection is below the requested "
            f"{args.min_total_gb:.0f} GB. "
            "Use --allow-under-100 to override."
        )

    if free_gb < required_gb:
        raise SystemExit(
            "Insufficient free disk space. "
            f"Need approximately {required_gb:.2f} GB, "
            f"but only {free_gb:.2f} GB is available."
        )

    if not args.execute:
        print()
        print("Plan only. Re-run with --execute to download.")
        return

    token = os.environ.get("HF_TOKEN")

    for item in plan:
        model = item["model"]
        target = destination / model["id"]
        target.mkdir(parents=True, exist_ok=True)

        print()
        print(f"Downloading {model['repo']} -> {target}")

        snapshot_download(
            repo_id=model["repo"],
            local_dir=str(target),
            allow_patterns=item["patterns"],
            token=token,
        )

        print(f"Finished {model['repo']}")


if __name__ == "__main__":
    main()
