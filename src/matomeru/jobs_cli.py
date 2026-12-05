"""CLI entry point for the matomeru-jobs command.

Subcommands/flags:
- ``matomeru-jobs`` — the cron-driven pipeline run (phase 8e).
- ``matomeru-jobs probe <url>`` — read-only platform detection (8a).
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from matomeru.jobs.detect import detect_platform


def main(argv: list[str] | None = None) -> int:
    """Entry point for matomeru-jobs."""
    from matomeru.logging_setup import configure_logging

    configure_logging()
    parser = argparse.ArgumentParser(
        prog="matomeru-jobs",
        description="Job-search digest source for Matomeru.",
    )
    subparsers = parser.add_subparsers(dest="command")
    probe_parser = subparsers.add_parser("probe", help="detect the platform behind a careers URL")
    probe_parser.add_argument("url", help="careers site URL to probe")
    parser.add_argument("--config", help="path to matomeru.toml (default: MATOMERU_CONFIG or ./matomeru.toml)")
    parser.add_argument("--force", action="store_true", help="rerun an already-completed run for today")
    parser.add_argument(
        "--dry-run", action="store_true", help="validate configuration and print the run plan; no network, no state"
    )
    args = parser.parse_args(argv)

    if args.command == "probe":
        return _run_probe(args.url)
    if args.command is not None:
        parser.error(f"unknown command: {args.command}")
    return asyncio.run(_run_pipeline(args.config, force=args.force, dry_run=args.dry_run))


def _run_probe(url: str) -> int:
    """Detect the platform for one URL and print the result."""
    detection = detect_platform(url)
    print(detection.message)
    if detection.snippet:
        print()
        print(detection.snippet)
        return 0
    return 1


async def _run_pipeline(config_path: str | None, *, force: bool, dry_run: bool) -> int:
    """Load configuration and run the jobs pipeline."""
    from matomeru.config import ConfigError, load_app_config, load_runtime_config
    from matomeru.jobs.pipeline import run_jobs_pipeline

    try:
        app = load_app_config(config_path)
        runtime = load_runtime_config()
    except ConfigError as e:
        print(f"Configuration error: {e}", file=sys.stderr)
        return 1
    return await run_jobs_pipeline(app, runtime, force=force, dry_run=dry_run)


if __name__ == "__main__":
    sys.exit(main())
