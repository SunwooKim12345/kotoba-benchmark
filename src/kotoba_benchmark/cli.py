"""Command-line interface for kotoba-benchmark."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from kotoba_benchmark.config import Config


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def _coerce(value: str) -> Any:
    """Best-effort coerce a CLI string value to int/float/bool/None/string."""
    s = value.strip()
    lower = s.lower()
    if lower in {"true", "false"}:
        return lower == "true"
    if lower in {"null", "none"}:
        return None
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    return s


def _apply_overrides(data: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply `--override section.field=value` strings to a config dict."""
    for ov in overrides:
        if "=" not in ov:
            raise SystemExit(f"--override must be key=value, got: {ov}")
        key, _, raw_value = ov.partition("=")
        path = key.strip().split(".")
        target = data
        for part in path[:-1]:
            target = target.setdefault(part, {})
            if not isinstance(target, dict):
                raise SystemExit(f"--override path {key!r} collides with a non-dict value")
        target[path[-1]] = _coerce(raw_value)
    return data


def _load_config(args: argparse.Namespace) -> Config:
    if sys.version_info >= (3, 11):
        import tomllib
    else:  # pragma: no cover
        import tomli as tomllib

    config_path = Path(args.config).expanduser()
    if not config_path.exists():
        raise SystemExit(f"config file not found: {config_path}")

    with open(config_path, "rb") as f:
        data: dict[str, Any] = tomllib.load(f)

    if args.output_dir:
        data["output_dir"] = args.output_dir
    if args.wav_dir:
        data["wav_dir"] = args.wav_dir
    if args.progress is not None:
        data["progress"] = args.progress

    data = _apply_overrides(data, args.override or [])
    return Config.from_dict(data)


def _cmd_run(args: argparse.Namespace) -> int:
    config = _load_config(args)

    from kotoba_benchmark.pipeline import evaluate

    result = evaluate(config)

    print()
    print(f"Tag: {result.tag}")
    print(f"Output dir: {result.output_dir}")
    print(f"Summary: {result.summary_paths}")
    print()
    print("Scores:")
    metrics = result.summary["metrics"]
    printed = False
    for key in (
        "row_accuracy_mean",
        "row_fluency_mean",
        "row_conciseness_mean",
        "blaser2_qe_chunk_mean",
        "blaser2_qe_row_mean",
        "blaser2_speech_qe_chunk_mean",
        "median_latency_chunk",
        "median_first_chunk_latency_translate",
    ):
        value = metrics.get(key)
        if value is None:
            continue
        label = f"{key}_s" if key.startswith("median_") else key
        print(f"  {label}: {value}")
        printed = True
    if not printed:
        print("  no score metrics available")
    return 0


def _cmd_translate(args: argparse.Namespace) -> int:
    config = _load_config(args).model_copy(update={"stop_after": "translate"})

    from kotoba_benchmark.pipeline import evaluate

    result = evaluate(config)

    print()
    print(f"Tag: {result.tag}")
    print(f"Output dir: {result.output_dir}")
    print(f"Summary: {result.summary_paths}")
    print()
    print("Translate metrics:")
    metrics = result.summary["metrics"]
    print(f"  total: {metrics['n_total']}")
    print(f"  ok: {metrics['n_ok']}")
    print(f"  success_rate: {metrics['success_rate']}")
    print(f"  median_first_chunk_latency_s: {metrics['median_first_chunk_latency_s']}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    from kotoba_benchmark.pipeline import re_render_summary

    paths = re_render_summary(args.output_dir)
    print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))
    return 0


def _cmd_show_prompts(args: argparse.Namespace) -> int:
    from kotoba_benchmark._prompts import find_prompt

    pair_args = {"source_lang": args.source_lang, "target_lang": args.target_lang}
    align = find_prompt("align", **pair_args, version=args.version)
    evaluate = find_prompt("evaluate", **pair_args, version=args.version)
    print(json.dumps({"align": str(align), "evaluate": str(evaluate)}, indent=2))
    return 0


def _cmd_score_speech_blaser(args: argparse.Namespace) -> int:
    from kotoba_benchmark.stages.blaser2_speech import score_speech_blaser

    result = score_speech_blaser(
        source_audio_dir=args.source_audio_dir,
        target_audio_dir=args.target_audio_dir,
        output_dir=args.output_dir,
        source_lang=args.source_lang,
        target_lang=args.target_lang,
        model_name=args.model,
        batch_size=args.batch_size,
        device=args.device,
        show_progress=args.progress,
    )
    metrics = result["summary"]["metrics"]

    print()
    print(f"Output dir: {args.output_dir}")
    print("Summary:")
    for key, path in result["paths"].items():
        print(f"  {key}: {path}")
    print()
    print("Scores:")
    print(f"  n_total: {metrics['n_total']}")
    print(f"  n_scored: {metrics['n_scored']}")
    print(f"  blaser2_speech_qe_mean: {metrics['blaser2_speech_qe_mean']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="kotoba-benchmark",
        description="Speech-to-speech translation benchmark.",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_config_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("config", help="Path to a TOML config")
        p.add_argument("--output-dir", help="Override output_dir from config")
        p.add_argument("--wav-dir", help="Override wav_dir from config")
        p.add_argument(
            "--override",
            action="append",
            metavar="KEY=VALUE",
            help="Override config field (e.g. translate.url=wss://...). Repeatable.",
        )
        p.add_argument(
            "--progress",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Show progress bars (default: auto — on when stderr is a TTY).",
        )

    p_run = sub.add_parser("run", help="Run an evaluation from a TOML config")
    _add_config_args(p_run)
    p_run.set_defaults(func=_cmd_run)

    p_translate = sub.add_parser(
        "translate",
        help="Run only the translate stage (skip transcribe/align/score)",
    )
    _add_config_args(p_translate)
    p_translate.set_defaults(func=_cmd_translate)

    p_report = sub.add_parser(
        "report", help="Re-render summary files from a previous run's output_dir"
    )
    p_report.add_argument("output_dir")
    p_report.set_defaults(func=_cmd_report)

    p_prompts = sub.add_parser(
        "show-prompts",
        help="Print the prompt TOML paths kotoba-benchmark would use for a language pair",
    )
    p_prompts.add_argument("--source-lang", required=True)
    p_prompts.add_argument("--target-lang", required=True)
    p_prompts.add_argument("--version", default=None)
    p_prompts.set_defaults(func=_cmd_show_prompts)

    p_speech_blaser = sub.add_parser(
        "score-speech-blaser",
        help="Score existing source/target audio files with BLASER 2.0 speech QE",
    )
    p_speech_blaser.add_argument("--source-audio-dir", required=True)
    p_speech_blaser.add_argument("--target-audio-dir", required=True)
    p_speech_blaser.add_argument("--output-dir", required=True)
    p_speech_blaser.add_argument("--source-lang", required=True)
    p_speech_blaser.add_argument("--target-lang", required=True)
    p_speech_blaser.add_argument("--model", default="blaser_2_0_qe")
    p_speech_blaser.add_argument("--batch-size", type=int, default=8)
    p_speech_blaser.add_argument("--device", default=None)
    p_speech_blaser.add_argument(
        "--progress",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Show progress bars.",
    )
    p_speech_blaser.set_defaults(func=_cmd_score_speech_blaser)

    args = parser.parse_args(argv)
    _setup_logging(args.verbose)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
