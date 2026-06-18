"""BLASER 2.0 QE scoring for source/target speech pairs."""

from __future__ import annotations

import html
import json
import statistics
from pathlib import Path
from typing import Any

from kotoba_benchmark._audio import SUPPORTED_AUDIO_EXTS
from kotoba_benchmark.stages.blaser2 import _blaser_model_name


_SPEECH_ENCODER_LANG = {
    "en": "eng",
    "ko": "kor",
    "ja": "jpn",
    "zh": "cmn",
    "es": "spa",
    "fr": "fra",
    "de": "deu",
}

_AUDIO_EXTS = SUPPORTED_AUDIO_EXTS | {".m4a"}


def _speech_lang(lang: str) -> str:
    return _SPEECH_ENCODER_LANG.get(lang, lang)


def _audio_id(path: Path, root: Path, *, strip_output_suffix: bool = False) -> str:
    rel = path.relative_to(root).with_suffix("")
    parts = list(rel.parts)
    if strip_output_suffix and parts:
        stem = parts[-1]
        if stem.endswith("_output"):
            stem = stem[: -len("_output")]
        parts[-1] = stem
    return "__".join(parts)


def _collect_audio_files(root: Path, *, strip_output_suffix: bool = False) -> dict[str, Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"audio directory does not exist: {root}")

    files: dict[str, Path] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in _AUDIO_EXTS:
            continue
        if any(part.startswith(".") for part in path.relative_to(root).parts):
            continue
        audio_id = _audio_id(path, root, strip_output_suffix=strip_output_suffix)
        files.setdefault(audio_id, path)
    return files


def find_speech_pairs(source_audio_dir: str | Path, target_audio_dir: str | Path) -> list[dict[str, Any]]:
    """Find source/target audio pairs by relative id.

    Target files named ``<id>_output.wav`` are matched back to source ``<id>.wav``,
    which is the naming convention used by the existing translate stage.
    """
    source_root = Path(source_audio_dir).expanduser().resolve()
    target_root = Path(target_audio_dir).expanduser().resolve()

    sources = _collect_audio_files(source_root)
    targets = _collect_audio_files(target_root, strip_output_suffix=True)
    paired_ids = sorted(set(sources) & set(targets))

    return [
        {
            "id": audio_id,
            "source_audio_path": str(sources[audio_id]),
            "target_audio_path": str(targets[audio_id]),
        }
        for audio_id in paired_ids
    ]


def score_blaser2_speech_pairs(
    source_paths: list[str],
    target_paths: list[str],
    *,
    source_lang: str,
    target_lang: str,
    model_name: str = "blaser_2_0_qe",
    batch_size: int = 8,
    device: str | None = None,
    show_progress: bool = True,
) -> list[float | None]:
    """Score source/target audio pairs with BLASER 2.0 QE."""
    if len(source_paths) != len(target_paths):
        raise ValueError(
            f"source_paths and target_paths must have the same length: "
            f"{len(source_paths)} != {len(target_paths)}"
        )
    if not source_paths:
        return []

    try:
        import torch
        from sonar.inference_pipelines.speech import SpeechToEmbeddingModelPipeline
        from sonar.models.blaser.loader import load_blaser_model
        from tqdm import tqdm
    except ImportError as exc:
        raise RuntimeError(
            "BLASER 2.0 speech QE requires sonar-space and torch. Install project "
            "dependencies with `pip install -e .` and ensure fairseq2 matches your torch build."
        ) from exc

    torch_device = torch.device(device) if device else torch.device("cpu")
    batch_size = max(int(batch_size or 1), 1)
    src_encoder = f"sonar_speech_encoder_{_speech_lang(source_lang)}"
    tgt_encoder = f"sonar_speech_encoder_{_speech_lang(target_lang)}"

    src_embedder = SpeechToEmbeddingModelPipeline(encoder=src_encoder, device=torch_device)
    tgt_embedder = SpeechToEmbeddingModelPipeline(encoder=tgt_encoder, device=torch_device)
    blaser = load_blaser_model(_blaser_model_name(model_name)).to(torch_device).eval()

    scores: list[float | None] = [None] * len(source_paths)
    batch_starts = range(0, len(source_paths), batch_size)
    total_batches = (len(source_paths) + batch_size - 1) // batch_size

    for start in tqdm(
        batch_starts,
        total=total_batches,
        desc="blaser2 speech",
        disable=not show_progress,
    ):
        end = start + batch_size
        src_batch = source_paths[start:end]
        tgt_batch = target_paths[start:end]

        src_embs = src_embedder.predict(src_batch, batch_size=len(src_batch)).to(torch_device)
        mt_embs = tgt_embedder.predict(tgt_batch, batch_size=len(tgt_batch)).to(torch_device)
        with torch.inference_mode():
            batch_scores = blaser(src=src_embs, mt=mt_embs).detach().cpu().reshape(-1)

        for idx, score_tensor in enumerate(batch_scores, start=start):
            scores[idx] = float(score_tensor.item())

    return scores


def score_speech_blaser(
    *,
    source_audio_dir: str | Path,
    target_audio_dir: str | Path,
    output_dir: str | Path,
    source_lang: str,
    target_lang: str,
    model_name: str = "blaser_2_0_qe",
    batch_size: int = 8,
    device: str | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Run speech-only BLASER scoring and write JSON/MD/HTML reports."""
    output_root = Path(output_dir).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    pairs = find_speech_pairs(source_audio_dir, target_audio_dir)
    if not pairs:
        raise FileNotFoundError(
            "No matching source/target audio pairs found. Target files may either "
            "use the same id as source files or the existing `<id>_output.wav` naming."
        )

    scores = score_blaser2_speech_pairs(
        [pair["source_audio_path"] for pair in pairs],
        [pair["target_audio_path"] for pair in pairs],
        source_lang=source_lang,
        target_lang=target_lang,
        model_name=model_name,
        batch_size=batch_size,
        device=device,
        show_progress=show_progress,
    )

    entries = []
    for pair, score in zip(pairs, scores):
        entries.append({**pair, "blaser2_speech_qe": score})

    numeric_scores = [entry["blaser2_speech_qe"] for entry in entries if entry["blaser2_speech_qe"] is not None]
    metrics = {
        "n_total": len(entries),
        "n_scored": len(numeric_scores),
        "n_failed": len(entries) - len(numeric_scores),
        "blaser2_speech_qe_mean": statistics.fmean(numeric_scores) if numeric_scores else None,
        "blaser2_speech_qe_min": min(numeric_scores) if numeric_scores else None,
        "blaser2_speech_qe_max": max(numeric_scores) if numeric_scores else None,
    }
    summary = {
        "source_lang": source_lang,
        "target_lang": target_lang,
        "source_audio_dir": str(Path(source_audio_dir).expanduser().resolve()),
        "target_audio_dir": str(Path(target_audio_dir).expanduser().resolve()),
        "model": model_name,
        "batch_size": batch_size,
        "device": device,
        "metrics": metrics,
        "entries": entries,
    }

    json_path = output_root / "speech_blaser_summary.json"
    md_path = output_root / "speech_blaser_summary.md"
    html_path = output_root / "speech_blaser_summary.html"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_render_markdown(summary), encoding="utf-8")
    html_path.write_text(_render_html(summary), encoding="utf-8")
    return {"summary": summary, "paths": {"json": json_path, "md": md_path, "html": html_path}}


def _fmt_score(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def _render_markdown(summary: dict[str, Any]) -> str:
    metrics = summary["metrics"]
    lines = [
        "# Speech BLASER 2.0 QE Summary",
        "",
        f"- source_lang: `{summary['source_lang']}`",
        f"- target_lang: `{summary['target_lang']}`",
        f"- model: `{summary['model']}`",
        f"- total pairs: {metrics['n_total']}",
        f"- scored pairs: {metrics['n_scored']}",
        f"- mean speech QE: {_fmt_score(metrics['blaser2_speech_qe_mean'])}",
        "",
        "| id | speech QE | source audio | target audio |",
        "|---|---:|---|---|",
    ]
    for entry in summary["entries"]:
        lines.append(
            "| "
            f"{entry['id']} | "
            f"{_fmt_score(entry['blaser2_speech_qe'])} | "
            f"`{entry['source_audio_path']}` | "
            f"`{entry['target_audio_path']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def _render_html(summary: dict[str, Any]) -> str:
    metrics = summary["metrics"]
    rows = []
    for entry in summary["entries"]:
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(entry['id']))}</td>"
            f"<td>{_fmt_score(entry['blaser2_speech_qe'])}</td>"
            f"<td><code>{html.escape(str(entry['source_audio_path']))}</code></td>"
            f"<td><code>{html.escape(str(entry['target_audio_path']))}</code></td>"
            "</tr>"
        )
    return "\n".join(
        [
            "<!doctype html>",
            "<html><head><meta charset=\"utf-8\"><title>Speech BLASER 2.0 QE</title>",
            "<style>body{font-family:system-ui,sans-serif;margin:24px}table{border-collapse:collapse;width:100%}"
            "th,td{border:1px solid #ddd;padding:6px;text-align:left}th{background:#f6f6f6}"
            "td:nth-child(2){text-align:right}</style></head><body>",
            "<h1>Speech BLASER 2.0 QE Summary</h1>",
            f"<p><b>{html.escape(summary['source_lang'])} -> {html.escape(summary['target_lang'])}</b> "
            f"model=<code>{html.escape(summary['model'])}</code></p>",
            "<ul>",
            f"<li>total pairs: {metrics['n_total']}</li>",
            f"<li>scored pairs: {metrics['n_scored']}</li>",
            f"<li>mean speech QE: {_fmt_score(metrics['blaser2_speech_qe_mean'])}</li>",
            "</ul>",
            "<table><thead><tr><th>id</th><th>speech QE</th><th>source audio</th><th>target audio</th></tr></thead>",
            "<tbody>",
            *rows,
            "</tbody></table>",
            "</body></html>",
        ]
    )
