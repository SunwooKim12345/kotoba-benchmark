"""Score stage: per-chunk OpenAI scoring + latency metrics."""

from __future__ import annotations

import logging
import math
import statistics
from io import BytesIO
from pathlib import Path
from typing import Any

import datasets as ds
import numpy as np

from kotoba_benchmark._prompts import find_prompt
from kotoba_benchmark._vendored._chunk_timestamps import ChunkTimestampsProcessor
from kotoba_benchmark._vendored._eval_manager import TranslationEvaluationManager
from kotoba_benchmark.config import Config
from kotoba_benchmark.stages.correct import timestamp_column_for_pipeline

logger = logging.getLogger(__name__)


def _mean(values: list[float | None]) -> float | None:
    filtered = [v for v in values if isinstance(v, (int, float))]
    return statistics.fmean(filtered) if filtered else None


def _aggregate_chunk_timestamps(
    text_chunks: list[str] | None,
    timestamps: list[dict] | None,
) -> list[dict] | None:
    """Map aligned text chunks back to per-chunk {start, end} timestamps.

    Returns one timestamp dict per chunk, or None if mapping is impossible.
    """
    if not text_chunks or not timestamps:
        return None
    processor = ChunkTimestampsProcessor(text_key="text")
    try:
        aggregated = processor.aggregate_timestamps(text_chunks, timestamps)
    except Exception as exc:  # noqa: BLE001 — coverage mismatch / non-text chunks
        logger.debug("timestamp aggregation failed: %s", exc)
        return None
    return [
        {"start": float(s), "end": float(e), "text": text}
        for (s, e), text in zip(aggregated, text_chunks)
    ]


def _collect_row_latency(
    outputs: list[dict] | None,
    source_ts: list[dict] | None,
    target_ts: list[dict] | None,
    *,
    require_accuracy: bool = True,
) -> list[float]:
    """Start-latency per chunk where accuracy==1 and timestamps are valid."""
    if not outputs or not source_ts or not target_ts:
        return []
    latencies: list[float] = []
    for out, src, tgt in zip(outputs, source_ts, target_ts):
        if not isinstance(out, dict):
            continue
        if require_accuracy:
            accuracy = out.get("accuracy")
            if not isinstance(accuracy, (int, float)) or float(accuracy) != 1.0:
                continue
        src_start = src.get("start") if isinstance(src, dict) else None
        tgt_start = tgt.get("start") if isinstance(tgt, dict) else None
        src_end = src.get("end") if isinstance(src, dict) else None
        tgt_end = tgt.get("end") if isinstance(tgt, dict) else None
        if not all(isinstance(x, (int, float)) for x in (src_start, tgt_start, src_end, tgt_end)):
            continue
        start_latency = tgt_start - src_start
        end_latency = tgt_end - src_end
        if start_latency >= 0 and end_latency >= 0:
            latencies.append(float(start_latency))
    return latencies


def _blank_outputs_for_aligned_rows(
    aligned_source: list[list[str] | None],
    aligned_target: list[list[str] | None],
    valid_indices: list[int],
) -> list[list[dict] | None]:
    outputs: list[list[dict] | None] = [None] * len(aligned_source)
    for i in valid_indices:
        outputs[i] = [
            {"en": src, "ko": tgt}
            for src, tgt in zip(aligned_source[i] or [], aligned_target[i] or [])
        ]
    return outputs


def _timestamp_bounds(item: dict | None) -> tuple[float, float] | None:
    if not isinstance(item, dict):
        return None
    start = item.get("start")
    end = item.get("end")
    if not all(isinstance(v, (int, float)) for v in (start, end)):
        return None
    start_f = float(start)
    end_f = float(end)
    if end_f <= start_f:
        return None
    return start_f, end_f


def _split_timestamp_bounds(
    source_bounds: tuple[float, float],
    target_bounds: tuple[float, float],
    max_seconds: float,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    src_start, src_end = source_bounds
    tgt_start, tgt_end = target_bounds
    if max_seconds <= 0:
        return [(source_bounds, target_bounds)]
    parts = max(
        1,
        math.ceil((src_end - src_start) / max_seconds),
        math.ceil((tgt_end - tgt_start) / max_seconds),
    )
    pairs = []
    for idx in range(parts):
        src_a = src_start + (src_end - src_start) * idx / parts
        src_b = src_start + (src_end - src_start) * (idx + 1) / parts
        tgt_a = tgt_start + (tgt_end - tgt_start) * idx / parts
        tgt_b = tgt_start + (tgt_end - tgt_start) * (idx + 1) / parts
        pairs.append(((src_a, src_b), (tgt_a, tgt_b)))
    return pairs


def _resolve_audio_path(path: str | Path, roots: list[Path]) -> Path:
    candidate = Path(path)
    if candidate.is_absolute() and candidate.exists():
        return candidate
    for root in roots:
        resolved = root / candidate
        if resolved.exists():
            return resolved
    return candidate


def _audio_to_mono_float(audio: Any, *, roots: list[Path] | None = None) -> tuple[np.ndarray, int]:
    import soundfile as sf

    roots = roots or []
    if isinstance(audio, dict) and audio.get("array") is None:
        if audio.get("path"):
            audio_path = _resolve_audio_path(audio["path"], roots)
            array, sample_rate = sf.read(audio_path, dtype="float32", always_2d=False)
        elif audio.get("bytes"):
            array, sample_rate = sf.read(
                BytesIO(audio["bytes"]),
                dtype="float32",
                always_2d=False,
            )
        else:
            raise ValueError("audio dict has neither path nor bytes")
    else:
        from kotoba_benchmark.stages.translate._runner import _audio_array_and_rate

        array, sample_rate = _audio_array_and_rate(audio)
    array = np.asarray(array)
    if array.ndim > 1:
        if array.shape[0] <= array.shape[-1]:
            array = array.mean(axis=0)
        else:
            array = array.mean(axis=-1)
    if array.dtype.kind == "f":
        mono = np.clip(array.astype(np.float32), -1.0, 1.0)
    elif array.dtype.kind in {"i", "u"}:
        info = np.iinfo(array.dtype)
        scale = max(abs(info.min), abs(info.max))
        mono = np.clip(array.astype(np.float32) / float(scale), -1.0, 1.0)
    else:
        mono = np.clip(array.astype(np.float32), -1.0, 1.0)
    return mono, int(sample_rate)


def _write_audio_crop(
    *,
    audio: Any,
    bounds: tuple[float, float],
    path: Path,
    sample_rate: int,
    min_seconds: float,
    roots: list[Path] | None = None,
) -> bool:
    import soundfile as sf

    mono, source_rate = _audio_to_mono_float(audio, roots=roots)
    start_s, end_s = bounds
    start = max(0, int(round(start_s * source_rate)))
    end = min(len(mono), int(round(end_s * source_rate)))
    if end <= start:
        return False
    crop = mono[start:end]
    if len(crop) / source_rate < min_seconds:
        return False
    if source_rate != sample_rate:
        import librosa

        crop = librosa.resample(crop, orig_sr=source_rate, target_sr=sample_rate)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.clip(crop, -1.0, 1.0), sample_rate, subtype="PCM_16")
    return True


def _add_blaser2_scores(
    *,
    outputs: list[list[dict] | None],
    aligned_source: list[list[str] | None],
    aligned_target: list[list[str] | None],
    config: Config,
) -> tuple[list[list[dict] | None], list[float | None], list[float | None]]:
    from kotoba_benchmark.stages.blaser2 import score_blaser2_text_pairs

    chunk_sources: list[str] = []
    chunk_targets: list[str] = []
    chunk_refs: list[tuple[int, int]] = []
    row_sources: list[str] = []
    row_targets: list[str] = []
    row_refs: list[int] = []

    for i, (src_chunks, tgt_chunks) in enumerate(zip(aligned_source, aligned_target)):
        if not src_chunks or not tgt_chunks:
            continue
        if outputs[i] is None:
            outputs[i] = [
                {"en": src, "ko": tgt}
                for src, tgt in zip(src_chunks, tgt_chunks)
            ]
        for j, (src, tgt) in enumerate(zip(src_chunks, tgt_chunks)):
            if not src.strip() or not tgt.strip():
                continue
            chunk_sources.append(src)
            chunk_targets.append(tgt)
            chunk_refs.append((i, j))
        if config.blaser2.score_row:
            row_sources.append("".join(src_chunks))
            row_targets.append("".join(tgt_chunks))
            row_refs.append(i)

    chunk_scores = score_blaser2_text_pairs(
        chunk_sources,
        chunk_targets,
        source_lang=config.source_lang,
        target_lang=config.target_lang,
        model_name=config.blaser2.model,
        batch_size=config.blaser2.batch_size,
        device=config.blaser2.device,
        show_progress=config.show_progress(),
        desc="blaser2 chunks",
    )
    chunk_scores_by_ref: dict[tuple[int, int], list[float | None]] = {}
    for ref, score in zip(chunk_refs, chunk_scores):
        chunk_scores_by_ref.setdefault(ref, []).append(score)

    for (i, j), scores in chunk_scores_by_ref.items():
        if outputs[i] is not None and j < len(outputs[i]):
            outputs[i][j]["blaser2_qe"] = _mean(scores)

    row_scores: list[float | None] = [None] * len(outputs)
    if config.blaser2.score_row:
        row_scores_raw = score_blaser2_text_pairs(
            row_sources,
            row_targets,
            source_lang=config.source_lang,
            target_lang=config.target_lang,
            model_name=config.blaser2.model,
            batch_size=config.blaser2.batch_size,
            device=config.blaser2.device,
            show_progress=config.show_progress(),
            desc="blaser2 rows",
        )
        for i, score in zip(row_refs, row_scores_raw):
            row_scores[i] = score

    chunk_means: list[float | None] = []
    for row in outputs:
        vals = [
            chunk.get("blaser2_qe")
            for chunk in (row or [])
            if isinstance(chunk, dict) and isinstance(chunk.get("blaser2_qe"), (int, float))
        ]
        chunk_means.append(_mean(vals))

    return outputs, chunk_means, row_scores


def _add_blaser2_speech_scores(
    *,
    dataset: ds.Dataset,
    outputs: list[list[dict] | None],
    aligned_source: list[list[str] | None],
    aligned_target: list[list[str] | None],
    chunked_source: list[list[dict] | None],
    chunked_target: list[list[dict] | None],
    config: Config,
    output_dir: Path,
) -> tuple[list[list[dict] | None], list[float | None]]:
    from kotoba_benchmark.stages.blaser2_speech import score_blaser2_speech_pairs

    source_col = f"audio_{config.source_lang}"
    target_col = f"audio_{config.target_lang}"
    if source_col not in dataset.column_names or target_col not in dataset.column_names:
        raise KeyError(
            f"blaser2_speech requires audio columns {source_col!r} and {target_col!r}"
        )
    audio_dataset = dataset
    for audio_col in (source_col, target_col):
        feature = audio_dataset.features.get(audio_col)
        if isinstance(feature, ds.Audio):
            audio_dataset = audio_dataset.cast_column(audio_col, ds.Audio(decode=False))

    crop_dir = output_dir / "_cache" / "blaser2_speech_audio"
    source_paths: list[str] = []
    target_paths: list[str] = []
    refs: list[tuple[int, int]] = []
    translate_meta_all = (
        dataset["_translate_meta"]
        if "_translate_meta" in dataset.column_names
        else [{} for _ in range(len(dataset))]
    )
    source_roots = [
        Path(config.wav_dir).expanduser().resolve()
    ] if config.wav_dir is not None else []
    source_roots.append(Path.cwd().resolve())

    for i, (src_chunks, tgt_chunks, src_ts, tgt_ts) in enumerate(
        zip(aligned_source, aligned_target, chunked_source, chunked_target)
    ):
        if not src_chunks or not tgt_chunks or not src_ts or not tgt_ts:
            continue
        if outputs[i] is None:
            outputs[i] = [
                {"en": src, "ko": tgt}
                for src, tgt in zip(src_chunks, tgt_chunks)
            ]
        audio_row = audio_dataset[i]
        source_audio = audio_row[source_col]
        target_audio = audio_row[target_col]
        meta = translate_meta_all[i] or {}
        target_roots: list[Path] = []
        output_wav = meta.get("output_wav") if isinstance(meta, dict) else None
        if output_wav:
            output_wav_path = Path(output_wav).expanduser()
            if output_wav_path.parent:
                target_roots.append(output_wav_path.parent.resolve())
        target_roots.extend([output_dir.resolve(), Path.cwd().resolve()])
        for j, (src_text, tgt_text) in enumerate(zip(src_chunks, tgt_chunks)):
            if not src_text.strip() or not tgt_text.strip():
                continue
            if j >= len(src_ts) or j >= len(tgt_ts):
                continue
            src_bounds = _timestamp_bounds(src_ts[j])
            tgt_bounds = _timestamp_bounds(tgt_ts[j])
            if src_bounds is None or tgt_bounds is None:
                continue
            subpairs = _split_timestamp_bounds(
                src_bounds,
                tgt_bounds,
                config.blaser2_speech.max_segment_seconds,
            )
            for part_idx, (sub_src_bounds, sub_tgt_bounds) in enumerate(subpairs):
                src_path = crop_dir / f"{i:05d}_{j:03d}_{part_idx:02d}_src.wav"
                tgt_path = crop_dir / f"{i:05d}_{j:03d}_{part_idx:02d}_tgt.wav"
                src_ok = _write_audio_crop(
                    audio=source_audio,
                    bounds=sub_src_bounds,
                    path=src_path,
                    sample_rate=config.blaser2_speech.sample_rate,
                    min_seconds=config.blaser2_speech.min_segment_seconds,
                    roots=source_roots,
                )
                tgt_ok = _write_audio_crop(
                    audio=target_audio,
                    bounds=sub_tgt_bounds,
                    path=tgt_path,
                    sample_rate=config.blaser2_speech.sample_rate,
                    min_seconds=config.blaser2_speech.min_segment_seconds,
                    roots=target_roots,
                )
                if not src_ok or not tgt_ok:
                    continue
                source_paths.append(str(src_path))
                target_paths.append(str(tgt_path))
                refs.append((i, j))

    scores = score_blaser2_speech_pairs(
        source_paths,
        target_paths,
        source_lang=config.source_lang,
        target_lang=config.target_lang,
        model_name=config.blaser2_speech.model,
        batch_size=config.blaser2_speech.batch_size,
        device=config.blaser2_speech.device,
        show_progress=config.show_progress(),
    )
    scores_by_ref: dict[tuple[int, int], list[float | None]] = {}
    for ref, score in zip(refs, scores):
        scores_by_ref.setdefault(ref, []).append(score)

    for (i, j), chunk_scores in scores_by_ref.items():
        if outputs[i] is not None and j < len(outputs[i]):
            outputs[i][j]["blaser2_speech_qe"] = _mean(chunk_scores)
            outputs[i][j]["blaser2_speech_qe_subchunk_count"] = len(chunk_scores)

    chunk_means: list[float | None] = []
    for row in outputs:
        vals = [
            chunk.get("blaser2_speech_qe")
            for chunk in (row or [])
            if isinstance(chunk, dict)
            and isinstance(chunk.get("blaser2_speech_qe"), (int, float))
        ]
        chunk_means.append(_mean(vals))

    return outputs, chunk_means


def score_dataset(*, dataset: ds.Dataset, config: Config, output_dir: Path) -> ds.Dataset:
    """Score aligned chunks via OpenAI evaluation + compute latency metrics.

    Adds columns:
      - `output` (list[dict] | None per row): per-chunk {accuracy, fluency, conciseness, ...}
      - `chunked_timestamps_<src>`, `chunked_timestamps_<tgt>` (list[dict] | None per row)
      - `latencies` (list[float] per row): per-chunk start-latencies, accuracy==1 only
    """

    from kotoba_benchmark.stages.align import _require_llm_api_key
    if config.evaluate.enabled:
        _require_llm_api_key(config.evaluate.model, stage="score")

    for col in ("aligned_source_segments", "aligned_target_segments"):
        if col not in dataset.column_names:
            raise KeyError(f"score stage: dataset missing column {col!r}")

    aligned_source = dataset["aligned_source_segments"]
    aligned_target = dataset["aligned_target_segments"]

    valid_indices = [
        i for i, (s, t) in enumerate(zip(aligned_source, aligned_target)) if s and t
    ]

    outputs: list[list[dict] | None]
    if config.evaluate.enabled and valid_indices:
        prompt_path = find_prompt(
            "evaluate",
            source_lang=config.source_lang,
            target_lang=config.target_lang,
            version=config.evaluate.version,
        )
        logger.info("evaluate: using prompt %s", prompt_path)

        cache_dir = output_dir / "_cache" / "evaluate" / prompt_path.stem
        manager = TranslationEvaluationManager(
            source_lang=config.source_lang,
            target_lang=config.target_lang,
            cache_dir=cache_dir if config.evaluate.use_cache else None,
            use_cache=config.evaluate.use_cache,
            max_workers=config.evaluate.max_workers,
            max_retries=config.evaluate.max_retries,
            model_name=config.evaluate.model,
            rps_limit=config.evaluate.rps_limit,
            request_timeout_sec=config.evaluate.request_timeout_seconds,
            prompt_path=prompt_path,
            show_progress=config.show_progress(),
        )
        outputs = [None] * len(dataset)
        batch_sources = [aligned_source[i] for i in valid_indices]
        batch_targets = [aligned_target[i] for i in valid_indices]
        batch_outputs = manager.evaluate_translations_in_parallel(
            batch_sources, batch_targets
        )
        for i, out in zip(valid_indices, batch_outputs):
            outputs[i] = out
    elif valid_indices and (config.blaser2.enabled or config.blaser2_speech.enabled):
        outputs = _blank_outputs_for_aligned_rows(
            aligned_source,
            aligned_target,
            valid_indices,
        )
    else:
        outputs = [None] * len(dataset)

    source_ts_col = timestamp_column_for_pipeline(dataset, config, config.source_lang)
    target_ts_col = timestamp_column_for_pipeline(dataset, config, config.target_lang)
    source_ts_all = dataset[source_ts_col]
    target_ts_all = dataset[target_ts_col]

    chunked_source: list[list[dict] | None] = []
    chunked_target: list[list[dict] | None] = []
    latencies: list[list[float]] = []
    require_latency_accuracy = config.evaluate.enabled

    for i in range(len(dataset)):
        src_chunked = _aggregate_chunk_timestamps(aligned_source[i], source_ts_all[i])
        tgt_chunked = _aggregate_chunk_timestamps(aligned_target[i], target_ts_all[i])
        chunked_source.append(src_chunked)
        chunked_target.append(tgt_chunked)

    blaser2_chunk_means: list[float | None] = [None] * len(dataset)
    blaser2_row_scores: list[float | None] = [None] * len(dataset)
    if config.blaser2.enabled:
        logger.info("blaser2: scoring aligned text chunks with %s", config.blaser2.model)
        outputs, blaser2_chunk_means, blaser2_row_scores = _add_blaser2_scores(
            outputs=outputs,
            aligned_source=aligned_source,
            aligned_target=aligned_target,
            config=config,
        )

    blaser2_speech_chunk_means: list[float | None] = [None] * len(dataset)
    if config.blaser2_speech.enabled:
        logger.info(
            "blaser2_speech: scoring aligned audio chunks with %s",
            config.blaser2_speech.model,
        )
        outputs, blaser2_speech_chunk_means = _add_blaser2_speech_scores(
            dataset=dataset,
            outputs=outputs,
            aligned_source=aligned_source,
            aligned_target=aligned_target,
            chunked_source=chunked_source,
            chunked_target=chunked_target,
            config=config,
            output_dir=output_dir,
        )

    for i in range(len(dataset)):
        latencies.append(
            _collect_row_latency(
                outputs[i],
                chunked_source[i],
                chunked_target[i],
                require_accuracy=require_latency_accuracy,
            )
        )

    n_scored = sum(1 for o in outputs if o is not None)
    logger.info("score stage complete: %d/%d rows scored", n_scored, len(dataset))

    dataset = dataset.add_column("output", outputs)
    dataset = dataset.add_column(f"chunked_timestamps_{config.source_lang}", chunked_source)
    dataset = dataset.add_column(f"chunked_timestamps_{config.target_lang}", chunked_target)
    dataset = dataset.add_column("latencies", latencies)
    if config.blaser2.enabled:
        dataset = dataset.add_column("blaser2_qe_chunk_mean", blaser2_chunk_means)
        dataset = dataset.add_column("blaser2_qe_row", blaser2_row_scores)
    if config.blaser2_speech.enabled:
        dataset = dataset.add_column(
            "blaser2_speech_qe_chunk_mean",
            blaser2_speech_chunk_means,
        )
    return dataset
