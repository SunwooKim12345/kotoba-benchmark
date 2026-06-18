"""Post-transcription correction stage."""

from __future__ import annotations

import logging

import datasets as ds

from kotoba_benchmark._prompts import find_prompt
from kotoba_benchmark._vendored._transcript_correction_manager import (
    TranscriptCorrectionManager,
)
from kotoba_benchmark.config import Config

logger = logging.getLogger(__name__)


def timestamp_column_for_pipeline(dataset: ds.Dataset, config: Config, lang: str) -> str:
    corrected_col = f"corrected_timestamps_{lang}"
    if config.transcript_correction.enabled and corrected_col in dataset.column_names:
        return corrected_col
    return f"timestamps_{lang}"


def correct_transcripts_dataset(
    *, dataset: ds.Dataset, config: Config
) -> ds.Dataset:
    """Attach corrected timestamp columns used by downstream alignment/scoring."""
    if not config.transcript_correction.enabled:
        return dataset

    from kotoba_benchmark.stages.align import _require_llm_api_key

    cfg = config.transcript_correction
    _require_llm_api_key(cfg.model, stage="transcript_correction")

    prompt_path = find_prompt(
        "correct",
        source_lang=config.source_lang,
        target_lang=config.target_lang,
        version=cfg.version,
    )
    logger.info("transcript correction: using prompt %s", prompt_path)

    langs = (config.source_lang, config.target_lang)
    for lang in langs:
        col = f"timestamps_{lang}"
        if col not in dataset.column_names:
            raise KeyError(f"transcript correction stage: dataset missing column {col!r}")

    selected_langs = (
        {config.source_lang}
        if cfg.apply_to == "source"
        else {config.target_lang}
        if cfg.apply_to == "target"
        else set(langs)
    )
    row_ids = (
        [str(x) for x in dataset["id"]]
        if "id" in dataset.column_names
        else [str(i) for i in range(len(dataset))]
    )
    results = {
        lang: [
            {"corrected_timestamps": ts or [], "corrections": [], "ok": True, "error": None}
            for ts in dataset[f"timestamps_{lang}"]
        ]
        for lang in langs
    }

    manager = TranscriptCorrectionManager(
        source_lang=config.source_lang,
        target_lang=config.target_lang,
        max_workers=cfg.max_workers,
        max_retries=cfg.max_retries,
        model_name=cfg.model,
        temperature=cfg.temperature,
        request_timeout_sec=cfg.request_timeout_seconds,
        prompt_path=prompt_path,
        show_progress=config.show_progress(),
    )

    for lang in selected_langs:
        results[lang] = manager.correct_timestamps_in_parallel(
            lang=lang,
            row_ids=row_ids,
            timestamps_list=dataset[f"timestamps_{lang}"],
        )

    for lang in langs:
        dataset = dataset.add_column(
            f"corrected_timestamps_{lang}",
            [r["corrected_timestamps"] for r in results[lang]],
        )
        dataset = dataset.add_column(
            f"transcript_corrections_{lang}",
            [
                {
                    "ok": bool(r.get("ok")),
                    "error": r.get("error"),
                    "corrections": r.get("corrections", []),
                }
                for r in results[lang]
            ],
        )

    return dataset
