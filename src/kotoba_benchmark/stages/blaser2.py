"""BLASER 2.0 QE scoring helpers."""

from __future__ import annotations


_SONAR_LANG = {
    "en": "eng_Latn",
    "ko": "kor_Hang",
    "ja": "jpn_Jpan",
    "zh": "zho_Hans",
    "es": "spa_Latn",
    "fr": "fra_Latn",
    "de": "deu_Latn",
}

_BLASER_MODEL = {
    "facebook/blaser-2.0-qe": "blaser_2_0_qe",
    "facebook/blaser-2.0-ref": "blaser_2_0_ref",
}


def _sonar_lang(lang: str) -> str:
    return _SONAR_LANG.get(lang, lang)


def _blaser_model_name(model_name: str) -> str:
    return _BLASER_MODEL.get(model_name, model_name)


def score_blaser2_text_pairs(
    sources: list[str],
    targets: list[str],
    *,
    source_lang: str,
    target_lang: str,
    model_name: str = "blaser_2_0_qe",
    batch_size: int = 8,
    device: str | None = None,
    show_progress: bool = True,
    desc: str = "blaser2",
) -> list[float | None]:
    """Score source/target text pairs with BLASER 2.0 QE.

    BLASER consumes SONAR embeddings, so this function embeds text first and then
    applies the QE model. Empty pairs return ``None``.
    """
    if len(sources) != len(targets):
        raise ValueError(
            f"sources and targets must have the same length: {len(sources)} != {len(targets)}"
        )

    try:
        import torch
        from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline
        from sonar.models.blaser.loader import load_blaser_model
        from tqdm import tqdm
    except ImportError as exc:
        raise RuntimeError(
            "BLASER 2.0 QE requires sonar-space and torch. Install project "
            "dependencies with `pip install -e .` and ensure fairseq2 matches your torch build."
        ) from exc

    torch_device = torch.device(device) if device else torch.device("cpu")
    src_lang = _sonar_lang(source_lang)
    tgt_lang = _sonar_lang(target_lang)
    batch_size = max(int(batch_size or 1), 1)

    scores: list[float | None] = [None] * len(sources)
    pending_sources: list[str] = []
    pending_targets: list[str] = []
    pending_indices: list[int] = []

    for idx, (source, target) in enumerate(zip(sources, targets)):
        if not source.strip() or not target.strip():
            continue
        pending_sources.append(source)
        pending_targets.append(target)
        pending_indices.append(idx)

    if not pending_sources:
        return scores

    embedder = TextToEmbeddingModelPipeline(
        encoder="text_sonar_basic_encoder",
        tokenizer="text_sonar_basic_encoder",
        device=torch_device,
    )
    blaser = load_blaser_model(_blaser_model_name(model_name)).to(torch_device).eval()

    batch_starts = range(0, len(pending_sources), batch_size)
    for start in tqdm(
        batch_starts,
        total=(len(pending_sources) + batch_size - 1) // batch_size,
        desc=desc,
        disable=not show_progress,
    ):
        end = start + batch_size
        src_batch = pending_sources[start:end]
        tgt_batch = pending_targets[start:end]
        idx_batch = pending_indices[start:end]

        src_embs = embedder.predict(src_batch, source_lang=src_lang).to(torch_device)
        mt_embs = embedder.predict(tgt_batch, source_lang=tgt_lang).to(torch_device)
        with torch.inference_mode():
            batch_scores = blaser(src=src_embs, mt=mt_embs).detach().cpu().reshape(-1)

        for idx, score_tensor in zip(idx_batch, batch_scores):
            score = float(score_tensor.item())
            scores[idx] = score

    return scores
