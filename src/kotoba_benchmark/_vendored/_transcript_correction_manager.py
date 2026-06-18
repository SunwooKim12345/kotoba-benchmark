import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from json_repair import repair_json
from tqdm import tqdm

from kotoba_benchmark._llm import LLMError, make_llm_client
from kotoba_benchmark._vendored._transcript_correction_prompt_builder import (
    TranscriptCorrectionPromptBuilder,
)


class TranscriptCorrectionManager:
    def __init__(
        self,
        source_lang: str,
        target_lang: str,
        max_workers: int = 8,
        max_retries: int = 2,
        model_name: str = "gemini-2.5-flash",
        temperature: float = 0.0,
        request_timeout_sec: int = 120,
        prompt_path: Path | str = "src/transcript_correction/prompt/v1.0.toml",
        show_progress: bool = True,
    ):
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.max_workers = max_workers
        self.max_retries = max_retries
        self.model_name = model_name
        self.temperature = temperature
        self.request_timeout_sec = request_timeout_sec
        self.show_progress = show_progress
        self.llm = make_llm_client(model_name)
        self.prompt_builder = TranscriptCorrectionPromptBuilder(
            source_lang=source_lang,
            target_lang=target_lang,
            prompt_path=prompt_path,
        )

    @staticmethod
    def _parse_output(result_text: str) -> dict:
        if result_text.startswith("```json"):
            result_text = result_text[7:]
        if result_text.startswith("```"):
            result_text = result_text[3:]
        if result_text.endswith("```"):
            result_text = result_text[:-3]
        return json.loads(repair_json(result_text.strip()))

    @staticmethod
    def _failed_result(timestamps: list[dict] | None, error: str) -> dict:
        return {
            "corrected_timestamps": [dict(item) for item in timestamps] if timestamps else [],
            "corrections": [],
            "ok": False,
            "error": error,
        }

    @staticmethod
    def _apply_corrected_segments(
        timestamps: list[dict],
        corrected_segments: list[str],
    ) -> list[dict]:
        corrected_timestamps = []
        for item, text in zip(timestamps, corrected_segments):
            corrected = dict(item)
            if "text" in corrected or "word" not in corrected:
                corrected["text"] = text
            else:
                corrected["word"] = text
            corrected_timestamps.append(corrected)
        return corrected_timestamps

    def correct_timestamps(
        self,
        *,
        lang: str,
        row_id: str,
        timestamps: list[dict] | None,
    ) -> dict:
        if not timestamps:
            return self._failed_result(timestamps, "empty_timestamps")

        prompt = self.prompt_builder.build_prompt(
            lang=lang,
            row_id=row_id,
            timestamps=timestamps,
        )
        last_error = "unknown"
        for _ in range(max(1, self.max_retries)):
            try:
                result = self.llm.chat_complete(
                    prompt.messages,
                    model=self.model_name,
                    temperature=self.temperature,
                    timeout=self.request_timeout_sec,
                    expect_json=True,
                )
                parsed = self._parse_output(result)
                corrected_segments = parsed.get("corrected_segments")
                if (
                    not isinstance(corrected_segments, list)
                    or len(corrected_segments) != len(prompt.texts)
                    or not all(isinstance(text, str) for text in corrected_segments)
                ):
                    last_error = "invalid_corrected_segments"
                    continue
                corrections = parsed.get("corrections", [])
                return {
                    "corrected_timestamps": self._apply_corrected_segments(
                        timestamps,
                        corrected_segments,
                    ),
                    "corrections": corrections if isinstance(corrections, list) else [],
                    "ok": True,
                    "error": None,
                }
            except LLMError as exc:
                last_error = exc.reason
            except Exception as exc:  # noqa: BLE001
                last_error = f"{exc.__class__.__name__}: {exc}"

        return self._failed_result(timestamps, last_error)

    def correct_timestamps_in_parallel(
        self,
        *,
        lang: str,
        row_ids: list[str],
        timestamps_list: list[list[dict] | None],
    ) -> list[dict]:
        results = [None] * len(timestamps_list)
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(
                    self.correct_timestamps,
                    lang=lang,
                    row_id=row_id,
                    timestamps=timestamps,
                ): i
                for i, (row_id, timestamps) in enumerate(zip(row_ids, timestamps_list))
            }
            completed = tqdm(
                as_completed(futures),
                total=len(futures),
                desc=f"transcript-correction-{lang}",
                unit="row",
                disable=not self.show_progress,
            )
            for future in completed:
                i = futures[future]
                try:
                    results[i] = future.result()
                except Exception as exc:  # noqa: BLE001
                    results[i] = self._failed_result(timestamps_list[i], repr(exc))
        return [r or self._failed_result(None, "missing_result") for r in results]
