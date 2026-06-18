import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tomli as toml


@dataclass
class Prompt:
    processor_version: str
    source_lang: str
    target_lang: str
    messages: list[dict]
    texts: list[str]


class TranscriptCorrectionPromptBuilder:
    def __init__(
        self,
        source_lang: str,
        target_lang: str,
        prompt_path: Path | str,
    ):
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.prompt_path = Path(prompt_path)
        self.prompt_template = self.prompt_path.read_text(encoding="utf-8")
        self.raw_content = toml.loads(self.prompt_template)
        self.processor_version = self.raw_content.get("processor_version")
        assert isinstance(self.processor_version, str), (
            "Processor version must be specified and str in the prompt file."
        )

    @staticmethod
    def timestamp_texts(timestamps: list[dict] | None) -> list[str]:
        if not isinstance(timestamps, list):
            return []
        texts = []
        for item in timestamps:
            if not isinstance(item, dict):
                texts.append("")
                continue
            text = item.get("text") if "text" in item else item.get("word")
            texts.append(text if isinstance(text, str) else "")
        return texts

    def build_prompt(
        self,
        *,
        lang: str,
        row_id: str,
        timestamps: list[dict],
    ) -> Prompt:
        texts = self.timestamp_texts(timestamps)
        content = self.prompt_template.format(
            source_lang=self.source_lang,
            target_lang=self.target_lang,
            lang=lang,
            row_id=row_id,
            text="".join(texts),
            segments_json=json.dumps(texts, ensure_ascii=False, indent=2),
            timestamps_json=json.dumps(timestamps, ensure_ascii=False, indent=2),
        )
        messages: list[dict[str, Any]] = toml.loads(content)["messages"]
        messages = [
            {**message, "content": message["content"].strip()}
            for message in messages
        ]
        return Prompt(
            processor_version=self.processor_version,
            source_lang=self.source_lang,
            target_lang=self.target_lang,
            messages=messages,
            texts=texts,
        )
