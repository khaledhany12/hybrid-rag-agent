from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from .config import CHUNK_OVERLAP, CHUNK_SIZE


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    source: str
    text: str


def load_text_files(data_dir: Path) -> list[tuple[str, str]]:
    files = sorted(data_dir.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No .txt files found in {data_dir}")

    return [(file.name, file.read_text(encoding="utf-8")) for file in files]


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(source: str, text: str) -> list[DocumentChunk]:
    clean_text = normalize_whitespace(text)
    chunks: list[DocumentChunk] = []
    start = 0
    index = 0

    while start < len(clean_text):
        end = min(start + CHUNK_SIZE, len(clean_text))
        if end < len(clean_text):
            sentence_end = clean_text.rfind(".", start, end)
            if sentence_end > start + CHUNK_SIZE // 2:
                end = sentence_end + 1

        chunk = clean_text[start:end].strip()
        if chunk:
            chunks.append(DocumentChunk(f"{source}:{index}", source, chunk))
            index += 1

        if end >= len(clean_text):
            break
        start = max(0, end - CHUNK_OVERLAP)

    return chunks


def load_and_chunk(data_dir: Path) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    for source, text in load_text_files(data_dir):
        chunks.extend(chunk_text(source, text))
    return chunks
