"""Load Markdown policies and split them into one chunk per section."""

import re
from dataclasses import dataclass
from pathlib import Path

CORPUS_DIR = Path(__file__).resolve().parents[2] / "corpus"


@dataclass(frozen=True)
class Chunk:
    id: str  # "<document>#<section>", used as the citation id
    title: str
    section: str
    status: str  # "current" or "superseded"
    effective: str
    text: str

    @property
    def search_text(self) -> str:
        """Title and heading carry meaning the body often leaves out."""
        return f"{self.title}. {self.section}. {self.text}"


def slugify(heading: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-")


def parse_document(name: str, raw: str) -> list[Chunk]:
    match = re.match(r"---\n(.*?)\n---\n(.*)", raw, re.S)
    if not match:
        raise ValueError(f"{name}: missing front matter")
    meta = dict(line.split(": ", 1) for line in match[1].splitlines())
    if meta.get("status") not in {"current", "superseded"}:
        raise ValueError(f"{name}: status must be 'current' or 'superseded'")

    chunks = []
    for part in re.split(r"^## ", match[2], flags=re.M)[1:]:
        heading, _, body = part.partition("\n")
        chunks.append(
            Chunk(
                id=f"{name}#{slugify(heading)}",
                title=meta["title"],
                section=heading.strip(),
                status=meta["status"],
                effective=meta["effective"],
                text=" ".join(body.split()),
            )
        )
    return chunks


def load_corpus(directory: Path = CORPUS_DIR) -> list[Chunk]:
    chunks = [
        chunk
        for path in sorted(directory.glob("*.md"))
        for chunk in parse_document(path.stem, path.read_text(encoding="utf-8"))
    ]
    if not chunks:
        raise FileNotFoundError(f"No policy documents found in {directory}")
    return chunks
