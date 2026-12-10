"""Clinic documents: chunking, ingestion and hybrid search with citations.

Documents are Markdown files, one per topic, split at `##` headings. Each section is one chunk (long ones are split
at paragraph breaks), embedded locally and indexed twice: Postgres full-text search for exact words (drug names,
"Saturday", "CPT") and pgvector for meaning ("can I get my blood drawn" -> "Lab services"). The two rankings are
merged with reciprocal rank fusion, which needs no score calibration between them.

Sections that read like instructions to an AI are quarantined at ingest and never searched.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import anyio
from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

from clinic_mcp.db import Conn
from clinic_mcp.embeddings import Embedder, embed_query
from clinic_mcp.safety import clean_text, detect_injection

log = logging.getLogger(__name__)

MAX_CHUNK_CHARS = 1200
# Keyword matches count half as much as meaning matches in the fusion. Measured on evals/ (55 questions): weights
# 0.3-0.7 all beat either method alone; 1.0 (plain RRF) and 0.0 (vectors only) both lose. See README, Measured.
FTS_WEIGHT = 0.5
RRF_K = 60
"""Reciprocal rank fusion constant from Cormack et al. (2009): score = sum of 1 / (k + rank)."""
CANDIDATES = 20
"""How deep each ranking goes before fusion."""

SearchMode = Literal["hybrid", "fts", "vector"]


@dataclass(frozen=True, slots=True)
class Chunk:
    ordinal: int
    section: str
    anchor: str
    content: str
    quarantine_reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Document:
    slug: str
    title: str
    source: str
    sha256: str
    chunks: tuple[Chunk, ...]


def slugify(text: str) -> str:
    """GitHub-style anchor: "Women's health" -> "womens-health"."""
    return re.sub(r"[^a-z0-9]+", "-", re.sub(r"['\u2019]", "", text.lower())).strip("-") or "section"


def _split_long(text: str) -> list[str]:
    if len(text) <= MAX_CHUNK_CHARS:
        return [text]
    parts: list[str] = []
    current = ""
    for paragraph in re.split(r"\n\s*\n", text):
        candidate = f"{current}\n\n{paragraph}".strip()
        if current and len(candidate) > MAX_CHUNK_CHARS:
            parts.append(current)
            current = paragraph
        else:
            current = candidate
    if current:
        parts.append(current)
    return parts


def parse_document(path: Path) -> Document:
    """A Markdown file: `# Title` on the first line, then `## Section` blocks. Text before the first section is the
    document's overview."""
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    if not lines or not lines[0].startswith("# "):
        raise ValueError(f"{path.name}: the first line must be '# Title'.")
    title = clean_text(lines[0][2:])
    sections: list[tuple[str, list[str]]] = [("Overview", [])]
    for line in lines[1:]:
        if line.startswith("## "):
            sections.append((line[3:].strip(), []))
        else:
            sections[-1][1].append(line)

    chunks: list[Chunk] = []
    for heading, body_lines in sections:
        body = "\n".join(body_lines).strip()
        if not body:
            continue
        for part in _split_long(body):
            # Detection runs on the raw text, so invisible characters are seen; clean text is what gets stored.
            reasons = tuple(detect_injection(f"{heading}\n{part}"))
            chunks.append(
                Chunk(
                    len(chunks),
                    clean_text(heading),
                    slugify(heading),
                    clean_text(part) if not reasons else part,
                    reasons,
                )
            )
    title_reasons = tuple(detect_injection(title))
    if title_reasons:
        # A title is shown with every passage and in the index, so a title that reads like instructions withholds
        # the whole document until staff review it.
        title = "Document withheld for review"
        chunks = [
            replace(chunk, quarantine_reasons=tuple(dict.fromkeys(chunk.quarantine_reasons + title_reasons)))
            for chunk in chunks
        ]
    return Document(path.stem, title, path.name, hashlib.sha256(raw.encode()).hexdigest(), tuple(chunks))


def _passage_text(doc: Document, chunk: Chunk) -> str:
    return f"{doc.title} - {chunk.section}\n{chunk.content}"


@dataclass(frozen=True, slots=True)
class IngestReport:
    added: list[str]
    updated: list[str]
    unchanged: list[str]
    removed: list[str]
    quarantined: list[str]
    """`slug#anchor (reasons)` for each quarantined chunk across the whole knowledge base."""


def _parse_folder(folder: Path) -> list[Document]:
    return [parse_document(path) for path in sorted(folder.glob("*.md"))]


# Bump when the parsing or quarantine rules change: every document is then re-checked and re-embedded.
INGEST_VERSION = "2"


def _fingerprint(doc: Document, embedder: Embedder) -> str:
    """What decides whether a stored document is current: its bytes, the embedding model and the ingest rules."""
    return hashlib.sha256(f"{doc.sha256}|{embedder.model_name}|{INGEST_VERSION}".encode()).hexdigest()


async def ingest(conn: AsyncConnection[dict[str, object]], folder: Path, embedder: Embedder) -> IngestReport:
    """Bring the knowledge base in line with the Markdown files in `folder`, in one transaction. A file whose bytes,
    embedding model and ingest rules are all unchanged is skipped, so running it again is cheap."""
    docs = [
        replace(doc, sha256=_fingerprint(doc, embedder))
        for doc in await anyio.to_thread.run_sync(_parse_folder, folder)
    ]
    cur = await conn.execute("SELECT slug, sha256 FROM kb_documents")
    stored = {str(row["slug"]): str(row["sha256"]) for row in await cur.fetchall()}
    added: list[str] = []
    updated: list[str] = []
    unchanged: list[str] = []
    for doc in docs:
        previous = stored.get(doc.slug)
        if previous == doc.sha256:
            unchanged.append(doc.slug)
            continue
        vectors = await anyio.to_thread.run_sync(
            embedder.embed_passages, [_passage_text(doc, chunk) for chunk in doc.chunks]
        )
        await conn.execute("DELETE FROM kb_documents WHERE slug = %s", (doc.slug,))
        await conn.execute(
            "INSERT INTO kb_documents (slug, title, source, sha256) VALUES (%s, %s, %s, %s)",
            (doc.slug, doc.title, doc.source, doc.sha256),
        )
        async with conn.cursor() as batch:
            await batch.executemany(
                "INSERT INTO kb_chunks (doc_slug, ordinal, section, anchor, content, embedding, quarantined,"
                " quarantine_reason) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                [
                    (
                        doc.slug,
                        chunk.ordinal,
                        chunk.section,
                        chunk.anchor,
                        chunk.content,
                        vector,
                        bool(chunk.quarantine_reasons),
                        ", ".join(chunk.quarantine_reasons) or None,
                    )
                    for chunk, vector in zip(doc.chunks, vectors, strict=True)
                ],
            )
        (updated if previous else added).append(doc.slug)
    present = {doc.slug for doc in docs}
    removed = sorted(set(stored) - present)
    if removed:
        await conn.execute("DELETE FROM kb_documents WHERE slug = ANY(%s)", (removed,))
    cur = await conn.execute(
        "SELECT doc_slug, anchor, quarantine_reason FROM kb_chunks WHERE quarantined ORDER BY doc_slug, ordinal"
    )
    quarantined = [f"{row['doc_slug']}#{row['anchor']} ({row['quarantine_reason']})" for row in await cur.fetchall()]
    for item in quarantined:
        log.warning("Quarantined a document section that reads like instructions to an AI: %s", item)
    return IngestReport(added, updated, unchanged, removed, quarantined)


@dataclass(frozen=True, slots=True)
class Passage:
    doc_slug: str
    doc_title: str
    section: str
    anchor: str
    text: str
    score: float

    @property
    def citation(self) -> str:
        return f"kb://{self.doc_slug}#{self.anchor}"


# OR semantics for full-text search: a question rarely contains every word of the answer. plainto_tsquery does the
# stemming and stop words; turning its ANDs into ORs lets ts_rank_cd reward chunks that match more of the words.
_FTS_QUERY = "to_tsquery('english', replace(plainto_tsquery('english', %(q)s)::text, '&', '|'))"

# Built from constants only; every value is a bound parameter.
_SEARCH_SQL = f"""
WITH fts AS (
  SELECT c.id, row_number() OVER (ORDER BY ts_rank_cd(c.tsv, q.query) DESC, c.id) AS rank
    FROM kb_chunks c, (SELECT {_FTS_QUERY} AS query) q
   WHERE %(use_fts)s AND NOT c.quarantined AND c.tsv @@ q.query
   ORDER BY ts_rank_cd(c.tsv, q.query) DESC, c.id
   LIMIT %(candidates)s
), vec AS (
  SELECT c.id, row_number() OVER (ORDER BY c.embedding <=> %(v)s::vector, c.id) AS rank
    FROM kb_chunks c
   WHERE %(use_vec)s AND NOT c.quarantined
   ORDER BY c.embedding <=> %(v)s::vector, c.id
   LIMIT %(candidates)s
)
SELECT c.doc_slug, d.title AS doc_title, c.section, c.anchor, c.content,
       coalesce(%(fts_weight)s / (%(k)s + fts.rank), 0) + coalesce(1.0 / (%(k)s + vec.rank), 0) AS score
  FROM kb_chunks c
  JOIN kb_documents d ON d.slug = c.doc_slug
  LEFT JOIN fts ON fts.id = c.id
  LEFT JOIN vec ON vec.id = c.id
 WHERE (fts.id IS NOT NULL OR vec.id IS NOT NULL) AND NOT c.quarantined
 ORDER BY score DESC, c.id
 LIMIT %(limit)s
"""  # noqa: S608


async def search(
    pool: AsyncConnectionPool[Conn], embedder: Embedder, query: str, *, limit: int = 5, mode: SearchMode = "hybrid"
) -> list[Passage]:
    use_vec = mode in ("hybrid", "vector")
    vector = await embed_query(embedder, query) if use_vec else [0.0] * 384
    async with pool.connection() as conn:
        cur = await conn.execute(
            _SEARCH_SQL,
            {
                "q": query,
                "v": str(vector),
                "use_fts": mode in ("hybrid", "fts"),
                "use_vec": use_vec,
                "candidates": CANDIDATES,
                "k": RRF_K,
                "fts_weight": FTS_WEIGHT,
                "limit": limit,
            },
        )
        rows = await cur.fetchall()
    return [
        Passage(
            str(row["doc_slug"]),
            str(row["doc_title"]),
            str(row["section"]),
            str(row["anchor"]),
            str(row["content"]),
            round(float(row["score"]), 5),  # type: ignore[arg-type]
        )
        for row in rows
    ]


@dataclass(frozen=True, slots=True)
class DocumentView:
    slug: str
    title: str
    markdown: str
    withheld_sections: int


async def read_document(pool: AsyncConnectionPool[Conn], slug: str) -> DocumentView | None:
    """The document as Markdown, with quarantined sections replaced by a notice."""
    async with pool.connection() as conn:
        cur = await conn.execute("SELECT title FROM kb_documents WHERE slug = %s", (slug,))
        doc = await cur.fetchone()
        if doc is None:
            return None
        cur = await conn.execute(
            "SELECT section, content, quarantined FROM kb_chunks WHERE doc_slug = %s ORDER BY ordinal", (slug,)
        )
        rows = await cur.fetchall()
    parts = [f"# {doc['title']}"]
    withheld = 0
    last_section = None
    for row in rows:
        if row["quarantined"]:
            # Not even its heading is shown: a heading can carry the instructions too.
            withheld += 1
            parts.append("_[A part of this document is withheld while clinic staff review it.]_")
            last_section = None
            continue
        if row["section"] != last_section:
            parts.append(f"## {row['section']}")
            last_section = row["section"]
        parts.append(str(row["content"]))
    return DocumentView(slug, str(doc["title"]), "\n\n".join(parts), withheld)


async def list_documents(pool: AsyncConnectionPool[Conn]) -> list[tuple[str, str]]:
    async with pool.connection() as conn:
        cur = await conn.execute("SELECT slug, title FROM kb_documents ORDER BY title")
        return [(str(row["slug"]), str(row["title"])) for row in await cur.fetchall()]
