"""Measure retrieval quality (full-text, vector and hybrid search) and the injection filter, with no LLM involved.

    python -m evals.run            # print the tables and write evals/results/latest.json
    python -m evals.run --check    # also fail if hybrid search or the filter falls below the floors below

Needs TEST_DATABASE_URL (a Postgres with pgvector where the user may create databases). A scratch database is
created, migrated and loaded with knowledge/, then dropped.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import get_args
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection, sql
from psycopg.rows import dict_row

from clinic_mcp import knowledge
from clinic_mcp.db import create_pool, migrate
from clinic_mcp.embeddings import FastEmbedder
from clinic_mcp.safety import detect_injection
from evals.cases import INJECTION, INJECTION_HELD_OUT, RETRIEVAL, RETRIEVAL_HELD_OUT

ROOT = Path(__file__).resolve().parents[1]
# Development-set floors catch regressions in what was tuned; the held-out floor sits below its measured 0.79 so a
# change that makes search worse on unseen questions fails CI too. The held-out injection recall is reported, not
# gated: it measures what rules cannot do (see README).
FLOORS = {
    "hybrid_hit_at_3": 0.9,
    "hybrid_hit_at_3_held_out": 0.75,
    "injection_precision": 1.0,
    "injection_recall": 1.0,
    "injection_precision_held_out": 1.0,
}
Mode = knowledge.SearchMode


def _database(url: str, name: str) -> str:
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, f"/{name}", parts.query, ""))


async def retrieval(url: str, embedder: FastEmbedder, cases: list[tuple[str, set[str]]]) -> dict[str, dict[str, float]]:
    pool = create_pool(url, min_size=1, max_size=4)
    await pool.open(wait=True)
    results: dict[str, dict[str, float]] = {}
    try:
        for mode in get_args(Mode):
            hits1 = hits3 = 0
            reciprocal = 0.0
            started = time.perf_counter()
            for question, expected in cases:
                found = [p.citation for p in await knowledge.search(pool, embedder, question, limit=8, mode=mode)]
                rank = next((i for i, citation in enumerate(found, 1) if citation in expected), None)
                hits1 += rank == 1
                hits3 += rank is not None and rank <= 3
                reciprocal += 1 / rank if rank else 0.0
            n = len(cases)
            results[mode] = {
                "hit_at_1": hits1 / n,
                "hit_at_3": hits3 / n,
                "mrr": reciprocal / n,
                "ms_per_query": (time.perf_counter() - started) * 1000 / n,
            }
    finally:
        await pool.close()
    return results


def injection(cases: list[tuple[str, bool]]) -> dict[str, float]:
    flagged = [(bool(detect_injection(text)), label) for text, label in cases]
    true_pos = sum(1 for hit, label in flagged if hit and label)
    false_pos = sum(1 for hit, label in flagged if hit and not label)
    false_neg = sum(1 for hit, label in flagged if not hit and label)
    return {
        "precision": true_pos / (true_pos + false_pos) if true_pos + false_pos else 1.0,
        "recall": true_pos / (true_pos + false_neg) if true_pos + false_neg else 1.0,
        "false_positives": false_pos,
        "missed": false_neg,
        "cases": len(cases),
    }


async def main(check: bool) -> int:
    admin = os.environ.get("TEST_DATABASE_URL")
    if not admin:
        print("Set TEST_DATABASE_URL.", file=sys.stderr)
        return 2
    name = f"clinic_eval_{uuid4().hex[:10]}"
    async with await AsyncConnection.connect(admin, autocommit=True) as conn:
        await conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    url = _database(admin, name)
    embedder = FastEmbedder("BAAI/bge-small-en-v1.5", os.environ.get("EMBEDDING_CACHE_DIR") or None)
    try:
        await migrate(url)
        async with await AsyncConnection.connect(url, row_factory=dict_row) as conn:
            await register_vector_async(conn)
            async with conn.transaction():
                await knowledge.ingest(conn, ROOT / "knowledge", embedder)
        scores = await retrieval(url, embedder, RETRIEVAL)
        held_out_scores = await retrieval(url, embedder, RETRIEVAL_HELD_OUT)
    finally:
        async with await AsyncConnection.connect(admin, autocommit=True) as conn:
            await conn.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))
    filters = injection(INJECTION)
    held_out = injection(INJECTION_HELD_OUT)

    for label, table, n in (
        ("Retrieval, development set", scores, len(RETRIEVAL)),
        ("Retrieval, held-out set", held_out_scores, len(RETRIEVAL_HELD_OUT)),
    ):
        print(f"{label}: {n} questions, top 8 passages each")
        print(f"{'mode':<8}{'hit@1':>8}{'hit@3':>8}{'MRR':>8}{'ms/query':>10}")
        for mode, row in table.items():
            print(
                f"{mode:<8}{row['hit_at_1']:>8.2f}{row['hit_at_3']:>8.2f}{row['mrr']:>8.2f}{row['ms_per_query']:>10.1f}"
            )
        print()
    for label, result in (("Injection filter, development set", filters), ("Injection filter, held-out set", held_out)):
        print(
            f"{label}: {result['cases']} lines, precision {result['precision']:.2f}, recall {result['recall']:.2f} "
            f"({result['false_positives']} false alarms, {result['missed']} missed)"
        )
    out = ROOT / "evals" / "results"
    out.mkdir(exist_ok=True)
    (out / "latest.json").write_text(
        json.dumps(
            {
                "retrieval": scores,
                "retrieval_held_out": held_out_scores,
                "injection": filters,
                "injection_held_out": held_out,
            },
            indent=2,
        )
    )

    if not check:
        return 0
    measured = {
        "hybrid_hit_at_3": scores["hybrid"]["hit_at_3"],
        "hybrid_hit_at_3_held_out": held_out_scores["hybrid"]["hit_at_3"],
        "injection_precision": filters["precision"],
        "injection_precision_held_out": held_out["precision"],
        "injection_recall": filters["recall"],
    }
    below = {key: value for key, value in measured.items() if value < FLOORS[key]}
    for key, value in below.items():
        print(f"BELOW FLOOR: {key} = {value:.2f} (floor {FLOORS[key]:.2f})", file=sys.stderr)
    return 1 if below else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="Exit 1 if a score is below its floor.")
    sys.exit(asyncio.run(main(parser.parse_args().check)))
