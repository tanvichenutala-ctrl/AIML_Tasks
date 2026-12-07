"""AI04 Activity 1: Embeddings Deep Dive.

Implements batched embed(texts) -> list[list[float]] with SHA-256 disk caching,
cosine similarity matrix / nearest-neighbour lookup over 20 sentences, and the
'refund' vs 'reimbursement' semantic similarity check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import httpx
import numpy as np

GEMINI_EMBED_MODEL = "gemini-embedding-001"
DEFAULT_CACHE_PATH = Path("artifacts/embeddings_cache.json")

# Lightweight semantic synonym groups so local fallback embeddings (used in
# deterministic tests and offline mode) still cluster related concepts.
_SYNONYM_CANONICAL: dict[str, str] = {
    "refund": "reimburse_money",
    "reimbursement": "reimburse_money",
    "reimbursed": "reimburse_money",
    "expense": "reimburse_money",
    "receipt": "reimburse_money",
    "stipend": "reimburse_money",
    "claim": "reimburse_money",
    "leave": "time_off",
    "vacation": "time_off",
    "pto": "time_off",
    "sick": "time_off",
    "parental": "time_off",
    "absence": "time_off",
    "laptop": "device_security",
    "passphrase": "device_security",
    "password": "device_security",
    "encryption": "device_security",
    "mfa": "device_security",
    "stolen": "device_security",
    "wipe": "device_security",
    "vpn": "it_support",
    "sso": "it_support",
    "helpdesk": "it_support",
    "sla": "it_support",
    "ticket": "it_support",
    "hybrid": "remote_work",
    "office": "remote_work",
    "remote": "remote_work",
}

TWENTY_TEST_SENTENCES: list[str] = [
    "How do I submit an expense reimbursement claim?",
    "Can I get a refund for a cancelled business flight?",
    "Employees must attach itemized receipts for travel meals.",
    "New hires receive a $500 home office stipend.",
    "Full-time staff accrue 20 days of paid annual leave.",
    "Unused vacation days can carry over until March 31.",
    "A medical note is needed after three consecutive sick days.",
    "Primary caregivers get 16 weeks of paid parental leave.",
    "All company laptops require full-disk encryption.",
    "Use a 14-character passphrase and enable MFA.",
    "Report a stolen laptop to IT Security within two hours.",
    "Only approved software from the internal catalog is allowed.",
    "Critical VPN outages have a 15-minute helpdesk SLA.",
    "Standard software requests are answered within one business day.",
    "Damaged laptop chargers are replaced in two business days.",
    "Engineering teams work in the office Tuesday through Thursday.",
    "International remote work is capped at 20 business days yearly.",
    "Company laptops are refreshed every three years.",
    "VP approval is required for expense claims older than 60 days.",
    "Temporary admin access is granted via an IT support ticket.",
]


def _text_hash(text: str, model_tag: str) -> str:
    return hashlib.sha256(f"{model_tag}::{text}".encode("utf-8")).hexdigest()


def _local_semantic_embed(text: str, dim: int = 128) -> list[float]:
    """Deterministic 128-d hashed token + char-trigram embedding."""
    vec = np.zeros(dim, dtype=np.float64)
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    for tok in tokens:
        canon = _SYNONYM_CANONICAL.get(tok, tok)
        idx = int(hashlib.md5(canon.encode("utf-8")).hexdigest(), 16) % dim
        vec[idx] += 2.0 if canon != tok else 1.0
        for i in range(max(len(tok) - 2, 0)):
            tri = tok[i : i + 3]
            t_idx = int(hashlib.md5(tri.encode("utf-8")).hexdigest(), 16) % dim
            vec[t_idx] += 0.35
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec = vec / norm
    return [round(float(x), 6) for x in vec]


def _gemini_batch_embed(
    texts: list[str],
    api_key: str,
    model: str = GEMINI_EMBED_MODEL,
) -> list[list[float]]:
    """Call Gemini batchEmbedContents REST endpoint."""
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:batchEmbedContents"
    )
    requests_body = [
        {
            "model": f"models/{model}",
            "content": {"parts": [{"text": t}]},
        }
        for t in texts
    ]
    with httpx.Client(timeout=30.0) as client:
        resp = client.post(
            url,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            json={"requests": requests_body},
        )
        resp.raise_for_status()
        data = resp.json()
    return [list(item["values"]) for item in data["embeddings"]]


def embed(
    texts: list[str],
    *,
    api_key: str | None = None,
    use_mock: bool = False,
    cache_path: Path | None = DEFAULT_CACHE_PATH,
    batch_size: int = 20,
) -> list[list[float]]:
    """Embed texts in batches with SHA-256 disk caching."""
    resolved_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")
    active_mock = use_mock or not bool(resolved_key)
    model_tag = "local-128" if active_mock else GEMINI_EMBED_MODEL

    cache: dict[str, list[float]] = {}
    if cache_path is not None and cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

    missing_indices: list[int] = []
    missing_texts: list[str] = []
    hashes = [_text_hash(t, model_tag) for t in texts]
    for i, h in enumerate(hashes):
        if h not in cache:
            missing_indices.append(i)
            missing_texts.append(texts[i])

    for start in range(0, len(missing_texts), batch_size):
        batch = missing_texts[start : start + batch_size]
        batch_idx = missing_indices[start : start + batch_size]
        if active_mock:
            vecs = [_local_semantic_embed(t) for t in batch]
        else:
            vecs = _gemini_batch_embed(batch, api_key=resolved_key)
        for idx, vec in zip(batch_idx, vecs, strict=True):
            cache[hashes[idx]] = vec

    if cache_path is not None and missing_texts:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache), encoding="utf-8")

    return [cache[h] for h in hashes]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two embedding vectors."""
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def find_nearest_neighbours(
    sentences: list[str],
    vectors: list[list[float]],
    query_index: int,
    top_k: int = 2,
) -> list[tuple[int, float, str]]:
    """Return top_k nearest neighbours (excluding query_index)."""
    q_vec = vectors[query_index]
    scored: list[tuple[int, float, str]] = []
    for i, sent in enumerate(sentences):
        if i == query_index:
            continue
        scored.append((i, cosine_similarity(q_vec, vectors[i]), sent))
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_k]


def main() -> None:
    parser = argparse.ArgumentParser(description="AI04 Activity 1: Embeddings")
    parser.add_argument("--mock", action="store_true", help="Force local embeddings")
    args = parser.parse_args()

    use_mock = args.mock or not bool(os.getenv("GEMINI_API_KEY"))
    mode = "LOCAL" if use_mock else f"LIVE ({GEMINI_EMBED_MODEL})"

    vectors = embed(TWENTY_TEST_SENTENCES, use_mock=use_mock)
    dim = len(vectors[0])
    print(f"=== AI04 Activity 1: Embeddings Deep Dive [{mode}] ===")
    print(f"Embedded {len(TWENTY_TEST_SENTENCES)} sentences | Vector dimension: {dim}")

    pair_vecs = embed(["refund", "reimbursement", "vacation"], use_mock=use_mock)
    sim_refund_reimb = cosine_similarity(pair_vecs[0], pair_vecs[1])
    sim_refund_vac = cosine_similarity(pair_vecs[0], pair_vecs[2])
    print(
        f"cos('refund', 'reimbursement') = {sim_refund_reimb:.4f} | "
        f"cos('refund', 'vacation') = {sim_refund_vac:.4f}"
    )

    print("\nNearest neighbours for sample sentences:")
    for idx in (0, 4, 8, 12):
        nbrs = find_nearest_neighbours(TWENTY_TEST_SENTENCES, vectors, idx, top_k=2)
        print(f"  Query [{idx}]: {TWENTY_TEST_SENTENCES[idx]}")
        for n_idx, score, text in nbrs:
            print(f"    -> [{n_idx}] score={score:.4f} | {text}")


if __name__ == "__main__":
    main()
