"""Instant cosine-similarity search and sonic segue paths over indexed CLAP embeddings."""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import torch
from transformers import ClapModel, ClapProcessor

from indexer import DEFAULT_CLAP_MODEL
from indexer.db import connect_db


def _extract_feature_tensor(out: Any) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    return out[0]


def load_matrix(db_path: str):
    conn = connect_db(db_path)
    rows = conn.execute(
        """
        SELECT t.id, t.artist, t.title, t.album, t.year, t.ext, t.rel_path, e.dim, e.embedding
        FROM track_embeddings e
        JOIN tracks t ON t.id = e.track_id
        WHERE e.status = 'ok' AND e.embedding IS NOT NULL
        ORDER BY t.id
        """
    ).fetchall()
    conn.close()
    if not rows:
        raise SystemExit("No embeddings found in database yet.")

    meta = []
    vecs = []
    for r in rows:
        v = np.frombuffer(r["embedding"], dtype=np.float16).astype(np.float32)
        n = np.linalg.norm(v)
        if n > 0:
            v = v / n
        vecs.append(v)
        meta.append(dict(id=r["id"], artist=r["artist"], title=r["title"], album=r["album"],
                         year=r["year"], ext=r["ext"], rel_path=r["rel_path"]))
    return meta, np.vstack(vecs)


def encode_text(query: str, model_id: str, hf_cache: str, local_only: bool) -> np.ndarray:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = ClapProcessor.from_pretrained(model_id, cache_dir=hf_cache, local_files_only=local_only)
    model = ClapModel.from_pretrained(model_id, cache_dir=hf_cache, local_files_only=local_only)
    model.eval().to(device)
    inputs = processor(text=[query], padding=True, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        feats = _extract_feature_tensor(model.get_text_features(**inputs))
    vec = feats[0].float().cpu().numpy()
    vec = vec / (np.linalg.norm(vec) or 1.0)
    return vec


def _fmt(item: dict[str, Any], score: float) -> str:
    artist = item["artist"] or "(unknown artist)"
    title = item["title"] or item["rel_path"]
    yr = f" ({item['year']})" if item["year"] else ""
    return f"[{score:.3f}] id={item['id']:<6} {artist} — {title}{yr} [{item['ext']}]"


def _find_by_like(meta: list[dict[str, Any]], needle: str) -> int:
    low = needle.lower()
    for idx, item in enumerate(meta):
        hay = f"{item['artist'] or ''} {item['title'] or ''} {item['album'] or ''} {item['rel_path']}".lower()
        if low in hay:
            return idx
    raise SystemExit(f"No indexed track matched --like '{needle}'")


def _find_by_id(meta: list[dict[str, Any]], track_id: int) -> int:
    for idx, item in enumerate(meta):
        if item["id"] == track_id:
            return idx
    raise SystemExit(f"Track id {track_id} not found in indexed embeddings.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Search indexed music with CLAP embeddings.")
    parser.add_argument("--db", default="data/library.db")
    parser.add_argument("--hf-cache", default="data/hf_cache")
    parser.add_argument("--model", default=DEFAULT_CLAP_MODEL)
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--text", help="Natural language sonic query.")
    parser.add_argument("--like", help="Substring to pick a seed track (artist/title/album).")
    parser.add_argument("--track-id", type=int, help="Seed track ID.")
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--path-from", type=int, help="Start track ID for sonic segue path.")
    parser.add_argument("--path-to", type=int, help="End track ID for sonic segue path.")
    parser.add_argument("--steps", type=int, default=6, help="Number of intermediate steps.")
    args = parser.parse_args()

    meta, mat = load_matrix(args.db)
    print(f"Loaded {len(meta):,} indexed embeddings ({mat.shape[1]}-dim).")

    if args.path_from is not None and args.path_to is not None:
        i0 = _find_by_id(meta, args.path_from)
        i1 = _find_by_id(meta, args.path_to)
        v0, v1 = mat[i0], mat[i1]
        used = {i0, i1}
        print(f"\nSTART: {_fmt(meta[i0], 1.0)}")
        for s in range(1, args.steps + 1):
            alpha = s / (args.steps + 1)
            q = (1.0 - alpha) * v0 + alpha * v1
            q = q / (np.linalg.norm(q) or 1.0)
            scores = mat @ q
            order = np.argsort(-scores)
            pick = next(int(idx) for idx in order if int(idx) not in used)
            used.add(pick)
            print(f"  {s}. {_fmt(meta[pick], float(scores[pick]))}")
        print(f"END:   {_fmt(meta[i1], 1.0)}")
        return

    exclude_idx = None
    if args.text:
        q = encode_text(args.text, args.model, args.hf_cache, args.local_only)
        print(f"\nQuery (text): {args.text!r}\n")
    elif args.track_id is not None:
        exclude_idx = _find_by_id(meta, args.track_id)
        q = mat[exclude_idx]
        print(f"\nSeed: {_fmt(meta[exclude_idx], 1.0)}\n")
    elif args.like:
        exclude_idx = _find_by_like(meta, args.like)
        q = mat[exclude_idx]
        print(f"\nSeed: {_fmt(meta[exclude_idx], 1.0)}\n")
    else:
        raise SystemExit("Provide --text, --like, --track-id, or --path-from/--path-to.")

    scores = mat @ q
    order = np.argsort(-scores)
    shown = 0
    for idx in order:
        if exclude_idx is not None and int(idx) == exclude_idx:
            continue
        print(_fmt(meta[int(idx)], float(scores[int(idx)])))
        shown += 1
        if shown >= args.top:
            break


if __name__ == "__main__":
    main()
