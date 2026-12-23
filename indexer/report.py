"""Generate a Markdown + console health and inventory report from data/library.db."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from indexer.db import connect_db


def _gb(num_bytes: int | float | None) -> str:
    if not num_bytes:
        return "0.00"
    return f"{num_bytes / (1024 ** 3):.2f}"


def generate_report(db_path: str, out_path: str | None = None) -> str:
    conn = connect_db(db_path)

    totals = conn.execute(
        """
        SELECT
            COUNT(*) AS cnt,
            COALESCE(SUM(size_bytes), 0) AS bytes,
            COALESCE(SUM(duration_sec), 0) AS sec,
            COUNT(DISTINCT NULLIF(TRIM(LOWER(artist)), '')) AS artists,
            COUNT(DISTINCT NULLIF(TRIM(LOWER(album)), '')) AS albums
        FROM tracks
        """
    ).fetchone()

    non_audio = conn.execute(
        "SELECT ext, count, total_bytes FROM non_audio_files ORDER BY count DESC LIMIT 15"
    ).fetchall()
    non_audio_totals = conn.execute(
        "SELECT COALESCE(SUM(count), 0) AS cnt, COALESCE(SUM(total_bytes), 0) AS bytes FROM non_audio_files"
    ).fetchone()

    formats = conn.execute(
        """
        SELECT ext, COUNT(*) AS cnt, COALESCE(SUM(size_bytes), 0) AS bytes,
               COALESCE(AVG(bitrate), 0) AS avg_br
        FROM tracks
        GROUP BY ext
        ORDER BY cnt DESC
        """
    ).fetchall()

    tag_health = conn.execute(
        "SELECT tag_status, COUNT(*) AS cnt FROM tracks GROUP BY tag_status ORDER BY cnt DESC"
    ).fetchall()

    top_artists = conn.execute(
        """
        SELECT COALESCE(NULLIF(TRIM(artist), ''), '(missing artist)') AS label, COUNT(*) AS cnt
        FROM tracks
        GROUP BY LOWER(label)
        ORDER BY cnt DESC
        LIMIT 25
        """
    ).fetchall()

    top_genres = conn.execute(
        """
        SELECT COALESCE(NULLIF(TRIM(genre), ''), '(missing genre)') AS label, COUNT(*) AS cnt
        FROM tracks
        GROUP BY LOWER(label)
        ORDER BY cnt DESC
        LIMIT 20
        """
    ).fetchall()

    decades = conn.execute(
        """
        SELECT
            CASE
                WHEN year IS NULL THEN '(unknown)'
                ELSE (CAST(year / 10 AS INTEGER) * 10) || 's'
            END AS decade,
            COUNT(*) AS cnt
        FROM tracks
        GROUP BY decade
        ORDER BY decade
        """
    ).fetchall()

    dup_summary = conn.execute(
        """
        SELECT COUNT(*) AS dup_pairs, COALESCE(SUM(c - 1), 0) AS extra_copies
        FROM (
            SELECT COUNT(*) AS c
            FROM tracks
            WHERE artist IS NOT NULL AND TRIM(artist) != ''
              AND title IS NOT NULL AND TRIM(title) != ''
            GROUP BY LOWER(TRIM(artist)), LOWER(TRIM(title))
            HAVING c > 1
        )
        """
    ).fetchone()

    from collections import Counter, defaultdict

    track_keys: dict[tuple[str, str], set[str]] = defaultdict(set)
    for r in conn.execute(
        """
        SELECT LOWER(TRIM(artist)) AS a, LOWER(TRIM(title)) AS t, top_folder
        FROM tracks
        WHERE artist IS NOT NULL AND TRIM(artist) != ''
          AND title IS NOT NULL AND TRIM(title) != ''
        """
    ):
        track_keys[(r["a"], r["t"])].add(r["top_folder"] or "(root)")

    folder_pair_counts: Counter[tuple[str, str]] = Counter()
    for folders in track_keys.values():
        if len(folders) > 1:
            flist = sorted(folders)
            for i in range(len(flist)):
                for j in range(i + 1, len(flist)):
                    folder_pair_counts[(flist[i], flist[j])] += 1

    dup_folders = [
        {"f1": f1, "f2": f2, "shared": cnt}
        for (f1, f2), cnt in folder_pair_counts.most_common(12)
    ]

    sample_errors = conn.execute(
        "SELECT rel_path, error_msg FROM tracks WHERE tag_status = 'error' LIMIT 10"
    ).fetchall()

    embed_counts = conn.execute(
        "SELECT status, COUNT(*) AS cnt FROM track_embeddings GROUP BY status"
    ).fetchall()
    embed_map = {r["status"]: r["cnt"] for r in embed_counts}
    embed_ok = embed_map.get("ok", 0)
    embed_err = embed_map.get("error", 0)
    embed_rem = totals["cnt"] - embed_ok - embed_err

    hours = totals["sec"] / 3600.0
    days = hours / 24.0
    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    lines = [
        "# NeedleDrop Library Inventory Report",
        "",
        f"Generated: `{generated_at}` | Source DB: `{db_path}`",
        "",
        "## Overview",
        "",
        f"- **Audio tracks:** {totals['cnt']:,}",
        f"- **Audio size:** {_gb(totals['bytes'])} GB",
        f"- **Total duration:** {hours:,.1f} hours ({days:,.1f} days)",
        f"- **Distinct artists (by tag):** {totals['artists']:,}",
        f"- **Distinct albums (by tag):** {totals['albums']:,}",
        f"- **Non-audio files:** {non_audio_totals['cnt']:,} ({_gb(non_audio_totals['bytes'])} GB)",
        f"- **CLAP embeddings:** {embed_ok:,} ok | {embed_err:,} error | {embed_rem:,} remaining",
        "",
        "## Format Breakdown",
        "",
        "| Extension | Tracks | Size (GB) | Avg Bitrate (kbps) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for r in formats:
        lines.append(
            f"| `{r['ext']}` | {r['cnt']:,} | {_gb(r['bytes'])} | {int(r['avg_br'] / 1000) if r['avg_br'] else 0} |"
        )

    lines += [
        "",
        "## Tag Quality",
        "",
        "| Status | Tracks | Share |",
        "| --- | ---: | ---: |",
    ]
    for r in tag_health:
        pct = (100.0 * r["cnt"] / totals["cnt"]) if totals["cnt"] else 0.0
        lines.append(f"| `{r['tag_status']}` | {r['cnt']:,} | {pct:.1f}% |")

    if sample_errors:
        lines += ["", "### Sample Tag Read Errors", ""]
        for r in sample_errors:
            lines.append(f"- `{r['rel_path']}` — {r['error_msg']}")

    lines += [
        "",
        "## Duplicate Candidates (exact Artist + Title match)",
        "",
        f"- **Duplicate (artist, title) pairs:** {dup_summary['dup_pairs']:,}",
        f"- **Extra duplicate copies:** {dup_summary['extra_copies']:,}",
        "",
    ]
    if dup_folders:
        lines += [
            "| Folder A | Folder B | Shared Tracks |",
            "| --- | --- | ---: |",
        ]
        for r in dup_folders:
            lines.append(f"| `{r['f1']}` | `{r['f2']}` | {r['shared']:,} |")

    lines += [
        "",
        "## Top 25 Artists",
        "",
        "| Artist | Tracks |",
        "| --- | ---: |",
    ]
    for r in top_artists:
        lines.append(f"| {r['label']} | {r['cnt']:,} |")

    lines += [
        "",
        "## Top 20 Genres",
        "",
        "| Genre | Tracks |",
        "| --- | ---: |",
    ]
    for r in top_genres:
        lines.append(f"| {r['label']} | {r['cnt']:,} |")

    lines += [
        "",
        "## Decade Distribution",
        "",
        "| Decade | Tracks |",
        "| --- | ---: |",
    ]
    for r in decades:
        lines.append(f"| {r['decade']} | {r['cnt']:,} |")

    if non_audio:
        lines += [
            "",
            "## Non-Audio Files (Top 15 Extensions)",
            "",
            "| Extension | Files | Size (GB) |",
            "| --- | ---: | ---: |",
        ]
        for r in non_audio:
            lines.append(f"| `{r['ext']}` | {r['count']:,} | {_gb(r['total_bytes'])} |")

    report = "\n".join(lines) + "\n"
    if out_path:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(report, encoding="utf-8")
    conn.close()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate inventory report from SQLite DB.")
    parser.add_argument("--db", default="data/library.db", help="Path to SQLite index DB.")
    parser.add_argument("--out", default="data/inventory_report.md", help="Markdown output path.")
    args = parser.parse_args()
    text = generate_report(args.db, args.out)
    print(text)
    print(f"Saved report to {args.out}")


if __name__ == "__main__":
    main()
