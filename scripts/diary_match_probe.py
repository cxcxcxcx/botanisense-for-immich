"""Offline probe: how well do BotaniSense cloud photos map onto local Immich
assets, by filename, capture time and embedding?

    .venv/bin/python scripts/diary_match_probe.py out/botanisense_match data/prod/state.db

Reads the dump from botanisense_cloud_dump.py and the state DB read-only.
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys
from bisect import bisect_left
from datetime import datetime
from pathlib import Path

import numpy as np


def ts(s: str | None) -> float | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def stem(name: str | None) -> str:
    return re.sub(r"\.[A-Za-z0-9]+$", "", (name or "")).lower()


def samsung_name(dto: str | None) -> str | None:
    # "2026:03:11 09:38:58" -> "20260311_093858"
    m = re.match(r"(\d{4}):(\d\d):(\d\d) (\d\d):(\d\d):(\d\d)", dto or "")
    return "".join(m.groups()[:3]) + "_" + "".join(m.groups()[3:]) if m else None


def main() -> None:
    dump, dbp = Path(sys.argv[1]), sys.argv[2]
    photos = [json.loads(l) for l in open(dump / "photos.jsonl")]
    emb_ids = [e["id"] for e in json.loads((dump / "emb_ids.json").read_text())]
    cemb = np.load(dump / "emb.npy")
    crow = {pid: i for i, pid in enumerate(emb_ids)}

    conn = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
    assets = conn.execute(
        "SELECT asset_id, original_file_name, captured_at FROM assets").fetchall()
    by_stem: dict[str, list[str]] = {}
    times = []
    for aid, fn, cap in assets:
        by_stem.setdefault(stem(fn), []).append(aid)
        t = ts(cap)
        if t is not None:
            times.append((t, aid))
    times.sort()
    tkeys = [t for t, _ in times]
    lids, lvecs = [], []
    for aid, dim, blob in conn.execute("SELECT asset_id, dim, vector FROM embeddings"):
        lids.append(aid)
        lvecs.append(np.frombuffer(blob, dtype=np.float32, count=dim))
    L = np.stack(lvecs)
    L /= np.linalg.norm(L, axis=1, keepdims=True)
    lrow = {a: i for i, a in enumerate(lids)}
    fname = {a: fn for a, fn, _ in assets}

    stats = dict(n=len(photos), name=0, sname=0, t2=0, t_any=0, both=0, emb_top1=0,
                 emb_top1_agree=0, none=0)
    pos, neg, ranks, rows = [], [], [], []
    for p in photos:
        name_hits = set(by_stem.get(stem(p["originalName"]), []))
        sn = samsung_name(p["dateTimeOriginal"])
        sname_hits = set(by_stem.get(sn.lower(), [])) if sn else set()
        t = ts(p["capturedAt"])
        thits: list[tuple[float, str]] = []
        if t is not None:
            i = bisect_left(tkeys, t - 2)
            while i < len(times) and times[i][0] <= t + 2:
                thits.append((abs(times[i][0] - t), times[i][1]))
                i += 1
        stats["name"] += bool(name_hits)
        stats["sname"] += bool(sname_hits)
        stats["t2"] += len(thits) == 1
        stats["t_any"] += bool(thits)
        th = {a for _, a in thits}
        truth = (name_hits | sname_hits) & th if (name_hits | sname_hits) else (th if len(th) == 1 else set())
        stats["both"] += bool((name_hits | sname_hits) & th)
        if not (name_hits or sname_hits or thits):
            stats["none"] += 1
        v = cemb[crow[p["id"]]] if p["id"] in crow else None
        best = None
        if v is not None:
            v = v / np.linalg.norm(v)
            sims = L @ v
            top = int(np.argmax(sims))
            best = (lids[top], float(sims[top]))
            stats["emb_top1"] += 1
            for a in truth:
                if a in lrow:
                    s = float(sims[lrow[a]])
                    pos.append(s)
                    ranks.append(int((sims > s).sum()) + 1)
                    stats["emb_top1_agree"] += lids[top] == a
            if truth:
                mask = np.ones(len(lids), bool)
                for a in truth:
                    if a in lrow:
                        mask[lrow[a]] = False
                neg.append(float(sims[mask].max()))
        rows.append({
            "id": p["id"], "originalName": p["originalName"], "capturedAt": p["capturedAt"],
            "name_hits": [fname[a] for a in name_hits], "sname_hits": [fname[a] for a in sname_hits],
            "time_hits": [(round(d, 2), fname[a]) for d, a in thits],
            "truth": [fname[a] for a in truth],
            "emb_best": (fname.get(best[0]), round(best[1], 3)) if best else None,
        })
    print(json.dumps(stats, indent=1))
    if pos:
        pos_a, neg_a, r = np.array(pos), np.array(neg), np.array(ranks)
        print(f"true-pair cross-model cos: n={len(pos_a)} p5={np.percentile(pos_a,5):.3f} "
              f"median={np.median(pos_a):.3f} min={pos_a.min():.3f}")
        print(f"best non-match cos:        p50={np.median(neg_a):.3f} p95={np.percentile(neg_a,95):.3f} max={neg_a.max():.3f}")
        print(f"rank of true asset: top1={np.mean(r==1):.2%} top5={np.mean(r<=5):.2%} top20={np.mean(r<=20):.2%} median={np.median(r):.0f}")
    (dump / "probe_rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
