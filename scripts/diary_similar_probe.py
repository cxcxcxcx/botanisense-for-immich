"""Probe: does "seed = this plant's diary photos" find the plant's OTHER diary
photos in the local library? Leave-one-out per plant tag.

    .venv/bin/python scripts/diary_similar_probe.py out/botanisense_match data/prod/state.db

Seeds are the local assets matched to the plant's diary photos (probe_v2.json,
S0-verified). Box seed = the local detection with the best IoU against the
diary's photoBoxes entry; whole seed = the asset's whole-image vector.
Read-only on the DB.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import storage  # noqa: E402

MV = "teacher:bioclip-2"


def iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    u = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / u if u > 0 else 0.0


def main() -> None:
    dump, dbp = Path(sys.argv[1]), sys.argv[2]
    rows = json.loads((dump / "probe_v2.json").read_text())
    match: dict[str, list[str]] = {}
    for r in rows:
        c = [x for x in r["cands"] if x["cos"] is not None]
        if c and c[0]["cos"] >= 0.85:
            b = c[0]
            match[r["id"]] = [x["asset"] for x in c if x["cos"] >= b["cos"] - 0.005]
    entries = [json.loads(l) for l in open(dump / "entries.jsonl")]

    conn = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    idx = storage._bbox_index(conn, MV, True)
    M, asset_by_pos, pos_of = idx["matrix"], idx["asset_by_pos"], idx["index"]
    dets = defaultdict(list)
    for d in conn.execute("SELECT d.id, d.asset_id, d.x, d.y, d.w, d.h FROM detections d "
                          "JOIN bbox_embeddings e ON e.detection_id=d.id WHERE e.model_version=?", (MV,)):
        dets[d["asset_id"]].append(d)

    # plant tag -> list of (cloud photo id, cloud box [y0,x0,y1,x1] 0..1000 or None)
    plants: dict[str, list] = defaultdict(list)
    names = {}
    for e in entries:
        for t in e["tags"]:
            if t.get("type") != "plant":
                continue
            names[t["id"]] = t.get("instanceName") or t.get("plantName") or t.get("name")
            for pid in e["photoDocIds"]:
                plants[t["id"]].append((pid, (e.get("photoBoxes") or {}).get(pid)))

    ious = []

    def seed_rows(pid, box, mode):
        out = []
        for aid in match.get(pid, []):
            if mode == "box" and box:
                y0, x0, y1, x1 = [v / 1000 for v in box]
                best = max(((iou((x0, y0, x1, y1), (d["x"], d["y"], d["x"] + d["w"], d["y"] + d["h"])), d["id"])
                            for d in dets.get(aid, [])), default=(0, None))
                ious.append(best[0])
                if best[1] is not None and best[0] >= 0.3:
                    out.append(pos_of[("box", best[1])])
                    continue
            if ("photo", aid) in pos_of:
                out.append(pos_of[("photo", aid)])
        return out[:1]

    for mode in ("whole", "box"):
        ranks, sims_pos = [], []
        n_plants = 0
        for tag, items in plants.items():
            items = list(dict.fromkeys((p, tuple(b) if b else None) for p, b in items))
            local = [(p, b) for p, b in items if p in match and any(a in set(asset_by_pos) for a in match[p])]
            if len(local) < 2:
                continue
            n_plants += 1
            for i, (pid, box) in enumerate(local):
                q = seed_rows(pid, box, mode)
                if not q:
                    continue
                sims = M @ M[q[0]]
                best_per_asset: dict[str, float] = {}
                for pos in np.argsort(-sims)[:3000]:
                    a = asset_by_pos[pos]
                    if a not in best_per_asset:
                        best_per_asset[a] = float(sims[pos])
                order = sorted(best_per_asset, key=lambda a: -best_per_asset[a])
                own = set(match[pid])
                order = [a for a in order if a not in own]
                rank_of = {a: k + 1 for k, a in enumerate(order)}
                for pj, _ in local[:i] + local[i + 1:]:
                    rs = [rank_of[a] for a in match[pj] if a in rank_of]
                    if set(match[pj]) & own:
                        continue
                    ranks.append(min(rs) if rs else 10**6)
                    if rs:
                        sims_pos.append(best_per_asset[order[min(rs) - 1]])
        r = np.array(ranks)
        print(f"[{mode}] plants={n_plants} pairs={len(r)} top10={np.mean(r<=10):.0%} "
              f"top30={np.mean(r<=30):.0%} top100={np.mean(r<=100):.0%} median={np.median(r):.0f} "
              f"pos-sim p25/p50={np.percentile(sims_pos,25):.3f}/{np.median(sims_pos):.3f}")
    if ious:
        print("box IoU (diary box vs best local detection):", np.percentile(ious, [10, 25, 50, 75]).round(2).tolist())


if __name__ == "__main__":
    main()
