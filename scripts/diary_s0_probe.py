"""Calibrate the same-plant fallback that seeds with the CLOUD photos' own
BioCLIP-Mobile (S0) vectors against the library's S0 index.

Leave-one-out per plant, like diary_similar_probe.py (teacher: 75% top-10,
85% top-30), but every seed is a cloud vector — the worst case, where no
diary photo of the plant is scanned locally.

    .venv/bin/python scripts/diary_s0_probe.py out/botanisense_match data/prod/state.db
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

MV = "bioclip-mobile-s0-2M/09f6d979"


def main() -> None:
    dump, dbp = Path(sys.argv[1]), sys.argv[2]
    ids = [e["id"] for e in json.loads((dump / "emb_ids.json").read_text())]
    E = np.load(dump / "emb.npy")
    cvec = {pid: E[i] / np.linalg.norm(E[i]) for i, pid in enumerate(ids)}
    entries = [json.loads(l) for l in open(dump / "entries.jsonl")]

    conn = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    links = storage.fetch_botanisense_links(conn)
    idx = storage.s0_index(conn, MV)
    M, aids = idx["matrix"], idx["asset_ids"]
    pos = {a: i for i, a in enumerate(aids)}
    print(f"S0 index: {len(aids)} scanned assets")

    plants: dict[str, set] = defaultdict(set)
    for e in entries:
        for t in e["tags"]:
            if t.get("type") == "plant":
                plants[t["id"]] |= set(e["photoDocIds"])

    def assets(pid):
        l = links.get(pid) or {}
        return set(l.get("asset_ids") or []) if l.get("status") == "matched" else set()

    ranks, true_sims, rank10, rank30 = [], [], [], []
    for tag, ps in plants.items():
        ps = [p for p in ps if p in cvec]
        if len(ps) < 2:
            continue
        for held in ps:
            target = [a for a in assets(held) if a in pos]
            if not target:
                continue
            seeds = [p for p in ps if p != held]
            excl = set().union(*(assets(p) for p in seeds)) - set(target)
            if set(target) & set().union(*(assets(p) for p in seeds)):
                continue  # same photo in two entries
            sims = (M @ np.stack([cvec[p] for p in seeds]).T).max(1)
            order = [aids[i] for i in np.argsort(-sims) if aids[i] not in excl]
            r = min(order.index(a) + 1 for a in target)
            ranks.append(r)
            true_sims.append(max(float(sims[pos[a]]) for a in target))
            s_sorted = np.sort(np.array([sims[pos[a]] for a in order[:40]]))[::-1]
            rank10.append(float(s_sorted[9]))
            rank30.append(float(s_sorted[29]))
    r = np.array(ranks)
    print(f"LOO n={len(r)} top10={np.mean(r <= 10):.0%} top30={np.mean(r <= 30):.0%} "
          f"top100={np.mean(r <= 100):.0%} median={np.median(r):.0f}")
    print("true-hit cos p10/p25/p50:", np.percentile(true_sims, [10, 25, 50]).round(3).tolist())
    print("cos at rank 10 / 30 (median):", round(float(np.median(rank10)), 3), round(float(np.median(rank30)), 3))


if __name__ == "__main__":
    main()
