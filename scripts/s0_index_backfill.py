"""Fill `s0_embeddings` for every scanned asset: BioCLIP-Mobile S0 vectors of
the Immich previews, so a BotaniSense cloud photo's own vector can search the
library (the same-plant fallback when a diary photo's library copy isn't
scanned). Resumable: assets that already have a current-version row are
skipped. Writes in small batches; safe next to the running server.

    set -a; . ./.env; set +a
    .venv/bin/python scripts/s0_index_backfill.py --db data/prod/state.db \
        --package data/models/bioclip-mobile-s0-2M
"""
from __future__ import annotations

import argparse
import io
import os
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import storage  # noqa: E402
from diary_match import S0Verifier, preprocess  # noqa: E402
from immich_client import ImmichClient  # noqa: E402

BATCH = 16


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--package", default="data/models/bioclip-mobile-s0-2M")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()

    ver = S0Verifier(a.package)
    if not ver.available:
        sys.exit(f"no S0 package at {a.package}")
    mv = ver.model_version
    storage.init_db(a.db)  # applies the s0_embeddings table if missing
    with storage.connect(a.db) as conn:
        todo = [r[0] for r in conn.execute(
            """SELECT e.asset_id FROM embeddings e
               LEFT JOIN s0_embeddings s ON s.asset_id = e.asset_id AND s.model_version = ?
               WHERE s.asset_id IS NULL ORDER BY e.asset_id""", (mv,))]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(todo)} assets to encode ({mv})", flush=True)

    client = ImmichClient(base_url=os.environ["IMMICH_BASE_URL"], timeout=60.0)
    sess = ver._get_session()
    name = sess.get_inputs()[0].name

    def load(aid: str):
        try:
            return aid, preprocess(Image.open(io.BytesIO(client.thumbnail(aid))))
        except Exception as e:  # deleted in Immich, unreadable preview
            return aid, e

    t0 = time.time()
    done = failed = 0
    with ThreadPoolExecutor(a.threads) as pool:
        for start in range(0, len(todo), BATCH):
            got = list(pool.map(load, todo[start:start + BATCH]))
            ok = [(aid, x) for aid, x in got if isinstance(x, np.ndarray)]
            failed += len(got) - len(ok)
            if ok:
                out = np.asarray(sess.run(None, {name: np.stack([x for _, x in ok])})[0], dtype=np.float32)
                out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
                with storage.connect(a.db) as conn:
                    storage.upsert_s0_embeddings(conn, ((aid, mv, v) for (aid, _), v in zip(ok, out)))
                done += len(ok)
            if (start // BATCH) % 50 == 0:
                rate = done / max(time.time() - t0, 1e-6)
                print(f"{done}/{len(todo)} ok, {failed} failed, {rate:.1f}/s, "
                      f"eta {(len(todo) - done) / max(rate, 1e-6) / 60:.0f} min", flush=True)
    print(f"done: {done} encoded, {failed} failed in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
