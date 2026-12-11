"""Read-only dump of one BotaniSense account's photos, photo embeddings and
diary entries, for offline diary <-> Immich matching experiments.

Runs in the BotaniSense server venv (firebase_admin + service account):

    GOOGLE_APPLICATION_CREDENTIALS=<sa.json> <botaniq>/server/.venv/bin/python -I \
        scripts/botanisense_cloud_dump.py --uid <uid> --out out/botanisense_match

Writes photos.jsonl, entries.jsonl, emb_ids.json + emb.npy. Never writes to
Firestore.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import firebase_admin
from firebase_admin import credentials, firestore


def _boxes(p: dict) -> list:
    res = ((p.get("processingMetadata") or {}).get("result")) or []
    out = []
    if isinstance(res, list):
        for i, r in enumerate(res):
            if isinstance(r, dict) and r.get("box_2d"):
                out.append({
                    "i": i,
                    "box_2d": r.get("box_2d"),
                    "name": r.get("commonName") or r.get("scientificName") or r.get("name"),
                    "speciesId": r.get("speciesId"),
                })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--uid", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    firebase_admin.initialize_app(credentials.ApplicationDefault())
    db = firestore.client()
    user = db.collection("users").document(a.uid)

    with open(out / "photos.jsonl", "w") as f:
        for d in user.collection("photos").stream():
            p = d.to_dict()
            md = p.get("metadata") or {}
            ex = p.get("clientExif") or {}
            cap = p.get("capturedAt")
            f.write(json.dumps({
                "id": d.id,
                "originalName": p.get("originalName"),
                "capturedAt": cap.isoformat() if hasattr(cap, "isoformat") else cap,
                "capturedTimestamp": md.get("capturedTimestamp"),
                "dateTimeOriginal": ex.get("DateTimeOriginal"),
                "offsetTimeOriginal": ex.get("OffsetTimeOriginal"),
                "lat": ex.get("latitude", ex.get("GPS_LATITUDE_DECIMAL")),
                "lon": ex.get("longitude", ex.get("GPS_LONGITUDE_DECIMAL")),
                "width": md.get("width") or ex.get("ExifImageWidth") or ex.get("ImageWidth"),
                "height": md.get("height") or ex.get("ExifImageHeight") or ex.get("ImageLength"),
                "model": ex.get("Model"),
                "localPhotoId": md.get("localPhotoId"),
                "downloadURL": p.get("downloadURL"),
                "detectedSpeciesIds": p.get("detectedSpeciesIds"),
                "boxes": _boxes(p),
            }, default=str) + "\n")

    ids, vecs = [], []
    for d in user.collection("photoEmbeddings").stream():
        e = d.to_dict()
        w = e.get("whole")
        if w is None:
            continue
        v = np.asarray(list(w), dtype=np.float32)
        if v.shape != (768,):
            continue
        ids.append({"id": d.id, "modelVersion": e.get("modelVersion"), "source": e.get("source")})
        vecs.append(v)
    (out / "emb_ids.json").write_text(json.dumps(ids))
    np.save(out / "emb.npy", np.stack(vecs) if vecs else np.zeros((0, 768), np.float32))

    with open(out / "entries.jsonl", "w") as f:
        for d in user.collection("plantDiaryEntries").stream():
            e = d.to_dict()
            ts = e.get("timestamp")
            f.write(json.dumps({
                "id": d.id,
                "kind": e.get("kind"),
                "timestamp": ts.isoformat() if hasattr(ts, "isoformat") else ts,
                "photoDocIds": e.get("photoDocIds") or [],
                "photoBoxes": e.get("photoBoxes"),
                "tags": [
                    {k: t.get(k) for k in ("type", "id", "name", "plantName", "instanceName")}
                    for t in (e.get("tags") or []) if isinstance(t, dict)
                ],
                "notes": (e.get("notes") or "")[:200],
            }, default=str) + "\n")
    print(f"photos/entries/embeddings written to {out} ({len(ids)} vectors)")


if __name__ == "__main__":
    main()
