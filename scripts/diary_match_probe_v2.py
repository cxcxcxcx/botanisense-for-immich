"""Probe v2: cloud photo -> Immich asset, with S0 same-model verification.

    set -a; . ./.env; set +a
    .venv/bin/python scripts/diary_match_probe_v2.py out/botanisense_match

Candidates: Immich images within +-6 s of the cloud capture time (Samsung
motion photos put the still 2-5 s before the shutter time the phone records),
plus filename hits (original name, and the Samsung-style name rebuilt from
EXIF DateTimeOriginal). Each candidate's Immich preview is encoded with the
same BioCLIP-Mobile S0-2M package the phones use, and compared with the
cloud photo's stored vector.
"""
from __future__ import annotations

import io
import json
import os
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mobile_engine import MobileEngine  # noqa: E402

WINDOW_S = 6


def stem(n: str | None) -> str:
    return re.sub(r"\.[A-Za-z0-9]+$", "", n or "").lower()


def samsung_name(dto: str | None) -> str | None:
    m = re.match(r"(\d{4}):(\d\d):(\d\d) (\d\d):(\d\d):(\d\d)", dto or "")
    return "".join(m.groups()[:3]) + "_" + "".join(m.groups()[3:]) if m else None


def main() -> None:
    dump = Path(sys.argv[1])
    photos = [json.loads(l) for l in open(dump / "photos.jsonl")]
    emb_ids = [e["id"] for e in json.loads((dump / "emb_ids.json").read_text())]
    cemb = np.load(dump / "emb.npy")
    cvec = {pid: cemb[i] / np.linalg.norm(cemb[i]) for i, pid in enumerate(emb_ids)}

    base, key = os.environ["IMMICH_BASE_URL"], os.environ["IMMICH_API_KEY"]
    H = {"x-api-key": key}
    eng = MobileEngine("data/models/bioclip-mobile-s0-2M")
    vcache: dict[str, np.ndarray] = {}

    def search(c: httpx.Client, body: dict) -> list[dict]:
        r = c.post(f"{base}/api/search/metadata", headers=H,
                   json={**body, "type": "IMAGE", "size": 100})
        return [i for i in r.json()["assets"]["items"] if i.get("visibility") != "hidden"]

    def encode(c: httpx.Client, aid: str) -> np.ndarray:
        if aid not in vcache:
            r = c.get(f"{base}/api/assets/{aid}/thumbnail", headers=H, params={"size": "preview"})
            img = Image.open(io.BytesIO(r.content)).convert("RGB")
            vcache[aid] = np.asarray(eng.create_image_features([img]))[0]
        return vcache[aid]

    rows = []
    with httpx.Client(timeout=60) as c:
        for n, p in enumerate(photos):
            cands: dict[str, dict] = {}
            t = datetime.fromisoformat(p["capturedAt"]) if p["capturedAt"] else None
            if t:
                for i in search(c, {"takenAfter": (t - timedelta(seconds=WINDOW_S)).isoformat(),
                                    "takenBefore": (t + timedelta(seconds=WINDOW_S)).isoformat()}):
                    d = (datetime.fromisoformat(i["fileCreatedAt"].replace("Z", "+00:00")) - t).total_seconds()
                    cands.setdefault(i["id"], {"name": i["originalFileName"], "dt": d, "via": set()})["via"].add("time")
            names = {stem(p["originalName"])}
            sn = samsung_name(p["dateTimeOriginal"])
            if sn:
                names.add(sn.lower())
            for nm in names:
                if not nm or re.fullmatch(r"\d{6,}", nm):
                    continue  # empty, or an Android MediaStore id rather than a filename
                for i in search(c, {"originalFileName": nm}):
                    if stem(i["originalFileName"]) != nm:
                        continue
                    d = (datetime.fromisoformat(i["fileCreatedAt"].replace("Z", "+00:00")) - t).total_seconds() if t else None
                    cands.setdefault(i["id"], {"name": i["originalFileName"], "dt": d, "via": set()})["via"].add("name")
            v = cvec.get(p["id"])
            out = []
            for aid, cd in list(cands.items())[:30]:
                cos = float(encode(c, aid) @ v) if v is not None else None
                out.append({"asset": aid, "name": cd["name"], "dt": cd["dt"],
                            "via": sorted(cd["via"]), "cos": cos})
            out.sort(key=lambda x: -(x["cos"] or -1))
            rows.append({"id": p["id"], "originalName": p["originalName"],
                         "capturedAt": p["capturedAt"], "cands": out})
            if n % 50 == 0:
                print(n, file=sys.stderr)
    (dump / "probe_v2.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))

    best = [r["cands"][0]["cos"] for r in rows if r["cands"] and r["cands"][0]["cos"] is not None]
    second = [r["cands"][1]["cos"] for r in rows
              if len(r["cands"]) > 1 and r["cands"][1]["cos"] is not None
              and stem(r["cands"][1]["name"]) != stem(r["cands"][0]["name"])]
    print(f"photos={len(rows)} with_cands={sum(1 for r in rows if r['cands'])}")
    print("best cos hist:", np.histogram(best, bins=[0, .5, .7, .8, .9, .95, .98, 1.01])[0].tolist())
    print("2nd (different stem) cos hist:", np.histogram(second, bins=[0, .5, .7, .8, .9, .95, .98, 1.01])[0].tolist())


if __name__ == "__main__":
    main()
