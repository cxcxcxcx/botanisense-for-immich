"""BotaniSense diary <-> Immich library.

Two questions, asked from a diary entry in the BotaniSense cloud app:

1. **Which Immich asset IS this cloud photo?** (`match_photo`)
   Phones back up to Immich, so most diary photos have an original in the
   library. Candidates come from capture time and filename; the cloud
   photo's stored BioCLIP-Mobile vector confirms them when the same
   package is available locally.

2. **Which other local photos are probably the same plant?**
   (`similar_to_seeds`) The matched originals become seeds; their plant
   box (picked by IoU against the diary's `photoBoxes`) and whole-photo
   teacher vectors are scored against every local box and photo.

Measured on one real account (403 cloud photos vs a 344k-asset Immich,
2026-12-03, scripts/diary_match_probe_v2.py + diary_similar_probe.py):

- 370/403 matched with S0 verification; true pairs cos >= .95 for 366, the
  rest .88-.94 (cloud-side crops/recompression). Without the vector, the
  time/name heuristic agrees with the verified pick 363/371 (the 8 misses
  are bursts and Samsung motion-photo offsets).
- Samsung motion photos: the phone records the shutter time, Immich's
  still is 2-5 s earlier (its hidden .mp4 matches exactly) -> +-6 s window.
- Cloud `originalName` is often an Android MediaStore id ("1000011520"),
  so the Samsung-style name is rebuilt from EXIF DateTimeOriginal.
- In-app camera uploads ("camera-<epoch ms>.jpg") carry no EXIF; the
  epoch ms in the name is the capture time.
- Same-plant recall, leave-one-out with all other diary photos of the
  plant as seeds: 75% of held-out photos in the top 10, 85% in the top 30.
- The cloud S0 vector vs the local teacher vector of the SAME photo is
  only ~.73 cosine, no better than the best non-match, so the cloud
  vector is never compared with teacher vectors directly.
"""
from __future__ import annotations

import io
import json
import logging
import os
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol

import numpy as np

_log = logging.getLogger(__name__)

WINDOW_S = 6.0               # capture-time window (motion photos: still is 2-5 s early)
GALLERY_BEFORE_S = 90.0      # "gallery-<ms>" is the pick time, shortly after capture at best
SAME_COS_EPS = 0.005         # copies of one photo (HEIC+JPG, re-imports) score within this
STRONG_COS, STRONG_MARGIN = 0.95, 0.01
WEAK_COS, WEAK_MARGIN = 0.85, 0.03
NAME_COS = 0.90
NAME_TIME_COS = 0.98
MAX_CANDIDATES = 30
# Same picture by S0 vector alone, for photos time/filename can't place
# (in-app camera saves, Reddit/RDT saves, re-exports). On the user's diary
# the 11 recovered photos scored .9983-.9998; burst neighbours of a matched
# photo (a different frame seconds apart) reached .9949, so the bar sits
# between.
S0_SAME_PHOTO_COS = 0.997
BOX_IOU_MIN = 0.3


# ---------- inputs -----------------------------------------------------------


@dataclass
class CloudPhoto:
    id: str
    original_name: str | None = None
    captured_at: str | None = None          # ISO 8601 (UTC) as stored by the cloud
    date_time_original: str | None = None   # EXIF "YYYY:MM:DD HH:MM:SS", local time
    vector: list[float] | None = None       # photoEmbeddings/{id}.whole
    model_version: str | None = None        # photoEmbeddings/{id}.modelVersion

    @classmethod
    def from_payload(cls, d: dict) -> "CloudPhoto":
        vec = d.get("vector")
        if vec is not None and (not isinstance(vec, list) or len(vec) != 768):
            vec = None
        return cls(
            id=str(d["id"]),
            original_name=d.get("originalName") or d.get("original_name"),
            captured_at=d.get("capturedAt") or d.get("captured_at"),
            date_time_original=d.get("dateTimeOriginal") or d.get("date_time_original"),
            vector=vec,
            model_version=d.get("modelVersion") or d.get("model_version"),
        )


class AssetSource(Protocol):
    def search_metadata(self, body: dict) -> list[dict]: ...
    def thumbnail(self, asset_id: str) -> bytes: ...


# ---------- names and times --------------------------------------------------

_EXT_RE = re.compile(r"(_original)?\.[a-z0-9]+$")
_DTO_RE = re.compile(r"(\d{4}):(\d\d):(\d\d) (\d\d):(\d\d):(\d\d)")
_APP_MS_RE = re.compile(r"^(camera|gallery)-(\d{13})")


def stem(name: str | None) -> str:
    """Filename without extension (and Immich/iOS `_Original` suffix), lowercased."""
    return _EXT_RE.sub("", (name or "").strip().lower())


def samsung_name(dto: str | None) -> str | None:
    """EXIF "2026:03:11 09:38:58" -> "20260311_093858" (Samsung camera naming)."""
    m = _DTO_RE.match(dto or "")
    if not m:
        return None
    g = m.groups()
    return "".join(g[:3]) + "_" + "".join(g[3:])


def _is_filename_key(s: str) -> bool:
    """Keep only stems that name a real file: not an Android MediaStore id,
    not an iOS PHAsset identifier, not the in-app camera/gallery names."""
    if not s or re.fullmatch(r"\d{6,}", s):
        return False
    if "/l0/" in s or _APP_MS_RE.match(s):
        return False
    return True


def _distinctive(s: str) -> bool:
    """A name unlikely to repeat across years: contains a date/time stamp
    (Samsung 20260311_093858, PXL_20211031_..., "2022-04-16 17.17.19"), not
    a counter like IMG_1459 that wraps every 10k photos."""
    return bool(re.search(r"(19|20)\d{2}[-_.]?\d{2}[-_.]?\d{2}", s))


def filename_keys(p: CloudPhoto) -> set[str]:
    keys = {stem(p.original_name)}
    sn = samsung_name(p.date_time_original)
    if sn:
        keys.add(sn)
    return {k for k in keys if _is_filename_key(k)}


def _parse_ts(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        t = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def anchor_windows(p: CloudPhoto) -> list[tuple[datetime, datetime, datetime]]:
    """(anchor, after, before) capture-time windows to search Immich with."""
    out = []
    t = _parse_ts(p.captured_at)
    if t:
        out.append((t, t - timedelta(seconds=WINDOW_S), t + timedelta(seconds=WINDOW_S)))
    m = _APP_MS_RE.match(stem(p.original_name))
    if m:
        a = datetime.fromtimestamp(int(m.group(2)) / 1000, timezone.utc)
        before = GALLERY_BEFORE_S if m.group(1) == "gallery" else WINDOW_S
        if not t or abs((a - t).total_seconds()) > WINDOW_S:
            out.append((a, a - timedelta(seconds=before), a + timedelta(seconds=WINDOW_S)))
    return out


# ---------- candidates -------------------------------------------------------


@dataclass
class Candidate:
    asset_id: str
    name: str
    dt: float | None                   # seconds vs the anchor; None = no usable time
    via: set[str] = field(default_factory=set)
    cos: float | None = None

    def as_dict(self) -> dict:
        return {
            "asset_id": self.asset_id,
            "name": self.name,
            "dt": None if self.dt is None else round(self.dt, 2),
            "via": sorted(self.via),
            "cos": None if self.cos is None else round(self.cos, 4),
        }


def _visible_images(items: Iterable[dict]) -> list[dict]:
    return [
        i for i in items
        if i.get("type", "IMAGE") == "IMAGE"
        and i.get("visibility", "timeline") != "hidden"
        and not i.get("isTrashed")
    ]


def _asset_time(i: dict) -> datetime | None:
    return _parse_ts(i.get("fileCreatedAt") or i.get("localDateTime"))


def gather_candidates(src: AssetSource, p: CloudPhoto) -> dict[str, Candidate]:
    cands: dict[str, Candidate] = {}
    windows = anchor_windows(p)
    anchor = windows[0][0] if windows else None
    for a, after, before in windows:
        for i in _visible_images(src.search_metadata({
            "takenAfter": after.isoformat(), "takenBefore": before.isoformat(),
            "type": "IMAGE", "size": 100,
        })):
            at = _asset_time(i)
            dt = (at - a).total_seconds() if at else None
            c = cands.setdefault(i["id"], Candidate(i["id"], i.get("originalFileName", ""), dt))
            c.via.add("time")
    for key in filename_keys(p):
        for i in _visible_images(src.search_metadata({"originalFileName": key, "type": "IMAGE", "size": 50})):
            if stem(i.get("originalFileName")) != key:
                continue  # Immich's filename search is a substring match
            at = _asset_time(i)
            dt = (at - anchor).total_seconds() if (at and anchor) else None
            c = cands.setdefault(i["id"], Candidate(i["id"], i.get("originalFileName", ""), dt))
            c.via.add("name")
    return dict(list(cands.items())[:MAX_CANDIDATES])


# ---------- decision ---------------------------------------------------------


def _copies(best: Candidate, cands: list[Candidate], verified: bool) -> list[Candidate]:
    """Other assets that are the same photo as `best` (HEIC+JPG pairs,
    `_Original` + edit, the same file imported twice under another name)."""
    out = []
    for c in cands:
        if c is best:
            out.append(c)
            continue
        if stem(c.name) == stem(best.name) and (
            not verified or (c.cos is not None and c.cos >= best.cos - 0.02)
        ):
            out.append(c)
            continue
        if verified and c.cos is not None and c.cos >= best.cos - SAME_COS_EPS and (
            c.dt is None or best.dt is None or abs(c.dt - best.dt) <= 1.0
        ):
            out.append(c)
    return out


def decide(cands: list[Candidate], verified: bool) -> dict:
    """Pick the matching asset(s). `verified` = every candidate has a
    same-model cosine against the cloud vector."""
    if not cands:
        return {"status": "none", "method": "s0" if verified else "heuristic",
                "asset_id": None, "asset_ids": [], "score": None, "candidates": []}

    if verified:
        ranked = sorted(cands, key=lambda c: -(c.cos if c.cos is not None else -1))
        best = ranked[0]
        same = _copies(best, ranked, True)
        others = [c for c in ranked if c not in same]
        margin = best.cos - (others[0].cos if others else 0.0)
        ok = (
            ("name" in best.via and "time" in best.via and best.cos >= NAME_TIME_COS)
            or (best.cos >= STRONG_COS and margin >= STRONG_MARGIN)
            or (best.cos >= WEAK_COS and "time" in best.via and margin >= WEAK_MARGIN)
            or (best.cos >= NAME_COS and "name" in best.via and margin >= WEAK_MARGIN)
        )
        status = "matched" if ok else ("ambiguous" if best.cos >= WEAK_COS else "none")
        method = "s0"
    else:
        timed = [c for c in cands if c.dt is not None and abs(c.dt) <= WINDOW_S]
        pool = (
            [c for c in timed if "name" in c.via]
            or [c for c in timed if "time" in c.via]
            or [c for c in cands if "name" in c.via and _distinctive(stem(c.name))]
        )
        if not pool:
            return {"status": "none", "method": "heuristic", "asset_id": None,
                    "asset_ids": [], "score": None,
                    "candidates": [c.as_dict() for c in cands[:5]]}
        best = min(pool, key=lambda c: abs(c.dt) if c.dt is not None else 1e12)
        same = _copies(best, cands, False)
        rivals = [c for c in pool if c not in same and c.dt is not None and best.dt is not None
                  and abs(abs(c.dt) - abs(best.dt)) < 1.0]
        status = "matched" if not rivals else "ambiguous"
        ranked = [best] + [c for c in cands if c is not best]
        method = "heuristic"

    return {
        "status": status,
        "method": method,
        "asset_id": best.asset_id if status == "matched" else None,
        "asset_ids": [c.asset_id for c in same] if status == "matched" else [],
        "score": None if best.cos is None else round(best.cos, 4),
        "candidates": [c.as_dict() for c in ranked[:5]],
    }


# ---------- S0 verifier ------------------------------------------------------

_INPUT = 256


def preprocess(img) -> np.ndarray:
    """(3,256,256) float32 in [0,1]: torchvision Resize(256, BILINEAR) ->
    CenterCrop(256) -> /255, without importing torch (uvicorn stays light).
    Same arithmetic as the cloud's server/photo_embeddings.preprocess."""
    from PIL import Image, ImageOps

    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    if w <= h:
        nw, nh = _INPUT, int(_INPUT * h / w)
    else:
        nw, nh = int(_INPUT * w / h), _INPUT
    img = img.resize((nw, nh), Image.BILINEAR)
    top = int(round((nh - _INPUT) / 2.0))
    left = int(round((nw - _INPUT) / 2.0))
    img = img.crop((left, top, left + _INPUT, top + _INPUT))
    return np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0


def package_model_version(package_dir: Path) -> str | None:
    """The phones' version stamp: package[/code_rev]/md5(encoder.fp16)[:8]."""
    try:
        m = json.loads((package_dir / "manifest.json").read_text())
        md5 = m["artifacts"]["encoder.fp16.onnx"]["md5"][:8]
    except (OSError, KeyError, ValueError):
        return None
    parts = [m.get("package"), m.get("code_rev") or None, md5]
    return "/".join(x for x in parts if x)


class S0Verifier:
    """Encodes Immich previews with the BioCLIP-Mobile package the phones
    use, so a candidate can be compared with the cloud photo's own vector.

    Lazy: the ORT session loads on the first verification and stays (one
    ~47 MB fp32 graph, 2 intra-op threads)."""

    def __init__(self, package_dir: str | Path):
        self.package_dir = Path(package_dir)
        self.model_version = package_model_version(self.package_dir)
        self._session = None
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return self.model_version is not None and self._encoder_path().exists()

    def _encoder_path(self) -> Path:
        fp32 = self.package_dir / "encoder.fp32.onnx"
        return fp32 if fp32.exists() else self.package_dir / "encoder.fp16.onnx"

    def _get_session(self):
        with self._lock:
            if self._session is None:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                opts.inter_op_num_threads = 1
                opts.enable_cpu_mem_arena = False
                self._session = ort.InferenceSession(
                    str(self._encoder_path()), sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                _log.info("[diary-match] S0 encoder loaded %s (%s)",
                          self._encoder_path(), self.model_version)
            return self._session

    def encode(self, image_bytes: bytes) -> np.ndarray:
        from PIL import Image

        x = preprocess(Image.open(io.BytesIO(image_bytes)))[None]
        sess = self._get_session()
        out = np.asarray(sess.run(None, {sess.get_inputs()[0].name: x})[0], dtype=np.float32)[0]
        return out / max(float(np.linalg.norm(out)), 1e-12)


def match_photo(
    src: AssetSource,
    p: CloudPhoto,
    verifier: S0Verifier | None = None,
    encode_cache: dict[str, np.ndarray] | None = None,
) -> dict:
    cands = list(gather_candidates(src, p).values())
    vec = None
    if (
        verifier is not None and verifier.available and p.vector is not None
        and p.model_version == verifier.model_version
    ):
        v = np.asarray(p.vector, dtype=np.float32)
        n = float(np.linalg.norm(v))
        vec = v / n if n > 0 else None
    verified = False
    if vec is not None and cands:
        cache = encode_cache if encode_cache is not None else {}
        try:
            for c in cands:
                if c.asset_id not in cache:
                    cache[c.asset_id] = verifier.encode(src.thumbnail(c.asset_id))
                c.cos = float(cache[c.asset_id] @ vec)
            verified = True
        except Exception:  # a thumbnail that won't load: fall back, don't fail the match
            _log.exception("[diary-match] S0 verification failed for %s", p.id)
            for c in cands:
                c.cos = None
    out = decide(cands, verified)
    if vec is not None and not cands:
        # Nothing to verify, but the vector was usable: recording 'heuristic'
        # would make every diary load retry this photo.
        out["method"] = "s0"
    out["cloud_photo_id"] = p.id
    return out


# ---------- same plant: seeds -> local library ------------------------------


def _iou(a: tuple, b: tuple) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def seed_rows(
    index: dict,
    detections_by_asset: dict[str, list[dict]],
    asset_ids: list[str],
    box: list[float] | None,
) -> list[int]:
    """Matrix rows for one diary photo: the plant box (best IoU >= 0.3
    against the diary box, [y0,x0,y1,x1] in 0..1000) and the whole photo."""
    pos_of = index["index"]
    rows: list[int] = []
    box_row = photo_row = None
    for aid in asset_ids:
        if photo_row is None and ("photo", aid) in pos_of:
            photo_row = pos_of[("photo", aid)]
        if box_row is None and box and len(box) == 4:
            y0, x0, y1, x1 = [float(v) / 1000.0 for v in box]
            best = (0.0, None)
            for d in detections_by_asset.get(aid, []):
                s = _iou((x0, y0, x1, y1), (d["x"], d["y"], d["x"] + d["w"], d["y"] + d["h"]))
                if s > best[0]:
                    best = (s, d["id"])
            if best[1] is not None and best[0] >= BOX_IOU_MIN and ("box", best[1]) in pos_of:
                box_row = pos_of[("box", best[1])]
    for r in (box_row, photo_row):
        if r is not None:
            rows.append(r)
    return rows


def similar_to_seeds(
    index: dict,
    seed_positions: list[int],
    exclude_assets: set[str],
    k: int = 30,
    min_sim: float = 0.0,
) -> list[dict]:
    """Max cosine over all seed rows, collapsed to one row per asset."""
    matrix = index["matrix"]
    if not seed_positions or matrix.size == 0:
        return []
    ids = index["ids"]
    asset_by_pos = index["asset_by_pos"]
    sims_all = matrix @ matrix[seed_positions].T          # (N, S)
    best_seed = sims_all.argmax(axis=1)
    sims = sims_all[np.arange(len(sims_all)), best_seed]
    out: list[dict] = []
    seen: set[str] = set(exclude_assets)
    for pos in np.argsort(-sims):
        s = float(sims[pos])
        if s < min_sim or len(out) >= k:
            break
        aid = asset_by_pos[pos]
        if aid in seen:
            continue
        seen.add(aid)
        kind, ident = ids[pos]
        out.append({
            "asset_id": aid,
            "similarity": round(s, 4),
            "kind": kind,
            "detection_id": int(ident) if kind == "box" else None,
            "seed": int(best_seed[pos]),
        })
    return out
