"""Read-only summaries behind the Browse home page and the plant page.

- `home`     what this library's owner tends to photograph at this time of
             year, and the plant photos from the same days in earlier years.
- `profile`  one plant group over time and space: photos per month and per
             year, first/last date, and the geotagged photos for its map.
- `asset_groups`  which plant groups a photo belongs to (viewer links).

Everything is computed from existing tables; nothing is written. Dates are
the stored `captured_at` (UTC), which is close enough at day granularity.
"""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from collections import defaultdict

import storage

# A season is today +/- this many days, wrapped around New Year.
SEASON_HALF_DAYS = 15
# "On this day" is a few days wide: exact-day matches are too sparse.
DAY_HALF_WIDTH = 3
MIN_SEASON_PHOTOS = 4
MIN_SEASON_LIFT = 1.3
# Shots within this many seconds of a picked one are the same scene.
BURST_S = 90


def cover_quality(sp_score: float | None, det_score: float | None, area: float | None) -> float:
    """How good a crop is as a cover: a confident ID on a confident box that
    is big enough to stay sharp (15% of the frame is ~550 px a side)."""
    size = min(1.0, float(area or 0.0) / 0.15) ** 0.5
    return float(sp_score or 0.0) * float(det_score or 0.0) * size


def _day_distance(iso: str, today: dt.date) -> int | None:
    """Days between two dates ignoring the year (0..183), None if unparsable."""
    try:
        d = dt.date(2000, int(iso[5:7]), int(iso[8:10]))
    except (ValueError, IndexError):
        return None
    ref = dt.date(2000, today.month, today.day)
    diff = abs((d - ref).days)
    return min(diff, 366 - diff)


def _epoch(iso: str) -> float:
    try:
        return dt.datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def _photo(r: sqlite3.Row) -> dict:
    """One photo plus the plant box to keep in frame (None = whole photo)."""
    box = None if r["x"] is None else [round(float(r[k]), 4) for k in ("x", "y", "w", "h")]
    return {
        "asset_id": str(r["asset_id"]),
        "detection_id": r["detection_id"],
        "captured_at": r["captured_at"],
        "box": box,
    }


_MEMBERS_SQL = """
    SELECT bc.cluster_id, d.asset_id, d.id AS detection_id, d.x, d.y, d.w, d.h,
           d.score AS det_score, COALESCE(p.score, 0.0) AS sp_score,
           a.captured_at, COALESCE(a.has_person, 0) AS has_person,
           a.latitude, a.longitude
    FROM bbox_clusters bc
    JOIN detections d ON d.id = bc.detection_id
    JOIN assets a ON a.asset_id = d.asset_id
    LEFT JOIN bbox_predictions p
      ON p.detection_id = d.id AND p.rank = 'species' AND p.position = 0
    {where_box}
    UNION ALL
    SELECT bp.cluster_id, bp.asset_id, NULL, NULL, NULL, NULL, NULL,
           0.0, 0.0, a.captured_at, COALESCE(a.has_person, 0),
           a.latitude, a.longitude
    FROM bbox_cluster_photos bp
    JOIN assets a ON a.asset_id = bp.asset_id
    {where_photo}
"""


def _rank(r: sqlite3.Row) -> tuple:
    area = None if r["w"] is None else float(r["w"]) * float(r["h"])
    return (0 if r["has_person"] else 1, cover_quality(r["sp_score"], r["det_score"], area))


def home(conn: sqlite3.Connection, today: dt.date, *, season_limit: int = 14) -> dict:
    names = storage.ensure_bbox_cluster_names(conn)
    rows = conn.execute(_MEMBERS_SQL.format(where_box="", where_photo="")).fetchall()

    totals: dict[int, set[str]] = defaultdict(set)
    in_season: dict[int, set[str]] = defaultdict(set)
    season_years: dict[int, set[str]] = defaultdict(set)
    covers: dict[int, sqlite3.Row] = {}
    dated: set[str] = set()
    dated_in_season: set[str] = set()
    day_best: dict[str, sqlite3.Row] = {}
    all_years: set[str] = set()
    for r in rows:
        ts = r["captured_at"]
        if not ts:
            continue
        dist = _day_distance(ts, today)
        if dist is None:
            continue
        aid, cid = str(r["asset_id"]), int(r["cluster_id"])
        all_years.add(ts[:4])
        dated.add(aid)
        totals[cid].add(aid)
        if dist <= SEASON_HALF_DAYS:
            dated_in_season.add(aid)
            in_season[cid].add(aid)
            season_years[cid].add(ts[:4])
            if cid not in covers or _rank(r) > _rank(covers[cid]):
                covers[cid] = r
        if dist <= DAY_HALF_WIDTH and int(ts[:4]) < today.year:
            if aid not in day_best or _rank(r) > _rank(day_best[aid]):
                day_best[aid] = r

    # Seasonal = clearly more often around this date than the library as a
    # whole, in at least two different years (one trip is not a season).
    # Ranked by photos beyond the expected number, so a plant with 3 of 3
    # photos in December doesn't outrank the camellias.
    base = len(dated_in_season) / len(dated) if dated else 0.0
    min_years = 2 if len(all_years) >= 2 else 1
    scored = []
    for cid, got in in_season.items():
        info = names.get(cid) or {}
        name = info.get("name")
        if not name or name == "Mixed":
            continue
        k, n = len(got), len(totals[cid])
        if k < MIN_SEASON_PHOTOS or len(season_years[cid]) < min_years:
            continue
        if base <= 0 or (k / n) / base < MIN_SEASON_LIFT:
            continue
        scored.append((k - n * base, cid, name, k))
    scored.sort(key=lambda s: (-s[0], s[1]))
    season, seen_names = [], set()
    for _, cid, name, k in scored:
        # Several groups can share a genus name; one tile each is enough.
        if name in seen_names:
            continue
        seen_names.add(name)
        season.append({
            "cluster_id": cid,
            "name": name,
            "n_season": k,
            "n_total": len(totals[cid]),
            "n_years": len(season_years[cid]),
            "cover": _photo(covers[cid]),
        })
        if len(season) >= season_limit:
            break

    by_year: dict[str, list[sqlite3.Row]] = defaultdict(list)
    for r in day_best.values():
        by_year[r["captured_at"][:4]].append(r)
    memories = []
    for year in sorted(by_year, reverse=True):
        picked: list[sqlite3.Row] = []
        for r in sorted(by_year[year], key=_rank, reverse=True):
            t = _epoch(r["captured_at"])
            if all(abs(t - _epoch(p["captured_at"])) > BURST_S for p in picked):
                picked.append(r)
            if len(picked) >= 8:
                break
        # Lead with the best photo; the count is the honest total.
        memories.append({
            "year": int(year),
            "count": len(by_year[year]),
            "photos": [_photo(r) for r in picked],
        })

    return {
        "date": today.isoformat(),
        "season": season,
        "memories": memories,
        "stats": {
            "n_photos": len(dated),
            "first_year": int(min(all_years)) if all_years else None,
            "last_year": int(max(all_years)) if all_years else None,
        },
    }


def profile(conn: sqlite3.Connection, cluster_id: int) -> dict | None:
    """Months/years/places of one plant group; None when it has no members."""
    rows = conn.execute(
        _MEMBERS_SQL.format(where_box="WHERE bc.cluster_id = :cid",
                            where_photo="WHERE bp.cluster_id = :cid"),
        {"cid": int(cluster_id)},
    ).fetchall()
    if not rows:
        return None
    best: dict[str, sqlite3.Row] = {}
    for r in rows:
        aid = str(r["asset_id"])
        if aid not in best or _rank(r) > _rank(best[aid]):
            best[aid] = r
    months = [0] * 12
    years: dict[int, int] = defaultdict(int)
    first = last = None
    guesses = {
        str(g["asset_id"]): (g["latitude"], g["longitude"])
        for g in conn.execute("SELECT asset_id, latitude, longitude FROM location_guesses")
    }
    points = []
    for aid, r in best.items():
        ts = r["captured_at"]
        if ts and _day_distance(ts, dt.date(2000, 1, 1)) is not None:
            months[int(ts[5:7]) - 1] += 1
            years[int(ts[:4])] += 1
            first = ts if first is None or ts < first else first
            last = ts if last is None or ts > last else last
        lat, lng = r["latitude"], r["longitude"]
        if lat is None or lng is None or (lat == 0 and lng == 0):
            lat, lng = guesses.get(aid, (None, None))
        if lat is not None and lng is not None:
            points.append({"asset_id": aid, "lat": round(lat, 5), "lng": round(lng, 5),
                           "captured_at": ts})
    points.sort(key=lambda p: p["captured_at"] or "", reverse=True)
    ranked = sorted(best.values(), key=_rank, reverse=True)
    covers: list[sqlite3.Row] = []
    for r in ranked:
        t = _epoch(r["captured_at"] or "")
        if all(abs(t - _epoch(c["captured_at"] or "")) > BURST_S for c in covers):
            covers.append(r)
        if len(covers) >= 6:
            break
    info = storage.ensure_bbox_cluster_names(conn).get(int(cluster_id)) or {}
    return {
        "cluster_id": int(cluster_id),
        "name": info.get("name") or f"Cluster #{cluster_id}",
        "n_assets": len(best),
        "months": months,
        "years": [{"year": y, "count": years[y]} for y in sorted(years)],
        "first_captured_at": first,
        "last_captured_at": last,
        "points": points,
        "covers": [_photo(r) for r in covers],
    }


def asset_groups(conn: sqlite3.Connection, asset_id: str) -> list[dict]:
    """Plant groups this photo is in, most boxes first."""
    ids = [int(r[0]) for r in conn.execute(
        """
        SELECT cluster_id FROM (
          SELECT bc.cluster_id, COUNT(*) AS n
          FROM bbox_clusters bc JOIN detections d ON d.id = bc.detection_id
          WHERE d.asset_id = :aid GROUP BY bc.cluster_id
          UNION ALL
          SELECT cluster_id, 1 FROM bbox_cluster_photos WHERE asset_id = :aid
        ) GROUP BY cluster_id ORDER BY SUM(n) DESC, cluster_id
        """,
        {"aid": asset_id},
    )]
    if not ids:
        return []
    names = storage.ensure_bbox_cluster_names(conn)
    out = []
    for cid in ids:
        info = names.get(cid) or {}
        out.append({
            "cluster_id": cid,
            "name": info.get("name") or f"Cluster #{cid}",
            "n_assets": int(info.get("n_assets") or 0),
        })
    return out


def groups_in(conn: sqlite3.Connection, asset_ids: list[str], limit: int = 12) -> list[dict]:
    """Named plant groups among these photos, most photos first. Of groups
    that share a name, only the biggest is listed."""
    rows = conn.execute(
        """
        WITH picked AS (SELECT value AS asset_id FROM json_each(?))
        SELECT cluster_id, COUNT(DISTINCT asset_id) AS n FROM (
          SELECT bc.cluster_id, d.asset_id
          FROM picked p JOIN detections d ON d.asset_id = p.asset_id
          JOIN bbox_clusters bc ON bc.detection_id = d.id
          UNION ALL
          SELECT cp.cluster_id, cp.asset_id
          FROM picked p JOIN bbox_cluster_photos cp ON cp.asset_id = p.asset_id
        ) GROUP BY cluster_id ORDER BY n DESC, cluster_id
        """,
        (json.dumps(asset_ids),),
    ).fetchall()
    names = storage.ensure_bbox_cluster_names(conn) if rows else {}
    out: list[dict] = []
    seen = {"Mixed"}
    for cid, n in rows:
        name = (names.get(int(cid)) or {}).get("name")
        if name and name not in seen:
            seen.add(name)
            out.append({"cluster_id": int(cid), "name": name, "count": int(n)})
            if len(out) == limit:
                break
    return out
