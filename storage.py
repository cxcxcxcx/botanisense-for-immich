"""SQLite-backed cache for the Immich × BioCLIP pipeline.

Storage model
-------------
Most tables are pooled across runs — keyed by `asset_id` (Immich UUID)
with no `run_id` column. This is intentional and is what makes cached
re-runs near-instant: BioCLIP forward + detector inference are
skipped for any asset that already has predictions / detections / an
embedding stored, regardless of which run originally produced them.

Per-run tables (the only ones keyed by `run_id`):
  - `runs`             one row per pipeline invocation (query, params,
                       counts, timestamps, rank).
  - `search_results`   which assets appeared in which run, and in what
                       order (rank_position) — this is what the UI uses
                       to display results in Immich's smart-search order.
  - `text_scores`      optional per-run text→image scores (currently
                       populated only when explicitly requested).

To list results for a run, join `search_results` against the pooled
tables (see `get_run_results`). Deleting a run does not delete its
asset / prediction / embedding rows — those outlive the run.

Tables
------
assets           Immich asset metadata (id, filename, urls).
embeddings       One BioCLIP image embedding per asset (BLOB of float32).
predictions      Top-k predictions per (asset, rank, position).
clusters         Each asset's cluster id (assigned by k-means on the
                 embeddings).
detections       Detector bounding boxes per asset (label, score, xywh).
runs             One row per pipeline invocation (query, started/finished,
                 n_new, n_cached).
search_results   Many-to-many: which assets appeared in which run, in what
                 order.

The cache is NOT versioned by model. There is one prediction set per
(asset, rank), and one embedding per asset. If the model changes, those
rows are overwritten on the next pass for that asset.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable

import numpy as np

import common_names
import map_clusters

_log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS assets (
  asset_id           TEXT PRIMARY KEY,
  original_file_name TEXT NOT NULL,
  original_url       TEXT NOT NULL,
  thumbnail_url      TEXT NOT NULL,
  cluster_id         INTEGER,
  first_seen_at      TEXT NOT NULL DEFAULT (datetime('now')),
  -- EXIF capture time (dateTimeOriginal from Immich), used by the
  -- "newest first" sort chip. ISO 8601 string, nullable since not every
  -- photo has EXIF.
  captured_at        TEXT,
  -- GPS coordinates from EXIF (latitude, longitude). Both NULL when
  -- the asset has no GPS tag; treated as a single location when
  -- exactly one is set, so the UI should check both.
  latitude           REAL,
  longitude          REAL,
  -- User-set Plantae override. NULL = use the model score; 0 = force
  -- non-plant (exclude from Plantae album even if BioCLIP says plant);
  -- 1 = force plant (include even if BioCLIP says non-plant). Used by
  -- the multi-select batch action (UX-17) — "Mark selected as
  -- non-plant" writes 0 here.
  plantae_override   INTEGER
);
CREATE INDEX IF NOT EXISTS idx_assets_cluster ON assets(cluster_id);

CREATE TABLE IF NOT EXISTS embeddings (
  asset_id    TEXT PRIMARY KEY REFERENCES assets(asset_id) ON DELETE CASCADE,
  dim         INTEGER NOT NULL,
  vector      BLOB NOT NULL,
  computed_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS predictions (
  asset_id    TEXT NOT NULL REFERENCES assets(asset_id) ON DELETE CASCADE,
  rank        TEXT NOT NULL,
  position    INTEGER NOT NULL,
  species     TEXT NOT NULL,
  common_name TEXT NOT NULL DEFAULT '',
  score       REAL NOT NULL,
  kingdom     TEXT NOT NULL DEFAULT '',
  family      TEXT NOT NULL DEFAULT '',
  genus       TEXT NOT NULL DEFAULT '',
  PRIMARY KEY (asset_id, rank, position)
);

CREATE TABLE IF NOT EXISTS detections (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  asset_id   TEXT NOT NULL REFERENCES assets(asset_id) ON DELETE CASCADE,
  label      TEXT NOT NULL,
  score      REAL NOT NULL,
  x          REAL NOT NULL,    -- top-left x, normalized 0..1
  y          REAL NOT NULL,    -- top-left y, normalized 0..1
  w          REAL NOT NULL,    -- width,  normalized 0..1
  h          REAL NOT NULL,    -- height, normalized 0..1
  computed_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_detections_asset ON detections(asset_id, score DESC);

-- One row per (detection, rank, position): BioCLIP top-K run on the
-- cropped bbox (vs. the full-image top-K in `predictions`). Cascade-
-- deletes with the parent detection so re-running YOLO invalidates
-- the cache.
CREATE TABLE IF NOT EXISTS bbox_predictions (
  detection_id INTEGER NOT NULL REFERENCES detections(id) ON DELETE CASCADE,
  rank         TEXT NOT NULL,
  position     INTEGER NOT NULL,
  species      TEXT NOT NULL,
  common_name  TEXT NOT NULL DEFAULT '',
  score        REAL NOT NULL,
  kingdom      TEXT NOT NULL DEFAULT '',
  family       TEXT NOT NULL DEFAULT '',
  genus        TEXT NOT NULL DEFAULT '',
  PRIMARY KEY (detection_id, rank, position)
);
CREATE INDEX IF NOT EXISTS idx_bbox_preds_detection
  ON bbox_predictions(detection_id, score DESC);

-- One normalized BioCLIP image embedding per detection crop. This is the
-- vector used by the box-level similarity search; it lives in the same
-- 768-d space as the whole-image `embeddings` table, so a crop can be
-- matched against both other crops and whole photos (the "virtual box").
-- model_version separates teacher / mobile spaces; never mix them.
CREATE TABLE IF NOT EXISTS bbox_embeddings (
  detection_id  INTEGER PRIMARY KEY REFERENCES detections(id) ON DELETE CASCADE,
  model_version TEXT NOT NULL,
  dim           INTEGER NOT NULL,
  vector        BLOB NOT NULL,
  computed_at   TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_bbox_embeddings_version
  ON bbox_embeddings(model_version);

-- One row per (asset, rank, taxon_name) — a slice of the BioCLIP
-- predict() output at a higher taxonomic level (e.g. KINGDOM). We use
-- this to surface, e.g., the Plantae vs Fungi confidence per image
-- without re-running inference.
CREATE TABLE IF NOT EXISTS taxon_scores (
  asset_id    TEXT NOT NULL REFERENCES assets(asset_id) ON DELETE CASCADE,
  rank        TEXT NOT NULL,
  taxon_name  TEXT NOT NULL,
  score       REAL NOT NULL,
  computed_at TEXT NOT NULL DEFAULT (datetime('now')),
  PRIMARY KEY (asset_id, rank, taxon_name)
);
CREATE INDEX IF NOT EXISTS idx_taxon_scores_asset
  ON taxon_scores(asset_id, rank);

CREATE TABLE IF NOT EXISTS runs (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  query       TEXT NOT NULL,
  n_requested INTEGER NOT NULL,
  rank        TEXT NOT NULL DEFAULT '',
  top_k       INTEGER NOT NULL DEFAULT 0,
  n_clusters  INTEGER NOT NULL DEFAULT 0,
  started_at  TEXT NOT NULL DEFAULT (datetime('now')),
  finished_at TEXT,
  n_new       INTEGER NOT NULL DEFAULT 0,
  n_cached    INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS search_results (
  run_id        INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
  asset_id      TEXT NOT NULL REFERENCES assets(asset_id) ON DELETE CASCADE,
  rank_position INTEGER NOT NULL,
  PRIMARY KEY (run_id, asset_id)
);
CREATE INDEX IF NOT EXISTS idx_search_results_run
  ON search_results(run_id, rank_position);
-- The correlated subquery in get_all_results filters by asset_id
-- and orders by run_id DESC; the PK is (run_id, asset_id) so this
-- query is O(N) per asset without a matching index. 19k × N
-- subqueries is the cause of a 60s first-hit on /api/results.
CREATE INDEX IF NOT EXISTS idx_search_results_asset
  ON search_results(asset_id, run_id DESC);

-- KNN reclassification results from a labeled reference inventory
-- (currently TreeOfLife-200M-Embeddings via knn.py). Stored SEPARATELY
-- from the zero-shot `predictions` so a re-run of the regular pipeline
-- never invalidates these rows. Cache key is (asset_id, index_version, k)
-- so a new inventory build (or a different K) gets its own row.
CREATE TABLE IF NOT EXISTS knn_predictions (
  asset_id      TEXT NOT NULL REFERENCES assets(asset_id) ON DELETE CASCADE,
  index_version TEXT NOT NULL,
  k             INTEGER NOT NULL,
  computed_at   TEXT NOT NULL DEFAULT (datetime('now')),
  top_species   TEXT NOT NULL,
  common_name   TEXT NOT NULL DEFAULT '',
  score         REAL NOT NULL,
  kingdom       TEXT NOT NULL DEFAULT '',
  family        TEXT NOT NULL DEFAULT '',
  genus         TEXT NOT NULL DEFAULT '',
  neighbors     TEXT NOT NULL,
  PRIMARY KEY (asset_id, index_version, k)
);
CREATE INDEX IF NOT EXISTS idx_knn_asset ON knn_predictions(asset_id);

-- Per-bbox KNN reclassification (UX: per-crop "Reclassify crop"
-- button in AssetDetail). Mirrors knn_predictions but keyed on
-- detection_id instead of asset_id; the BioCLIP embedding is
-- computed from the cropped bbox region, not the whole image, so
-- the top-K can differ from the asset-level reclassification.
CREATE TABLE IF NOT EXISTS bbox_knn_predictions (
  detection_id  INTEGER NOT NULL REFERENCES detections(id) ON DELETE CASCADE,
  index_version TEXT NOT NULL,
  k             INTEGER NOT NULL,
  computed_at   TEXT NOT NULL DEFAULT (datetime('now')),
  top_species   TEXT NOT NULL,
  common_name   TEXT NOT NULL DEFAULT '',
  score         REAL NOT NULL,
  kingdom       TEXT NOT NULL DEFAULT '',
  family        TEXT NOT NULL DEFAULT '',
  genus         TEXT NOT NULL DEFAULT '',
  neighbors     TEXT NOT NULL,
  PRIMARY KEY (detection_id, index_version, k)
);
CREATE INDEX IF NOT EXISTS idx_bbox_knn_detection
  ON bbox_knn_predictions(detection_id);
CREATE INDEX IF NOT EXISTS idx_knn_version ON knn_predictions(index_version);

-- Human-readable cluster summaries, computed by compute_cluster_names()
-- from the top-1 prediction per asset (rank='species', position=0). Stored
-- once per cluster_id so the API can serve cluster pills ("Saguaro (17)"
-- instead of "cluster 173 (17)") without re-aggregating on every request.
-- Recomputed when the asset→cluster mapping shifts (after a pipeline run
-- invalidates this table — see invalidate_cluster_names()).
CREATE TABLE IF NOT EXISTS cluster_names (
  cluster_id      INTEGER PRIMARY KEY,
  name            TEXT NOT NULL,        -- human-readable label (computed)
  n_total         INTEGER NOT NULL,     -- assets in cluster when computed
  top_species_json TEXT NOT NULL DEFAULT '[]',  -- top-3 species + counts
  top_genus_json  TEXT NOT NULL DEFAULT '[]',   -- top-3 genera + counts
  computed_at     TEXT NOT NULL DEFAULT (datetime('now'))
);
-- Idempotency for album-management features (e.g., "tag Plants album").
-- The Plants-album button reads `plants_album_id` to know whether to reuse
-- or create an album, so a re-run of the button doesn't create duplicates.
CREATE TABLE IF NOT EXISTS album_meta (
  key          TEXT PRIMARY KEY,
  value_json   TEXT NOT NULL,
  updated_at   TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Pickled HDBSCAN clusterer, persisted across server restarts so the
-- incremental-assign path can call approximate_predict() without
-- retraining. Single row enforced by CHECK (id = 1). `n_assets_at_fit`
-- is what `should_refit()` compares against the current row count to
-- decide whether the corpus has grown enough to warrant a full refit.
CREATE TABLE IF NOT EXISTS clusterer_state (
  id                INTEGER PRIMARY KEY CHECK (id = 1),
  clusterer_blob    BLOB NOT NULL,
  min_cluster_size  INTEGER NOT NULL,
  n_assets_at_fit   INTEGER NOT NULL,
  n_clusters        INTEGER NOT NULL,
  metric            TEXT NOT NULL DEFAULT 'euclidean',
  selection_method  TEXT NOT NULL DEFAULT 'eom',
  fitted_at         TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Audit trail of Hungarian decisions from refit_with_remap(). One row
-- per (old_cluster_id, new_cluster_id) pair, plus extras for `new` /
-- `gone` clusters and the noise row. Lets the UI / debugging answer
-- "what changed at the last refit?" without re-running the algorithm.
CREATE TABLE IF NOT EXISTS cluster_remap (
  id              INTEGER PRIMARY KEY AUTOINCREMENT,
  old_cluster_id  INTEGER NOT NULL,
  new_cluster_id  INTEGER NOT NULL,
  overlap_count   INTEGER NOT NULL,
  union_count     INTEGER NOT NULL,
  jaccard         REAL NOT NULL,
  kind            TEXT NOT NULL CHECK (kind IN ('match','merge','split','new','gone','noise')),
  refit_at        TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_cluster_remap_at   ON cluster_remap(refit_at DESC);
CREATE INDEX IF NOT EXISTS idx_cluster_remap_old  ON cluster_remap(old_cluster_id);
CREATE INDEX IF NOT EXISTS idx_cluster_remap_new  ON cluster_remap(new_cluster_id);

-- Server-owned mapping cluster_id -> Immich album. PRIMARY KEY enforces
-- 1:1 (one cluster, at most one Immich album). No FK to assets.cluster_id
-- because cluster_ids are renumbered across refits; the reference is
-- logical, not enforced.
CREATE TABLE IF NOT EXISTS cluster_albums (
  cluster_id        INTEGER PRIMARY KEY,
  album_id          TEXT NOT NULL,
  album_url         TEXT NOT NULL,
  n_assets          INTEGER NOT NULL DEFAULT 0,
  reused_existing   INTEGER NOT NULL DEFAULT 0,
  created_at        TEXT NOT NULL DEFAULT (datetime('now')),
  last_synced_at    TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Inferred coordinates for no-GPS assets (location_guess.py). Kept apart
-- from assets.latitude/longitude on purpose:
--   * assets.* stays exactly what Immich/EXIF said, so a pipeline upsert
--     (which writes latitude=excluded.latitude) can never erase a guess,
--     and a real EXIF fix that appears later always wins via COALESCE.
--   * dropping this table is a complete rollback.
-- Nothing here is written back to Immich.
CREATE TABLE IF NOT EXISTS location_guesses (
  asset_id         TEXT PRIMARY KEY REFERENCES assets(asset_id) ON DELETE CASCADE,
  latitude         REAL NOT NULL,
  longitude        REAL NOT NULL,
  method           TEXT NOT NULL DEFAULT 'interpolate',
  confidence       TEXT NOT NULL CHECK (confidence IN ('high','medium')),
  -- Audit trail: the two GPS-tagged photos the interpolation came from.
  prev_asset_id    TEXT,
  next_asset_id    TEXT,
  prev_gap_seconds INTEGER,
  next_gap_seconds INTEGER,
  span_meters      REAL,
  applied_at       TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_location_guesses_confidence
  ON location_guesses(confidence);

-- Box-level clustering: HDBSCAN over plant detection crop embeddings
-- (`bbox_embeddings`), scoped to Plantae boxes above score/area floors.
-- Separate from whole-image `assets.cluster_id` so one photo with
-- multiple plants can belong to multiple box clusters, and photos whose
-- whole-image Plantae score was too low still contribute their plant crops.
CREATE TABLE IF NOT EXISTS bbox_clusters (
  detection_id INTEGER PRIMARY KEY REFERENCES detections(id) ON DELETE CASCADE,
  cluster_id   INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_bbox_clusters_cid ON bbox_clusters(cluster_id);

-- Whole-photo fallback members of the unified box+photo clustering:
-- plant photos (Plantae >= floor) that had NO qualifying detection box
-- enter the same 768-D BioCLIP-2 clustering as virtual whole-image boxes.
CREATE TABLE IF NOT EXISTS bbox_cluster_photos (
  asset_id   TEXT PRIMARY KEY REFERENCES assets(asset_id) ON DELETE CASCADE,
  cluster_id INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_bbox_cluster_photos_cid ON bbox_cluster_photos(cluster_id);

CREATE TABLE IF NOT EXISTS bbox_cluster_names (
  cluster_id       INTEGER PRIMARY KEY,
  name             TEXT NOT NULL,
  n_boxes          INTEGER NOT NULL,
  n_assets         INTEGER NOT NULL,
  top_species_json TEXT NOT NULL DEFAULT '[]',
  top_genus_json   TEXT NOT NULL DEFAULT '[]',
  computed_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS bbox_clusterer_state (
  id                INTEGER PRIMARY KEY CHECK (id = 1),
  n_boxes_at_fit    INTEGER NOT NULL,
  n_clusters        INTEGER NOT NULL,
  n_noise           INTEGER NOT NULL,
  min_cluster_size  INTEGER NOT NULL,
  min_samples       INTEGER NOT NULL,
  min_score         REAL NOT NULL,
  min_area          REAL NOT NULL,
  model_version     TEXT,
  fitted_at         TEXT NOT NULL DEFAULT (datetime('now'))
);

-- BotaniSense cloud photo -> Immich asset (diary_match.match_photo).
-- asset_ids holds every copy of the same photo (HEIC+JPG, re-imports) as
-- a JSON list; asset_id is the primary one. Not keyed to the assets
-- table: the match is against the whole Immich library, most of which
-- the pipeline never scanned. method 's0' = verified with the cloud
-- vector, 'heuristic' = time/filename only (redone once a vector exists).
CREATE TABLE IF NOT EXISTS botanisense_links (
  cloud_photo_id TEXT PRIMARY KEY,
  status         TEXT NOT NULL,          -- matched | ambiguous | none
  method         TEXT NOT NULL,          -- s0 | heuristic
  asset_id       TEXT,
  asset_ids      TEXT NOT NULL DEFAULT '[]',
  score          REAL,
  candidates     TEXT NOT NULL DEFAULT '[]',
  matched_at     TEXT NOT NULL DEFAULT (datetime('now')),
  -- What the cloud knows about the photo: its file name (often an Android
  -- MediaStore id), capture time, and BioCLIP-Mobile vector. The vector
  -- seeds the same-plant search when the library copy isn't scanned.
  cloud_name          TEXT,
  cloud_captured_at   TEXT,
  cloud_model_version TEXT,
  cloud_vector        BLOB
);
CREATE INDEX IF NOT EXISTS idx_botanisense_links_asset ON botanisense_links(asset_id);

-- BioCLIP-Mobile (S0) whole-photo vectors of library assets: the space the
-- phones and the BotaniSense cloud use, so a cloud photo's own vector can
-- search the library directly. Filled as a side effect of diary matching
-- and by scripts/s0_index_backfill.py. Separate from `embeddings` (teacher
-- space); never compare across the two.
CREATE TABLE IF NOT EXISTS s0_embeddings (
  asset_id      TEXT PRIMARY KEY,
  model_version TEXT NOT NULL,
  vector        BLOB NOT NULL,
  computed_at   TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


def init_db(path: str | Path) -> None:
    """Create the DB file (and parent dir) and apply the schema."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with connect(p) as conn:
        conn.executescript(SCHEMA)
        # Idempotent column migrations — `CREATE TABLE IF NOT EXISTS`
        # doesn't add columns to existing tables, so each new column
        # needs a separate ALTER that no-ops on re-run.
        for stmt, column in [
            ("ALTER TABLE assets ADD COLUMN captured_at TEXT", "captured_at"),
            ("ALTER TABLE assets ADD COLUMN latitude REAL", "latitude"),
            ("ALTER TABLE assets ADD COLUMN longitude REAL", "longitude"),
            # Person-detection flag: 0 = scanned, no person; 1 = scanned,
            # person found; NULL = not yet scanned (gate for the
            # pipeline's person stage). See pipeline.py:_stage_person.
            ("ALTER TABLE assets ADD COLUMN has_person INTEGER", "has_person"),
            # User-set Plantae override (UX-17). NULL = use the model;
            # 0 = force non-plant; 1 = force plant.
            ("ALTER TABLE assets ADD COLUMN plantae_override INTEGER", "plantae_override"),
            # Plant-detection scan marker: NULL = not yet run through
            # the yolo stage; a timestamp = scanned, INCLUDING scans
            # that found zero boxes (an empty detections table is
            # otherwise indistinguishable from "never scanned").
            # Independent of the predictions cache so a run that dies
            # between the species and yolo stages still resumes
            # detection. The yolo stage stamps has_person in the same
            # write — one forward pass covers both markers.
            ("ALTER TABLE assets ADD COLUMN yolo_scanned_at TEXT", "yolo_scanned_at"),
            # bbox_embeddings model_version the box clusters were fit
            # on; every cluster-side bbox_embeddings read filters to it.
            ("ALTER TABLE bbox_clusterer_state ADD COLUMN model_version TEXT", "model_version"),
            ("ALTER TABLE botanisense_links ADD COLUMN cloud_name TEXT", "cloud_name"),
            ("ALTER TABLE botanisense_links ADD COLUMN cloud_captured_at TEXT", "cloud_captured_at"),
            ("ALTER TABLE botanisense_links ADD COLUMN cloud_model_version TEXT", "cloud_model_version"),
            ("ALTER TABLE botanisense_links ADD COLUMN cloud_vector BLOB", "cloud_vector"),
        ]:
            try:
                conn.execute(stmt)
            except sqlite3.OperationalError as e:
                # "duplicate column name: captured_at" is fine — the
                # migration already ran on a previous init.
                if "duplicate column" not in str(e):
                    raise
        # Partial index — only scanned rows are interesting for the
        # filter, NULL rows are the pipeline's "todo" set. Partial index
        # keeps it small even when most assets are NULL.
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_assets_has_person "
            "ON assets(has_person) WHERE has_person IS NOT NULL"
        )
        conn.commit()
        _apply_common_name_fixes(conn)


_COMMON_NAME_FIXES_KEY = "common_name_fixes"


def _apply_common_name_fixes(conn: sqlite3.Connection) -> None:
    """Rewrite stored common names with common_names.fixes() once per
    version of the fixes table. Rows written since then are cleaned on
    insert (replace_predictions / replace_bbox_predictions); this
    catches rows written before the table existed or changed. Cached
    cluster names are dropped so they recompute from the fixed rows."""
    version = common_names.fixes_version()
    if not version:
        return
    done = get_album_meta(conn, _COMMON_NAME_FIXES_KEY) or {}
    if done.get("version") == version:
        return
    conn.execute(
        "CREATE TEMP TABLE IF NOT EXISTS _cn_fix "
        "(species TEXT, raw TEXT, fixed TEXT, PRIMARY KEY (species, raw))"
    )
    conn.execute("DELETE FROM _cn_fix")
    conn.executemany(
        "INSERT INTO _cn_fix VALUES (?, ?, ?)",
        [(sp, raw, fixed) for sp, (raw, fixed) in common_names.fixes().items()],
    )
    changed = 0
    for table in ("predictions", "bbox_predictions"):
        cur = conn.execute(
            f"""
            UPDATE {table} SET common_name = f.fixed
            FROM _cn_fix f
            WHERE {table}.species = f.species AND {table}.common_name = f.raw
            """
        )
        changed += cur.rowcount
    conn.execute("DROP TABLE _cn_fix")
    if changed:
        conn.execute("DELETE FROM cluster_names")
        conn.execute("DELETE FROM bbox_cluster_names")
    conn.commit()
    set_album_meta(conn, _COMMON_NAME_FIXES_KEY, {"version": version, "rows": changed})
    _log.info("common-name fixes %s applied to %d stored rows", version, changed)


@contextmanager
def connect(path: str | Path):
    conn = sqlite3.connect(str(path), timeout=30.0)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        # 30 s busy-timeout: if another process holds the writer lock
        # (e.g. the web server mid-refresh), wait instead of failing
        # immediately with "database is locked".
        conn.execute("PRAGMA busy_timeout=30000")
        conn.row_factory = sqlite3.Row
        yield conn
        conn.commit()  # auto-commit on clean exit; rolls back on exception
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ---------- assets --------------------------------------------------------


def upsert_asset(
    conn: sqlite3.Connection,
    *,
    asset_id: str,
    original_file_name: str,
    original_url: str,
    thumbnail_url: str,
    captured_at: str | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
) -> None:
    """Insert or refresh the asset row. EXIF fields (captured_at,
    latitude, longitude) are nullable; the pipeline passes them when
    Immich returns the asset detail and the standalone backfill pass
    updates them after-the-fact via update_asset_exif()."""
    conn.execute(
        """
        INSERT INTO assets (
          asset_id, original_file_name, original_url, thumbnail_url,
          captured_at, latitude, longitude
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(asset_id) DO UPDATE SET
          original_file_name = excluded.original_file_name,
          original_url       = excluded.original_url,
          thumbnail_url      = excluded.thumbnail_url,
          captured_at        = excluded.captured_at,
          latitude           = excluded.latitude,
          longitude          = excluded.longitude
        """,
        (asset_id, original_file_name, original_url, thumbnail_url,
         captured_at, latitude, longitude),
    )


def asset_row_matches(
    conn: sqlite3.Connection,
    *,
    asset_id: str,
    original_file_name: str,
    original_url: str,
    thumbnail_url: str,
) -> bool:
    """Cheap pre-check for the no-op UPDATE case. Returns True when the
    asset row already exists AND every URL/filename field matches what
    the pipeline is about to write — so the caller can skip the
    `upsert_asset` round-trip entirely.

    The pipeline emits these fields with deterministic templates
    (`/api/assets/{id}/...`) so matches are the common case on a stable
    Immich installation. Mismatches still trigger the normal
    `upsert_asset` to refresh name/URLs.
    """
    row = conn.execute(
        """
        SELECT 1
          FROM assets
         WHERE asset_id = ?
           AND original_file_name = ?
           AND original_url = ?
           AND thumbnail_url = ?
         LIMIT 1
        """,
        (asset_id, original_file_name, original_url, thumbnail_url),
    ).fetchone()
    return row is not None


def bulk_asset_rows(
    conn: sqlite3.Connection,
    *,
    asset_ids: list[str],
) -> dict[str, dict]:
    """Bulk: returns {asset_id: {original_file_name, original_url,
    thumbnail_url, captured_at}} for the given asset_ids, in a single
    SELECT. Replaces the per-asset `asset_row_matches` check which
    was the second-largest cost in the search loop.
    """
    if not asset_ids:
        return {}
    placeholders = ",".join("?" for _ in asset_ids)
    rows = conn.execute(
        f"SELECT asset_id, original_file_name, original_url, "
        f"       thumbnail_url, captured_at "
        f"  FROM assets WHERE asset_id IN ({placeholders})",
        asset_ids,
    ).fetchall()
    return {
        r["asset_id"]: dict(r)
        for r in rows
    }


def bulk_assets_missing_captured_at(
    conn: sqlite3.Connection,
    *,
    asset_ids: list[str],
) -> set[str]:
    """Returns the subset of `asset_ids` whose `assets.captured_at` is
    NULL — i.e. the rows that need an EXIF fetch. Replaces the
    per-asset `asset_has_captured_at` check.
    """
    if not asset_ids:
        return set()
    placeholders = ",".join("?" for _ in asset_ids)
    rows = conn.execute(
        f"SELECT asset_id FROM assets "
        f"WHERE captured_at IS NULL AND asset_id IN ({placeholders})",
        asset_ids,
    ).fetchall()
    return {r["asset_id"] for r in rows}


def refresh_asset_urls(
    conn: sqlite3.Connection,
    *,
    asset_id: str,
    original_file_name: str,
    original_url: str,
    thumbnail_url: str,
) -> None:
    """Update only the URL/filename fields of an existing asset row.
    Leaves captured_at/latitude/longitude untouched. Used by the
    pipeline when Immich reuses an asset id with a different name or
    the base_url has changed since the first ingest. Contrast with
    `upsert_asset`, which writes the EXIF columns and would clobber
    them with NULL when called without EXIF kwargs."""
    conn.execute(
        """
        UPDATE assets
           SET original_file_name = ?,
               original_url       = ?,
               thumbnail_url      = ?
         WHERE asset_id = ?
        """,
        (original_file_name, original_url, thumbnail_url, asset_id),
    )


def asset_has_captured_at(
    conn: sqlite3.Connection,
    *,
    asset_id: str,
) -> bool:
    """True iff the asset row exists with a non-null captured_at. The
    pipeline uses this to skip the `client.get_asset_metadata` HTTP
    round-trip on cache misses where EXIF was already captured by an
    earlier run (EXIF backfill, smart-search ingest, etc.).
    """
    row = conn.execute(
        "SELECT 1 FROM assets WHERE asset_id = ? AND captured_at IS NOT NULL LIMIT 1",
        (asset_id,),
    ).fetchone()
    return row is not None


def update_asset_exif(
    conn: sqlite3.Connection,
    *,
    asset_id: str,
    captured_at: str | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
) -> None:
    """Backfill EXIF fields on an existing asset row. Used by the
    /api/assets/backfill-exif endpoint to populate columns for assets
    inserted before the EXIF pipeline was wired up. Only the provided
    fields are touched; pass None to leave them unchanged (SQLite keeps
    the existing value via the COALESCE-style ? assignment)."""
    conn.execute(
        """
        UPDATE assets
           SET captured_at = ?,
               latitude    = ?,
               longitude   = ?
         WHERE asset_id = ?
        """,
        (captured_at, latitude, longitude, asset_id),
    )


def all_assets(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute(
        "SELECT asset_id, cluster_id FROM assets ORDER BY asset_id"
    ).fetchall()
    return [dict(r) for r in rows]


def delete_assets_by_ids(
    conn: sqlite3.Connection, asset_ids: list[str]
) -> int:
    """Bulk-delete the listed asset_ids from `assets`. FK CASCADE handles
    the seven child tables (embeddings, predictions, detections,
    bbox_predictions, taxon_scores, knn_predictions, search_results) so
    a single statement cleans everything keyed by the asset.

    `PRAGMA foreign_keys=ON` is set on every connection via connect(),
    so the cascades fire. Returns the rowcount from the parent delete.
    """
    if not asset_ids:
        return 0
    placeholders = ",".join("?" * len(asset_ids))
    cur = conn.execute(
        f"DELETE FROM assets WHERE asset_id IN ({placeholders})",
        list(asset_ids),
    )
    conn.commit()
    return cur.rowcount


def all_embeddings(conn: sqlite3.Connection) -> tuple[list[str], np.ndarray]:
    """Load every (asset_id, vector) pair, returning aligned lists."""
    rows = conn.execute(
        "SELECT asset_id, vector FROM embeddings ORDER BY asset_id"
    ).fetchall()
    if not rows:
        return [], np.empty((0, 0), dtype="<f4")
    ids = [r["asset_id"] for r in rows]
    matrix = np.stack(
        [np.frombuffer(r["vector"], dtype="<f4").copy() for r in rows]
    )
    return ids, matrix


def asset_cluster_map(conn: sqlite3.Connection) -> dict[str, int]:
    """asset_id -> cluster_id for every asset that carries a cluster_id.

    Clusters are plant-only (clusters.py clears non-plant cluster_ids on
    every refit), so no kingdom filter is needed here — a NULL cluster_id
    is the only "not in a cluster" state.
    """
    rows = conn.execute(
        "SELECT asset_id, cluster_id FROM assets WHERE cluster_id IS NOT NULL"
    ).fetchall()
    return {r["asset_id"]: int(r["cluster_id"]) for r in rows}


_LIBRARY_LOCK = threading.Lock()
_LIBRARY_CACHE: tuple[tuple, tuple[list[str], np.ndarray, dict[str, int]]] | None = None


def _library_matrix(conn: sqlite3.Connection) -> tuple[list[str], np.ndarray, dict[str, int]]:
    """all_embeddings plus {asset_id: row}, kept until the database changes.
    Reading 24k vectors took ~0.4 s of every photo opened; keeping them
    costs ~72 MB."""
    global _LIBRARY_CACHE
    path = conn.execute("PRAGMA database_list").fetchone()[2]
    stats = []
    for p in (path, f"{path}-wal"):
        try:
            st = os.stat(p)
            # Every connection creates an empty WAL: that is no change.
            stats.append((st.st_mtime_ns, st.st_size) if st.st_size else (0, 0))
        except OSError:
            stats.append((0, 0))
    key = (path, *stats)
    # Loading under the lock: parallel requests wait instead of each loading.
    with _LIBRARY_LOCK:
        if path and _LIBRARY_CACHE is not None and _LIBRARY_CACHE[0] == key:
            return _LIBRARY_CACHE[1]
        ids, matrix = all_embeddings(conn)
        out = (ids, matrix, {aid: i for i, aid in enumerate(ids)})
        if path:
            _LIBRARY_CACHE = (key, out)
        return out


def find_library_neighbors(
    conn: sqlite3.Connection, *, asset_id: str, k: int = 12, offset: int = 0
) -> list[dict]:
    """Top-K most-similar OTHER assets in the local library by BioCLIP
    embedding, after skipping the first `offset` (for "show more").
    Returns [{asset_id, original_file_name, thumbnail_url, cluster_id,
    similarity}, ...] sorted by similarity desc.

    Vectors are L2-normalized by pybioclip, so cosine similarity equals
    the dot product: a single matrix multiply over the cached embeddings
    is enough to score every candidate. Cosine similarity is rank-equivalent to euclidean in
    this regime, so either metric would pick the same neighbors.
    """
    ids, matrix, row_of = _library_matrix(conn)
    self_idx = row_of.get(asset_id)
    if self_idx is None:
        return []
    # One matrix multiply gives sim to every asset at once.
    sims = matrix @ matrix[self_idx]  # shape (N,), all in [-1, 1]
    sims[self_idx] = -2.0  # mask self out of the top-K
    n = len(sims)
    if n <= 1:
        return []
    # Stable full sort, so equal scores keep their order from page to page.
    # The query itself sorts last and is cut off by n - 1.
    top = np.argsort(-sims, kind="stable")[: n - 1][offset : offset + k]
    if len(top) == 0:
        return []
    # Bulk-fetch metadata for the K neighbors (one IN-clause query).
    result_ids = [ids[i] for i in top]
    placeholders = ",".join("?" for _ in result_ids)
    rows = conn.execute(
        f"""
        SELECT asset_id, original_file_name, thumbnail_url, cluster_id
        FROM assets
        WHERE asset_id IN ({placeholders})
        """,
        result_ids,
    ).fetchall()
    by_aid = {r["asset_id"]: dict(r) for r in rows}
    out: list[dict] = []
    for i in top:
        aid = ids[i]
        meta = by_aid.get(aid)
        if meta is None:
            continue
        out.append({
            "asset_id": aid,
            "original_file_name": meta.get("original_file_name") or "",
            "thumbnail_url": meta.get("thumbnail_url") or "",
            "cluster_id": meta.get("cluster_id"),
            "similarity": float(sims[i]),
        })
        if len(out) >= k:
            break
    return out


def set_cluster_ids(
    conn: sqlite3.Connection, *, asset_to_cluster: dict[str, int]
) -> None:
    if not asset_to_cluster:
        return
    conn.executemany(
        "UPDATE assets SET cluster_id = ? WHERE asset_id = ?",
        [(cid, aid) for aid, cid in asset_to_cluster.items()],
    )


def plantae_asset_ids(
    conn: sqlite3.Connection, *, min_score: float = 0.0
) -> set[str]:
    """Asset IDs whose Plantae kingdom score is >= `min_score`. Driven by
    the `taxon_scores(rank='kingdom', taxon_name='Plantae')` rows the
    pipeline writes for every embedded asset. Returns an empty set when
    `taxon_scores` is empty (fresh DB) — callers must treat that as "no
    plant assets at all" and skip cluster work entirely.

    Used by `clusters.refit_with_remap` and the incremental-assign path
    to scope HDBSCAN to plant images only (non-plants would otherwise
    land in random plant clusters via the BioCLIP embedding similarity
    and pollute the cluster cards).
    """
    rows = conn.execute(
        "SELECT asset_id FROM taxon_scores "
        "WHERE rank='kingdom' AND taxon_name='Plantae' AND score >= ?",
        (float(min_score),),
    ).fetchall()
    return {r["asset_id"] for r in rows}


def clear_cluster_ids_for_non_plants(
    conn: sqlite3.Connection, *, keep_asset_ids: set[str]
) -> int:
    """Set cluster_id = NULL for every asset NOT in `keep_asset_ids`.

    Called by `clusters.refit_with_remap` after each refit so the cluster
    view only shows plant assets. `keep_asset_ids` is the post-fit
    mapping's keys (every plant asset that ended up in `final_mapping`).
    When `keep_asset_ids` is empty, every cluster_id row is cleared —
    this handles the "no plants fit the criteria" edge case cleanly.

    Returns the rowcount so the caller can log how many legacy cluster
    assignments were dropped (typically: every non-plant asset that was
    clustered by a previous botani run).
    """
    if not keep_asset_ids:
        cur = conn.execute(
            "UPDATE assets SET cluster_id = NULL WHERE cluster_id IS NOT NULL"
        )
    else:
        placeholders = ",".join("?" for _ in keep_asset_ids)
        cur = conn.execute(
            f"UPDATE assets SET cluster_id = NULL "
            f"WHERE cluster_id IS NOT NULL "
            f"AND asset_id NOT IN ({placeholders})",
            list(keep_asset_ids),
        )
    return cur.rowcount


def cluster_summary(
    conn: sqlite3.Connection,
    *,
    plantae: str | None = None,
    plantae_green: float = 0.60,
    plantae_yellow: float = 0.35,
) -> list[dict]:
    """One SQL aggregate per cluster: count + representative sample + the
    most recent capture time in the cluster (lets the FilterCards UI
    sort by "latest" so clusters with recent photos bubble to the top).

    The representative is the person-free asset in the cluster with the
    highest top-1 BioCLIP score (ties broken by captured_at DESC then
    filename ASC): has_person=1 photos sort LAST, so a card only ever
    shows a people photo when the cluster has no person-free photo at
    all. has_person IS NULL (not yet scanned) is treated as person-free,
    same as the grid's people filter. The representative pool is
    tier-scoped — when `plantae` is set, the sample comes from among
    the same assets counted in `n`, so a non-plant thumbnail doesn't
    bleed into a plants-only cluster card.

    `plantae` narrows both the count and the representative so card
    counts reconcile with the grid breadcrumb for the same facet.

    Ordering: `n DESC, cluster_id ASC`. Largest clusters at the top of
    the cards grid (the user almost always wants to start with their
    biggest plant groupings); cluster_id breaks ties stably across
    refits. Users can still re-sort by capture time / alphabet on the
    frontend (the cluster_id tiebreaker is the project-wide default).
    """
    # The query has 1 outer tier predicate + 3 inner tier predicates (one
    # per sample subquery). Each `?` placeholder needs its own bind,
    # even when the bound value is the same threshold. Build the SQL
    # first so we know how many placeholders; then build a params list
    # of matching length.
    tier_outer = _plantae_score_expr("a")
    tier_inner = _plantae_score_expr("a2")
    if plantae == "plant":
        outer_pred = f"{tier_outer} >= ?"
        inner_pred = f"{tier_inner} >= ?"
        # 1 outer + 3 inner = 4 placeholders, all bound to plantae_green
        bind_values = [plantae_green]
    elif plantae == "uncertain":
        outer_pred = f"{tier_outer} >= ? AND {tier_outer} < ?"
        inner_pred = f"{tier_inner} >= ? AND {tier_inner} < ?"
        # 2 outer + 6 inner = 8 placeholders
        bind_values = [plantae_yellow, plantae_green]
    elif plantae == "non_plant":
        outer_pred = f"{tier_outer} < ?"
        inner_pred = f"{tier_inner} < ?"
        # 1 outer + 3 inner = 4 placeholders
        bind_values = [plantae_yellow]
    else:
        outer_pred = "1=1"
        inner_pred = "1=1"
        bind_values = []
    # How many times does each tier predicate appear? 1× outer + 3× inner.
    # `bind_values` already contains one value per `?` in the predicate
    # (it was built to match the predicate), so just extend it once per
    # occurrence — do NOT multiply by `n_outer`/`n_inner`.
    params: list = list(bind_values) + list(bind_values) * 3

    # The sample subquery picks a single best asset over the same tier
    # using a LEFT JOIN on predictions so non-plant clusters (no
    # predictions) still get a thumbnail. `p.score IS NULL ASC` puts
    # prediction-less assets last; secondary sort by captured_at DESC
    # ranks recent photos first so a freshly-ingested non-plant surfaces
    # instead of an old one with no species label.
    rows = conn.execute(
        f"""
        SELECT
          a.cluster_id,
          COUNT(*) AS n,
          MAX(a.captured_at) AS latest_captured_at,
          (
            SELECT a2.asset_id
            FROM assets a2
            LEFT JOIN predictions p
              ON p.asset_id = a2.asset_id
             AND p.rank = 'species' AND p.position = 0
            WHERE a2.cluster_id = a.cluster_id
              AND {inner_pred}
            -- Person-free photos first: a card thumbnail should never
            -- be a people photo while the cluster has a plant-only one
            -- available. has_person IS NULL (not yet scanned) counts as
            -- person-free; only an explicit 1 is demoted, matching the
            -- grid's people filter semantics. Fall through to score etc.
            ORDER BY CASE WHEN a2.has_person = 1 THEN 1 ELSE 0 END ASC,
                     p.score IS NULL ASC, p.score DESC,
                     a2.captured_at DESC, a2.original_file_name ASC
            LIMIT 1
          ) AS sample_asset_id,
          (
            SELECT a2.thumbnail_url
            FROM assets a2
            LEFT JOIN predictions p
              ON p.asset_id = a2.asset_id
             AND p.rank = 'species' AND p.position = 0
            WHERE a2.cluster_id = a.cluster_id
              AND {inner_pred}
            -- Person-free photos first: a card thumbnail should never
            -- be a people photo while the cluster has a plant-only one
            -- available. has_person IS NULL (not yet scanned) counts as
            -- person-free; only an explicit 1 is demoted, matching the
            -- grid's people filter semantics. Fall through to score etc.
            ORDER BY CASE WHEN a2.has_person = 1 THEN 1 ELSE 0 END ASC,
                     p.score IS NULL ASC, p.score DESC,
                     a2.captured_at DESC, a2.original_file_name ASC
            LIMIT 1
          ) AS sample_thumbnail_url,
          (
            SELECT a2.original_file_name
            FROM assets a2
            LEFT JOIN predictions p
              ON p.asset_id = a2.asset_id
             AND p.rank = 'species' AND p.position = 0
            WHERE a2.cluster_id = a.cluster_id
              AND {inner_pred}
            -- Person-free photos first: a card thumbnail should never
            -- be a people photo while the cluster has a plant-only one
            -- available. has_person IS NULL (not yet scanned) counts as
            -- person-free; only an explicit 1 is demoted, matching the
            -- grid's people filter semantics. Fall through to score etc.
            ORDER BY CASE WHEN a2.has_person = 1 THEN 1 ELSE 0 END ASC,
                     p.score IS NULL ASC, p.score DESC,
                     a2.captured_at DESC, a2.original_file_name ASC
            LIMIT 1
          ) AS sample_original_file_name
        FROM assets a
        WHERE a.cluster_id IS NOT NULL AND {outer_pred}
        GROUP BY a.cluster_id
        -- Top-level ordering: largest clusters first so the user sees
        -- their biggest plant groupings at the top of the cards grid.
        -- cluster_id is the tiebreaker so the order is stable across
        -- refits (HDBSCAN reshuffles membership but cluster IDs are
        -- persisted via the Hungarian remap).
        ORDER BY n DESC, a.cluster_id ASC
        """,
        params,
    ).fetchall()
    return [dict(r) for r in rows]


# ---------- cluster_names ------------------------------------------------


def compute_cluster_names(conn: sqlite3.Connection) -> dict[int, dict]:
    """Aggregate the top-1 species prediction per asset (rank='species',
    position=0) for every cluster and produce a short human-readable label.

    Returns {cluster_id: {"name", "n_total", "top_species": [...],
                           "top_genus": [...]}}.

    Heuristic (rules tried in priority order):
      1. If a 2nd genus has ≥ 25% share (and a 3rd has ≥ 20%) → join the
         top genera: "{g1} & {g2}" or "{g1}, {g2} & {g3}". Matches
         "Hydrangea & Pelargonium" and "Echeveria, Agave & Aloe".
      2. Else if the top genus has < 50% of cluster assets → "Mixed"
         (the cluster is noise / too diverse to label).
      3. Else if a single species covers ≥ 65% of the cluster → use its
         common_name (fallback to species). Matches "Saguaro",
         "Giant-rhubarb", "Camellia".
      4. Otherwise (single genus dominant but species diverse) → use the
         top genus name. Matches "Wisteria".

    Multi-genus (rule 1) is checked BEFORE the noise threshold (rule 2)
    so a 3-way succulent mix (Echeveria/Agave/Aloe at 0.33/0.26/0.23)
    gets a real label rather than being lumped into "Mixed".

    Only the top-1 prediction per asset is used — the bbox-cropped species
    predictions are not considered (they're often more specific and would
    disagree on the same photo).
    """
    rows = conn.execute(
        """
        SELECT a.cluster_id AS cid, p.species, p.common_name, p.genus
        FROM predictions p
        JOIN assets a ON a.asset_id = p.asset_id
        WHERE p.rank = 'species' AND p.position = 0
          AND a.cluster_id IS NOT NULL
        """,
    ).fetchall()

    # Group rows by cluster for single-pass aggregation.
    by_cluster: dict[int, list] = {}
    for r in rows:
        by_cluster.setdefault(r["cid"], []).append(r)

    out: dict[int, dict] = {}
    for cid, items in by_cluster.items():
        total = len(items)
        if total == 0:
            continue

        # Species counter — keep first-seen common_name for each species.
        species: dict[str, dict] = {}
        genus: dict[str, int] = {}
        for r in items:
            sp = r["species"]
            if sp:
                entry = species.setdefault(
                    sp, {"species": sp, "common_name": r["common_name"] or "", "count": 0}
                )
                entry["count"] += 1
            ge = r["genus"]
            if ge:
                genus[ge] = genus.get(ge, 0) + 1

        sp_sorted = sorted(species.values(), key=lambda d: -d["count"])
        ge_sorted = sorted(genus.items(), key=lambda kv: -kv[1])

        g1, g1_n = ge_sorted[0] if ge_sorted else ("", 0)
        g2, g2_n = ge_sorted[1] if len(ge_sorted) >= 2 else ("", 0)
        g3, g3_n = ge_sorted[2] if len(ge_sorted) >= 3 else ("", 0)

        g1_share = g1_n / total
        g2_share = g2_n / total
        g3_share = g3_n / total

        top_sp = sp_sorted[0] if sp_sorted else None
        sp_share = (top_sp["count"] / total) if top_sp else 0.0

        # Rule 1: multi-genus cluster — list top-2 (or top-3 if 3rd
        # matters). Checked BEFORE the noise threshold so a balanced
        # 3-way mix still gets a real label.
        if g2_share >= 0.25 and g3_share >= 0.20:
            name = f"{g1}, {g2} & {g3}"
        elif g2_share >= 0.25:
            name = f"{g1} & {g2}"
        # Rule 2: noise cluster — top genus doesn't even cover half.
        elif g1_share < 0.50:
            name = "Mixed"
        # Rule 3: single species dominant — use its common_name.
        elif sp_share >= 0.65 and top_sp:
            cn = top_sp["common_name"]
            name = cn if cn else top_sp["species"]
        # Rule 4: single genus dominant — use the genus name.
        else:
            name = g1

        out[cid] = {
            "name": name,
            "n_total": total,
            "top_species": sp_sorted[:3],
            "top_genus": [{"genus": g, "count": c} for g, c in ge_sorted[:3]],
        }
    return out


def save_cluster_names(conn: sqlite3.Connection, names: dict[int, dict]) -> None:
    """Persist the computed names to the cluster_names table.

    Replaces the entire table — cluster_ids are stable across re-runs of
    compute_cluster_names() but the cluster→asset mapping may shift, so
    a full refresh is simpler than a diff.

    Commits before returning so the next /api/clusters call sees the rows
    (the connect() contextmanager doesn't auto-commit on close).
    """
    import json as _json
    conn.execute("DELETE FROM cluster_names")
    for cid, info in names.items():
        conn.execute(
            """
            INSERT INTO cluster_names
              (cluster_id, name, n_total, top_species_json, top_genus_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                cid,
                info["name"],
                int(info["n_total"]),
                _json.dumps(info.get("top_species", [])),
                _json.dumps(info.get("top_genus", [])),
            ),
        )
    conn.commit()


def load_cluster_names(conn: sqlite3.Connection) -> dict[int, dict]:
    """Read every cluster_names row. Empty dict if none stored yet."""
    import json as _json
    rows = conn.execute(
        """
        SELECT cluster_id, name, n_total, top_species_json, top_genus_json,
               computed_at
        FROM cluster_names
        """,
    ).fetchall()
    out: dict[int, dict] = {}
    for r in rows:
        try:
            top_sp = _json.loads(r["top_species_json"])
        except Exception as e:
            _log.warning(
                "cluster %s: bad top_species_json (%s); defaulting to []",
                r["cluster_id"], e,
            )
            top_sp = []
        try:
            top_ge = _json.loads(r["top_genus_json"])
        except Exception as e:
            _log.warning(
                "cluster %s: bad top_genus_json (%s); defaulting to []",
                r["cluster_id"], e,
            )
            top_ge = []
        out[int(r["cluster_id"])] = {
            "name": r["name"],
            "n_total": int(r["n_total"]),
            "top_species": top_sp,
            "top_genus": top_ge,
            "computed_at": r["computed_at"],
        }
    return out


def invalidate_cluster_names(conn: sqlite3.Connection) -> None:
    """Drop cached cluster names so the next ensure_cluster_names() call
    recomputes from scratch. Called after every pipeline run — the
    asset→cluster mapping may have shifted even if cluster_ids are
    numerically stable."""
    conn.execute("DELETE FROM cluster_names")
    conn.commit()


# ---------- album_meta ---------------------------------------------------
# Generic key/value store for album-management state (e.g., the saved
# Plants-album id so subsequent clicks reuse the existing album instead
# of creating a duplicate). Values are JSON-encoded dicts.


def get_album_meta(conn: sqlite3.Connection, key: str) -> dict | None:
    """Read a value from album_meta by key. Returns the parsed dict, or
    None if the key isn't set yet.
    """
    import json as _json
    row = conn.execute(
        "SELECT value_json FROM album_meta WHERE key = ?", (key,)
    ).fetchone()
    if row is None:
        return None
    try:
        return _json.loads(row["value_json"])
    except Exception as e:
        _log.warning("album_meta key %r: bad value_json (%s)", key, e)
        return None


def set_album_meta(conn: sqlite3.Connection, key: str, value: dict) -> None:
    """Upsert a value into album_meta. Stored as JSON."""
    import json as _json
    conn.execute(
        """
        INSERT INTO album_meta (key, value_json, updated_at)
            VALUES (?, ?, datetime('now'))
        ON CONFLICT(key) DO UPDATE SET
            value_json = excluded.value_json,
            updated_at = excluded.updated_at
        """,
        (key, _json.dumps(value)),
    )
    conn.commit()


# ---- Immich connection (URL + API key) --------------------------------------
#
# Stored in album_meta under one key so the pair is written atomically.
# Plaintext, like the .env it replaces for UI-configured setups — see
# SECURITY.md. The key is never returned by any API endpoint.

CONNECTION_META_KEY = "immich_connection"


def get_connection_settings(conn: sqlite3.Connection) -> dict | None:
    """Return {"base_url", "api_key"} as saved from the web UI, or None."""
    saved = get_album_meta(conn, CONNECTION_META_KEY)
    if not saved:
        return None
    return {
        "base_url": str(saved.get("base_url") or ""),
        "api_key": str(saved.get("api_key") or ""),
    }


def set_connection_settings(
    conn: sqlite3.Connection, *, base_url: str, api_key: str
) -> None:
    """Upsert the Immich connection saved from the web UI."""
    set_album_meta(
        conn,
        CONNECTION_META_KEY,
        {"base_url": base_url, "api_key": api_key},
    )


def ensure_cluster_names(conn: sqlite3.Connection) -> dict[int, dict]:
    """Return the cluster_names dict, recomputing if it's missing or stale.

    Stale = the current number of distinct cluster_ids in assets exceeds
    what's in cluster_names. This catches the case where a new cluster
    appears mid-pipeline (HDBSCAN often produces 1-2 more clusters per
    pass) but the existing rows are still valid for the old clusters.
    On any divergence we recompute the whole table (cheap — one SQL
    pass over predictions).
    """
    cur_clusters = conn.execute(
        "SELECT COUNT(DISTINCT cluster_id) FROM assets WHERE cluster_id IS NOT NULL"
    ).fetchone()[0]
    saved_clusters = conn.execute("SELECT COUNT(*) FROM cluster_names").fetchone()[0]
    if cur_clusters > saved_clusters:
        names = compute_cluster_names(conn)
        save_cluster_names(conn, names)
        return names
    return load_cluster_names(conn)


# ---------- clusterer_state ---------------------------------------------
# Pickled HDBSCAN clusterer persisted across server restarts so the
# incremental-assign path can call approximate_predict() without a full
# refit. The blob is written by clusters.save_clusterer(); the loader
# is in clusters.py so it can clear state on unpickle failure (HDBSCAN
# version mismatch) and fall back to a full refit.


def get_clusterer_state(conn: sqlite3.Connection) -> dict | None:
    """Read the singleton clusterer_state row. Returns None when no
    clusterer has ever been fit (fresh DB)."""
    row = conn.execute(
        """
        SELECT clusterer_blob, min_cluster_size, n_assets_at_fit, n_clusters,
               metric, selection_method, fitted_at
        FROM clusterer_state WHERE id = 1
        """
    ).fetchone()
    if row is None:
        return None
    return {
        "clusterer_blob": bytes(row["clusterer_blob"]),
        "min_cluster_size": int(row["min_cluster_size"]),
        "n_assets_at_fit": int(row["n_assets_at_fit"]),
        "n_clusters": int(row["n_clusters"]),
        "metric": row["metric"],
        "selection_method": row["selection_method"],
        "fitted_at": row["fitted_at"],
    }


def save_clusterer_state(
    conn: sqlite3.Connection,
    *,
    clusterer_blob: bytes,
    min_cluster_size: int,
    n_assets_at_fit: int,
    n_clusters: int,
    metric: str = "euclidean",
    selection_method: str = "eom",
) -> None:
    """UPSERT the singleton row. Caller passes the already-pickled blob
    (clusters.save_clusterer does the pickling so the storage layer
    doesn't need to import hdbscan)."""
    conn.execute(
        """
        INSERT INTO clusterer_state
          (id, clusterer_blob, min_cluster_size, n_assets_at_fit, n_clusters,
           metric, selection_method, fitted_at)
        VALUES (1, ?, ?, ?, ?, ?, ?, datetime('now'))
        ON CONFLICT(id) DO UPDATE SET
          clusterer_blob   = excluded.clusterer_blob,
          min_cluster_size = excluded.min_cluster_size,
          n_assets_at_fit  = excluded.n_assets_at_fit,
          n_clusters       = excluded.n_clusters,
          metric           = excluded.metric,
          selection_method = excluded.selection_method,
          fitted_at        = excluded.fitted_at
        """,
        (
            clusterer_blob,
            int(min_cluster_size),
            int(n_assets_at_fit),
            int(n_clusters),
            metric,
            selection_method,
        ),
    )
    conn.commit()


def clear_clusterer_state(conn: sqlite3.Connection) -> None:
    """Drop the clusterer singleton. Used by clusters.load_clusterer when
    the pickled blob fails to unpickle (HDBSCAN version mismatch); the
    caller then falls back to a full refit. Also exposed for tests."""
    conn.execute("DELETE FROM clusterer_state WHERE id = 1")
    conn.commit()


# ---------- cluster_remap ------------------------------------------------
# Audit trail of Hungarian decisions from refit_with_remap(). Each
# refit event appends rows; the UI / debugging surfaces them via
# recent_cluster_remap().


def insert_cluster_remap(
    conn: sqlite3.Connection, rows: Iterable[dict]
) -> None:
    """Bulk insert audit rows for one refit event. Each row must have
    keys: old_cluster_id (int), new_cluster_id (int), overlap_count (int),
    union_count (int), jaccard (float), kind (str in the CHECK set).
    refit_at is set by SQLite's default (datetime('now'))."""
    rows = list(rows)
    if not rows:
        return
    conn.executemany(
        """
        INSERT INTO cluster_remap
          (old_cluster_id, new_cluster_id, overlap_count, union_count,
           jaccard, kind)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (
                int(r["old_cluster_id"]),
                int(r["new_cluster_id"]),
                int(r["overlap_count"]),
                int(r["union_count"]),
                float(r["jaccard"]),
                str(r["kind"]),
            )
            for r in rows
        ],
    )
    conn.commit()


def recent_cluster_remap(
    conn: sqlite3.Connection, *, limit: int = 20
) -> list[dict]:
    """Most recent remap rows, ordered by id DESC (== refit_at DESC,
    since id is autoincrement and each refit writes a contiguous batch).
    Includes the `refit_at` so callers can group by event."""
    rows = conn.execute(
        """
        SELECT id, old_cluster_id, new_cluster_id, overlap_count,
               union_count, jaccard, kind, refit_at
        FROM cluster_remap
        ORDER BY id DESC
        LIMIT ?
        """,
        (int(limit),),
    ).fetchall()
    return [dict(r) for r in rows]


# ---------- cluster_albums -----------------------------------------------
# Server-owned cluster_id -> Immich album mapping. PRIMARY KEY on
# cluster_id enforces 1:1 (one cluster, at most one Immich album). The
# mapping is a logical reference to assets.cluster_id, not a foreign key,
# because cluster_ids get renumbered across refits.


def get_cluster_album(
    conn: sqlite3.Connection, cluster_id: int
) -> dict | None:
    """Read one mapping. None if no album is synced for this cluster."""
    row = conn.execute(
        """
        SELECT cluster_id, album_id, album_url, n_assets, reused_existing,
               created_at, last_synced_at
        FROM cluster_albums WHERE cluster_id = ?
        """,
        (int(cluster_id),),
    ).fetchone()
    return dict(row) if row else None


def delete_cluster_album(
    conn: sqlite3.Connection, cluster_id: int
) -> bool:
    """Drop the local mapping. Returns whether a row was removed. The
    Immich-side album is left alone; the caller decides whether to also
    call ImmichClient.delete_album() (delete_in_immich=true)."""
    cur = conn.execute(
        "DELETE FROM cluster_albums WHERE cluster_id = ?",
        (int(cluster_id),),
    )
    conn.commit()
    return cur.rowcount > 0


def list_cluster_albums(conn: sqlite3.Connection) -> list[dict]:
    """Every mapping, joined with cluster_names so the UI can render
    "Album for Saguaro (17)" without a second round-trip."""
    rows = conn.execute(
        """
        SELECT ca.cluster_id, ca.album_id, ca.album_url, ca.n_assets,
               ca.reused_existing, ca.created_at, ca.last_synced_at,
               cn.name AS cluster_name
        FROM cluster_albums ca
        LEFT JOIN cluster_names cn ON cn.cluster_id = ca.cluster_id
        ORDER BY ca.cluster_id ASC
        """
    ).fetchall()
    return [dict(r) for r in rows]


def set_plantae_overrides(conn: sqlite3.Connection, asset_ids: list[str], value: int | None) -> int:
    """Bulk-set plantae_override on the given assets.

    `value` is None to clear the override, or 0/1 to set it. Returns
    the number of rows actually changed. Missing asset_ids are
    silently skipped (the caller probably batched the page-level
    selection and a photo may have been re-synced out from under
    them).
    """
    if not asset_ids:
        return 0
    placeholders = ",".join("?" for _ in asset_ids)
    cur = conn.execute(
        f"UPDATE assets SET plantae_override = ? "
        f"WHERE asset_id IN ({placeholders})",
        [value, *asset_ids],
    )
    return cur.rowcount


# People-filter SQL fragment. `None` means "no filter" (default).
# `0` means "without people" — treats unscanned (NULL) assets as
# without-people so the gate stays inclusive while a YOLO person
# backfill is still in progress (otherwise an unscanned asset would
# be silently dropped from "without people" → double-counting risk
# with the has_person=0 chip on the toolbar).
# `1` means "with people" — strict equality, since unscanned assets
# have no person evidence yet and shouldn't be inferred as "has".
#
# The fragment references `has_person` unqualified so it works whether
# the surrounding query uses `FROM assets a` (cluster pickers, joins)
# or `FROM assets` (cluster-kingdom variant). Same column either way.
_PEOPLE_FILTER_SQL = {
    None: "",
    0: " AND (has_person = 0 OR has_person IS NULL)",
    1: " AND has_person = 1",
}


def has_bbox_clusters(conn: sqlite3.Connection) -> bool:
    """True when the unified box+photo clustering tables hold at least one row."""
    row = conn.execute(
        "SELECT 1 FROM bbox_clusters LIMIT 1"
    ).fetchone()
    if row is not None:
        return True
    row2 = conn.execute(
        "SELECT 1 FROM bbox_cluster_photos LIMIT 1"
    ).fetchone()
    return row2 is not None


# ---------- kingdom helpers ----------------------------------------------
# Kingdom-parameterized versions of the Plantae-specific helpers that
# already exist (find_plantae_assets, get_album_meta). The kingdom
# parameter is bound to taxon_name in taxon_scores. The old Plantae
# functions become thin shims that delegate here.


def find_kingdom_assets(
    conn: sqlite3.Connection,
    *,
    kingdom: str,
    min_score: float,
    people_filter: int | None = None,
) -> list[str]:
    """Distinct asset_ids whose kingdom-rank score for `kingdom` is at
    least `min_score`. Mirrors the green-leg threshold on the card grid
    but parameterized by kingdom (Plantae / Fungi / Animalia / ...).

    `people_filter`:
      - None (default): no filter — every kingdom-qualified asset
      - 0: only assets with no person detected (or unscanned)
      - 1: only assets with a detected person
    `has_person` lives on `assets`, so a people-filter INNER JOINs to
    `assets`; assets absent from `assets` are still excluded by the
    outer WHERE on taxon_scores (FK CASCADE).
    """
    extra = _PEOPLE_FILTER_SQL[people_filter]
    # Plantae album sync honors plantae_override: force-plant (1) is
    # included regardless of score; force-non-plant (0) is excluded even
    # with a high score. Needs the assets JOIN, which people_filter may
    # already have added.
    override_aware = kingdom == "Plantae"
    join_assets = (
        " JOIN assets a ON a.asset_id = t.asset_id"
        if (extra or override_aware) else ""
    )
    if override_aware:
        qual = "(a.plantae_override IS 1 OR (a.plantae_override IS NOT 0 AND t.score >= ?))"
    else:
        qual = "t.score >= ?"
    rows = conn.execute(
        f"""
        SELECT DISTINCT t.asset_id
        FROM taxon_scores t{join_assets}
        WHERE t.rank = 'kingdom' AND t.taxon_name = ? AND {qual}
        {extra}
        """,
        (kingdom, float(min_score)),
    ).fetchall()
    return [r["asset_id"] for r in rows]


def count_kingdom_assets(
    conn: sqlite3.Connection,
    *,
    kingdom: str,
    min_score: float,
    people_filter: int | None = None,
) -> int:
    """Count-only variant of find_kingdom_assets for the preview
    endpoint (avoids materializing the asset_id list). Same
    `people_filter` semantics as `find_kingdom_assets`."""
    extra = _PEOPLE_FILTER_SQL[people_filter]
    override_aware = kingdom == "Plantae"
    join_assets = (
        " JOIN assets a ON a.asset_id = t.asset_id"
        if (extra or override_aware) else ""
    )
    if override_aware:
        qual = "(a.plantae_override IS 1 OR (a.plantae_override IS NOT 0 AND t.score >= ?))"
    else:
        qual = "t.score >= ?"
    row = conn.execute(
        f"""
        SELECT COUNT(DISTINCT t.asset_id) AS n
        FROM taxon_scores t{join_assets}
        WHERE t.rank = 'kingdom' AND t.taxon_name = ? AND {qual}
        {extra}
        """,
        (kingdom, float(min_score)),
    ).fetchone()
    return int(row["n"]) if row else 0


def get_kingdom_album_meta(
    conn: sqlite3.Connection, kingdom: str
) -> dict | None:
    """Read album_meta by kingdom name. Backed by the existing
    album_meta table (key = kingdom name)."""
    return get_album_meta(conn, kingdom)


def set_kingdom_album_meta(
    conn: sqlite3.Connection, kingdom: str, value: dict
) -> None:
    """Write album_meta by kingdom name."""
    set_album_meta(conn, kingdom, value)


# ---------- embeddings ---------------------------------------------------


def upsert_embedding(
    conn: sqlite3.Connection, *, asset_id: str, vector: np.ndarray
) -> None:
    arr = np.asarray(vector, dtype="<f4").reshape(-1)
    conn.execute(
        """
        INSERT INTO embeddings (asset_id, dim, vector)
        VALUES (?, ?, ?)
        ON CONFLICT(asset_id) DO UPDATE SET
          vector      = excluded.vector,
          dim         = excluded.dim,
          computed_at = datetime('now')
        """,
        (asset_id, arr.size, arr.tobytes()),
    )


def fetch_embedding(
    conn: sqlite3.Connection, *, asset_id: str
) -> np.ndarray | None:
    row = conn.execute(
        "SELECT dim, vector FROM embeddings WHERE asset_id=?",
        (asset_id,),
    ).fetchone()
    if row is None:
        return None
    return np.frombuffer(row["vector"], dtype="<f4").copy()


def embeddings_have_asset(conn: sqlite3.Connection, asset_id: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM embeddings WHERE asset_id = ?", (asset_id,)
    ).fetchone()
    return row is not None


def bulk_fetch_embeddings(
    conn: sqlite3.Connection, *, asset_ids: list[str]
) -> dict[str, np.ndarray]:
    """Bulk: returns {asset_id: vector} for the subset of `asset_ids`
    that has a row in the embeddings table (one SELECT for the whole
    batch). Used by the species/kingdom stages to skip a BioCLIP re-
    encode for assets whose normalized image feature vector was already
    persisted — the search stage encodes every unseen asset once while
    scoring kingdoms, so reusing that vector removes a full ViT forward
    pass per asset. Callers must check the vector's dim against the
    loaded model's embed dim (a DB built against BioCLIP-1's 512-dim
    model must not be fed to BioCLIP-2's 768-dim text head)."""
    if not asset_ids:
        return {}
    placeholders = ",".join("?" for _ in asset_ids)
    rows = conn.execute(
        f"SELECT asset_id, vector FROM embeddings "
        f"WHERE asset_id IN ({placeholders})",
        list(asset_ids),
    ).fetchall()
    return {
        r["asset_id"]: np.frombuffer(r["vector"], dtype="<f4").copy()
        for r in rows
    }


# ---------- predictions --------------------------------------------------


def replace_predictions(
    conn: sqlite3.Connection,
    *,
    asset_id: str,
    rank: str,
    rows: Iterable[dict],
) -> None:
    """Delete any cached predictions for (asset, rank) and insert the new
    rows in `position` order. Overwrites unconditionally — there is no
    model versioning in this cache."""
    conn.execute(
        "DELETE FROM predictions WHERE asset_id=? AND rank=?",
        (asset_id, rank),
    )
    conn.executemany(
        """
        INSERT INTO predictions
          (asset_id, rank, position, species, common_name, score,
           kingdom, family, genus)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                asset_id,
                rank,
                i,
                r.get("species", "?"),
                common_names.clean(r.get("species"), r.get("common_name", "")),
                float(r.get("score", 0.0)),
                r.get("kingdom", ""),
                r.get("family", ""),
                r.get("genus", ""),
            )
            for i, r in enumerate(rows)
        ],
    )


def predictions_have_asset(
    conn: sqlite3.Connection, *, asset_id: str, rank: str, need: int
) -> bool:
    row = conn.execute(
        "SELECT COUNT(*) AS n FROM predictions WHERE asset_id=? AND rank=?",
        (asset_id, rank),
    ).fetchone()
    return bool(row) and row["n"] >= need


def fetch_predictions(
    conn: sqlite3.Connection, *, asset_id: str, rank: str
) -> list[dict]:
    rows = conn.execute(
        """
        SELECT position, species, common_name, score, kingdom, family, genus
        FROM predictions
        WHERE asset_id=? AND rank=?
        ORDER BY position ASC
        """,
        (asset_id, rank),
    ).fetchall()
    return [dict(r) for r in rows]


def bulk_fetch_prediction_counts(
    conn: sqlite3.Connection,
    *,
    asset_ids: list[str],
    rank: str,
) -> dict[str, int]:
    """Returns {asset_id: count} for the given asset_ids at the given
    rank. Used by the pipeline's stitch loop to decide which assets
    still need a BioCLIP predict call, replacing an N+1 of
    `fetch_predictions` + `len()`. Asset ids that don't appear in the
    result set are simply absent — callers should treat absent as 0.
    """
    if not asset_ids:
        return {}
    placeholders = ",".join("?" for _ in asset_ids)
    rows = conn.execute(
        f"SELECT asset_id, COUNT(*) AS n "
        f"  FROM predictions "
        f" WHERE rank = ? AND asset_id IN ({placeholders}) "
        f" GROUP BY asset_id",
        [rank] + asset_ids,
    ).fetchall()
    return {r["asset_id"]: r["n"] for r in rows}


# ---------- detections ---------------------------------------------------


def replace_detections(
    conn: sqlite3.Connection, *, asset_id: str, detections: Iterable[dict],
) -> list[int]:
    """`detections` is an iterable of dicts with keys
    `label, score, x, y, w, h` where x/y/w/h are normalized 0..1 and
    describe the top-left corner + size. Returns the new detection row
    IDs in insertion order so the caller can chain a per-detection
    follow-up (e.g. BioCLIP on each bbox crop) without re-querying.

    Deletes EVERY existing row for the asset first — the caller must
    have fresh boxes for all labels (the yolo stage derives plant,
    person and hand boxes from the same forward pass). Use
    `append_detections` instead when existing rows should survive."""
    conn.execute("DELETE FROM detections WHERE asset_id=?", (asset_id,))
    rows = [
        (
            asset_id,
            d["label"],
            float(d["score"]),
            float(d["x"]),
            float(d["y"]),
            float(d["w"]),
            float(d["h"]),
        )
        for d in detections
    ]
    if not rows:
        return []
    conn.executemany(
        """
        INSERT INTO detections (asset_id, label, score, x, y, w, h)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    # Re-SELECT in insertion order so we can pair detection_id <-> bbox
    # dict for the BioCLIP follow-up. rowid preserves insertion order
    # within a single connection.
    sel = conn.execute(
        """
        SELECT id, label, score, x, y, w, h
        FROM detections
        WHERE asset_id = ?
        ORDER BY rowid DESC
        LIMIT ?
        """,
        (asset_id, len(rows)),
    ).fetchall()
    # Re-order DESC -> ASC and match by structural equality.
    sel.reverse()
    out: list[int] = []
    used = set()
    for r_det in rows:
        for sel_row in sel:
            if sel_row["id"] in used:
                continue
            if (
                sel_row["label"] == r_det[1]
                and abs(sel_row["score"] - r_det[2]) < 1e-6
                and abs(sel_row["x"] - r_det[3]) < 1e-6
                and abs(sel_row["y"] - r_det[4]) < 1e-6
                and abs(sel_row["w"] - r_det[5]) < 1e-6
                and abs(sel_row["h"] - r_det[6]) < 1e-6
            ):
                out.append(int(sel_row["id"]))
                used.add(sel_row["id"])
                break
    return out


def bulk_yolo_scanned_assets(
    conn: sqlite3.Connection, *, asset_ids: list[str]
) -> set[str]:
    """Returns the subset of `asset_ids` whose plant-detection scan has
    already completed (assets.yolo_scanned_at IS NOT NULL). One SELECT
    for the whole batch. The marker is independent of the species-
    predictions cache and is set even for scans that found ZERO boxes
    (an empty detections table must not read as "never scanned"), so
    the pipeline uses it to decide which assets the yolo stage still
    owes."""
    if not asset_ids:
        return set()
    placeholders = ",".join("?" for _ in asset_ids)
    rows = conn.execute(
        f"SELECT asset_id FROM assets "
        f"WHERE yolo_scanned_at IS NOT NULL "
        f"AND asset_id IN ({placeholders})",
        list(asset_ids),
    ).fetchall()
    return {r["asset_id"] for r in rows}


def mark_yolo_scanned(
    conn: sqlite3.Connection, *, asset_id: str, has_person: bool
) -> None:
    """Stamp assets.yolo_scanned_at (and has_person) so neither the
    yolo stage nor the person stage ever re-scans this asset. Set AFTER
    the detection rows are written, including when the asset had zero
    detections — an empty detections table otherwise reads as 'never
    scanned' and the asset would re-enter the worklist on every run.

    `has_person` comes from the same forward pass (storage.
    has_real_person over the merged boxes) — stamping it here is what
    keeps the pipeline's person sweep a residual-only stage. Required,
    not optional: the yolo model's label set always includes the
    person/hand labels, so there is no legitimate "scanned but
    person-unknown" state."""
    conn.execute(
        "UPDATE assets SET yolo_scanned_at = datetime('now'), "
        "has_person = ? WHERE asset_id=?",
        (int(bool(has_person)), asset_id),
    )


# Detector labels that count as "this image has a person in it" (the
# detectors' NAMES tables emit "person"; "face" comes from the YuNet
# rescue, "human" from older YOLO-World rows) — used by the
# pipeline's person stage to derive `assets.has_person` and by the
# frontend filter chip "has person". "hand" is deliberately NOT in this
# set — a hand reaching into frame shouldn't flip has_person=1.
PERSON_LABELS: frozenset[str] = frozenset({"person", "face", "human"})

# Hand label. Used by the suppression rule below — if a photo contains
# a hand detection, the person flag is suppressed UNLESS the photo also
# contains a person detection with substantially more body evidence
# (multiple person boxes, or face + person).
HAND_LABEL: str = "hand"

# Minimum YOLO confidence for a hand detection to suppress has_person.
# Set to YOLO's own conf floor (0.05) — any emission at all is enough
# evidence to consider the photo a hand-only photo. YOLO rarely emits
# `hand` on non-hand content, so this is safe; but the suppression is
# only applied when there's no face or 2+ person boxes (the existence
# of strong body evidence wins).
HAND_MIN_CONF: float = 0.05

# Minimum hand-box area (w*h, in proportion of image 0..1) for the
# hand-suppression rule to fire. Real-person photos have small hand
# boxes (~0.2% of image area) — only the wrist/hand pokes out of the
# body silhouette. Hand-only photos have large hand boxes (~4-12% of
# image area) — the whole arm/forearm is the silhouette. Threshold
# sits at 0.02 (2%) so the gap between 0.2% (incidental) and 4.4%
# (hand silhouette) is well-separated.
HAND_MIN_AREA: float = 0.02

# Minimum containment (fraction of hand-box area inside person-box
# area) for the hand to count as a suppression signal. 0.85 = "the
# hand box is essentially a sub-region of the person box" — the
# signature of the hand-silhouette false positive (YOLO labeled the
# same arm as both). Below 0.85 = "incidental hand near a person"
# (e.g. someone pointing or holding something — the hand sticks out
# of the body silhouette and is NOT contained in it).
HAND_CONTAINMENT: float = 0.85

# Minimum YOLO confidence for a person/face/human detection to flip
# `has_person=1`. YOLO's own conf floor is 0.05 (fine for plant crops
# because BioCLIP re-scores each box), but for the binary person flag
# there is no second-stage filter — sub-50% boxes are overwhelmingly
# noise (tiny edge slivers, textured foliage, etc.) and produce false
# positives like a 6.77%-conf "person" pinned to the top of a flower
# photo, or a 38% "person" label on a shrub corner. Matches
# BboxOverlay's display cutoff so every has_person=1 asset has at
# least one visible box in the asset detail modal. A person who's
# actually in frame almost always scores ≥0.5; the false-positive
# rate at this floor is near zero in practice.
PERSON_MIN_CONF: float = 0.50


def _box_iou(a: dict, b: dict) -> float:
    """Intersection-over-Union of two bbox dicts (x, y, w, h in 0..1).
    Used to detect when a `hand` box overlaps a `person` box — that's
    the signature of the hand-silhouette false positive (YOLO labeled
    the same region as both).
    """
    ax1, ay1, ax2, ay2 = a["x"], a["y"], a["x"] + a["w"], a["y"] + a["h"]
    bx1, by1, bx2, by2 = b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = a["w"] * a["h"] + b["w"] * b["h"] - inter
    return inter / union if union > 0 else 0.0


def _box_containment(small: dict, big: dict) -> float:
    """Fraction of `small`'s area that lies inside `big`. Returns 0 if
    they don't intersect. Used to detect hand-silhouette false
    positives where the hand box is essentially a sub-region of the
    person box (YOLO labeled the same arm as both). Real-person hand
    boxes typically stick out of the body, so containment is low.
    """
    ax1, ay1 = small["x"], small["y"]
    ax2, ay2 = ax1 + small["w"], ay1 + small["h"]
    bx1, by1 = big["x"], big["y"]
    bx2, by2 = bx1 + big["w"], by1 + big["h"]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    small_area = small["w"] * small["h"]
    return inter / small_area if small_area > 0 else 0.0


def has_real_person(detections: list[dict]) -> bool:
    """Decide if YOLO's detections on a single photo constitute "has
    person" given the per-photo rules:

    1. Must have at least one person/face/human box ≥ PERSON_MIN_CONF
       (the existence-of-person test).
    2. Suppression: a `hand` box that is MOSTLY CONTAINED in a
       `person` box (containment ≥ HAND_CONTAINMENT) is the signature
       of a hand-silhouette false positive — YOLO labeled the same
       arm region as both, producing a tight hand-shaped box that
       fits entirely inside the looser person silhouette. Only hands
       with area ≥ HAND_MIN_AREA count as suppression signals (the
       hand silhouette fills 4-12% of the frame; an incidental hand
       inside a real body silhouette is ~0.2%). In that case, the
       photo is hand-only and does NOT count as has_person UNLESS
       there's a separate face box ≥ PERSON_MIN_CONF OR a person box
       that DOESN'T have a hand contained in it.

    Why containment-based:
      - Real person photos may have small incidental hand boxes
        (someone pointing, holding a tool) where the hand sticks out
        of the body. Containment of hand in person is < 0.5 → no
        suppression.
      - Hand-only photos have YOLO emit a tight hand box that's a
        sub-region of the looser person silhouette for the same arm.
        Containment is ~1.0 → suppression.
      - IoU alone misses the rose-hand case where the person bbox is
        4× the hand bbox (IoU ~0.14 but containment ~1.0).
      - Tuned on the 18-label YOLO-World model (yolov8s-world.pt).
    """
    person_boxes = [
        d for d in detections
        if d["label"] in PERSON_LABELS
        and d["score"] >= PERSON_MIN_CONF
    ]
    if not person_boxes:
        return False
    hand_boxes = [
        d for d in detections
        if d["label"] == HAND_LABEL
        and d["score"] >= HAND_MIN_CONF
        # HAND_MIN_AREA: a hand INSIDE a real body silhouette is a
        # sliver (d844f1f6: 0.61%/0.13% of frame) — the hand-silhouette
        # false positive this rule targets fills 4-12% of the frame.
        # Without this floor, two people each with a hand in frame
        # defeat the has_separate_person hatch (every person box
        # contains its own hand) and the photo is suppressed.
        and d["w"] * d["h"] >= HAND_MIN_AREA
    ]
    if not hand_boxes:
        return True
    # Suppression-grade hand detected. It is a suppression signal only
    # if it's mostly contained in some person box — otherwise it's
    # incidental (a hand holding a price tag, pointing at a leaf, etc.).
    contained_pairs = [
        (h, p) for h in hand_boxes for p in person_boxes
        if _box_containment(h, p) >= HAND_CONTAINMENT
    ]
    if not contained_pairs:
        return True
    # Some hand is mostly contained in a person box. Look for body
    # evidence that argues the person is real and distinct from the
    # hand silhouette.
    has_face = any(
        d["label"] == "face" and d["score"] >= PERSON_MIN_CONF
        for d in detections
    )
    if has_face:
        return True
    # A person box that DOESN'T fully contain any hand box is a real
    # person distinct from the hand silhouette.
    has_separate_person = any(
        all(_box_containment(h, p) < HAND_CONTAINMENT for h in hand_boxes)
        for p in person_boxes
    )
    if has_separate_person:
        return True
    # No face, no separate person box → hand-only silhouette case.
    return False


def append_detections(
    conn: sqlite3.Connection, *, asset_id: str, detections: Iterable[dict]
) -> list[int]:
    """Insert detections WITHOUT deleting existing rows for the asset.

    Distinct from `replace_detections` (which wipes + reinserts all
    detections). Use this when you want to ADD new detections to an
    asset that may already have rows — for example, the person stage
    adds person/face/human boxes on top of existing plant boxes
    without re-running the (potentially expensive) plant YOLO pass.
    Crucially, leaving the existing rows alone keeps their FK
    CASCADE children (`bbox_predictions`) intact — re-running plant
    YOLO would wipe the bbox cache and force the bbox-bioclip stage
    to re-process every crop.

    Detection dict shape: `{label, score, x, y, w, h}` where x/y/w/h
    are normalized 0..1.

    Returns the new detection row IDs in insertion order so the caller
    can chain per-detection follow-ups. Empty list when no detections
    are provided.
    """
    rows = [
        (
            asset_id,
            d["label"],
            float(d["score"]),
            float(d["x"]),
            float(d["y"]),
            float(d["w"]),
            float(d["h"]),
        )
        for d in detections
    ]
    if not rows:
        return []
    conn.executemany(
        """
        INSERT INTO detections (asset_id, label, score, x, y, w, h)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    # Pair rowids (insertion order) with their assigned ids.
    sel = conn.execute(
        """
        SELECT id FROM detections
        WHERE asset_id = ? AND rowid >= last_insert_rowid() - ?
        ORDER BY rowid ASC
        """,
        (asset_id, len(rows) - 1),
    ).fetchall()
    return [int(r["id"]) for r in sel]


def get_assets_without_person_scan(
    conn: sqlite3.Connection,
    *,
    limit: int = 1000,
    after_first_seen_at: str | None = None,
    after_asset_id: str | None = None,
) -> list[tuple[str, str | None, str]]:
    """Return `(asset_id, original_file_name, first_seen_at)` for assets
    that haven't been scanned for person yet.

    Uses **cursor pagination**, not LIMIT/OFFSET — the previous
    offset-based version had a subtle bug: the same process was
    marking rows NULL→0/1 while the outer loop incremented the offset,
    so the offset would skip entries that had moved up in the
    shrinking NULL set. With ~19k assets and 500-row pages, this
    caused the loop to terminate early at ~9000 scans even though
    ~8800 unscanned rows remained. Cursor pagination uses a compound
    (first_seen_at, asset_id) key — pass back the last row's values
    on each call and the next call picks up right where we left off,
    regardless of how many rows the current call marked.

    Returns rows in `ORDER BY first_seen_at ASC, asset_id ASC` so
    re-running after an interruption always resumes deterministically
    — the same asset never gets scanned twice even if the cursor
    pointed at it before the previous run died.
    """
    if after_first_seen_at is None:
        rows = conn.execute(
            """
            SELECT asset_id, original_file_name, first_seen_at
            FROM assets
            WHERE has_person IS NULL
            ORDER BY first_seen_at ASC, asset_id ASC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    else:
        # Compound key: skip past (after_ts, after_id). Both columns
        # are part of ORDER BY so this is a clean continuation even when
        # multiple rows share the same first_seen_at.
        rows = conn.execute(
            """
            SELECT asset_id, original_file_name, first_seen_at
            FROM assets
            WHERE has_person IS NULL
              AND (first_seen_at > ?
                   OR (first_seen_at = ? AND asset_id > ?))
            ORDER BY first_seen_at ASC, asset_id ASC
            LIMIT ?
            """,
            (after_first_seen_at, after_first_seen_at, after_asset_id, limit),
        ).fetchall()
    return [
        (r["asset_id"], r["original_file_name"], r["first_seen_at"])
        for r in rows
    ]


def count_assets_without_person_scan(conn: sqlite3.Connection) -> int:
    """How many assets still need to be scanned. Used by the pipeline
    log line at stage entry."""
    return conn.execute(
        "SELECT COUNT(*) FROM assets WHERE has_person IS NULL"
    ).fetchone()[0]


def mark_person_scanned(
    conn: sqlite3.Connection, *, asset_id: str, has_person: bool
) -> None:
    """Atomic flag-set after YOLO has scanned this asset for person.
    Setting `has_person` to 0 or 1 removes the row from the pipeline's
    "needs scan" set (the `IS NULL` gate), so a successful mark is
    idempotent against re-runs."""
    conn.execute(
        "UPDATE assets SET has_person = ? WHERE asset_id = ?",
        (1 if has_person else 0, asset_id),
    )


def fetch_detections(
    conn: sqlite3.Connection,
    *,
    asset_id: str,
    min_score: float = 0.0,
    rank: str = "species",
) -> list[dict]:
    rows = conn.execute(
        """
        SELECT id, label, score, x, y, w, h
        FROM detections
        WHERE asset_id = ? AND score >= ?
        ORDER BY score DESC
        """,
        (asset_id, min_score),
    ).fetchall()
    if not rows:
        return []
    # Attach bbox_predictions (BioCLIP on the crop) in one IN-clause
    # query so callers don't have to do the join themselves.
    det_ids = [r["id"] for r in rows]
    bbox = fetch_bbox_predictions(conn, detection_ids=det_ids, rank=rank)
    out = []
    for r in rows:
        d = dict(r)
        d["bbox_predictions"] = bbox.get(r["id"], [])
        out.append(d)
    return out


def get_detection_with_asset_url(
    conn: sqlite3.Connection,
    *,
    detection_id: int,
) -> dict | None:
    """Look up a single detection (id, asset_id, bbox xywh, label,
    score) joined with the asset's `original_url`. Used by the
    per-crop KNN reclassification endpoint to fetch the bbox's
    bounding box and the URL of the image to download. Returns
    None if either row is missing.
    """
    row = conn.execute(
        """
        SELECT d.id AS det_id, d.asset_id, d.label, d.score,
               d.x, d.y, d.w, d.h,
               a.original_url, a.original_file_name
        FROM detections d
        JOIN assets a ON a.asset_id = d.asset_id
        WHERE d.id = ?
        """,
        (detection_id,),
    ).fetchone()
    if row is None:
        return None
    return dict(row)


# ---------- plant attribution --------------------------------------------
# A small pure function that combines the whole-image BioCLIP top-K with
# the YOLO bbox / BioCLIP-on-crop predictions into a single "plants in
# this image" answer. The rule is described in the plan at
# ~/.claude/plans/sparkling-strolling-sparkle.md — short version:
#   - When the whole-image Plantae kingdom score is at or above
#     PLANTAE_FLOOR (default 0.10), the whole-image top-K species are
#     the attribution. The YOLO bbox is shown only when a YOLO crop
#     added a species the whole image missed.
#   - When the whole image is below PLANTAE_FLOOR, fall back to YOLO
#     crops whose top-1 BioCLIP species is Plantae (any score) OR any
#     BioCLIP species with score >= CROP_SCORE_FLOOR. The bbox is then
#     "justified" because there is no whole-image signal to anchor it.
#   - YOLO candidates below YOLO_BBOX_FLOOR (default 0.20) are dropped
#     entirely — they're usually spurious.
#
# The function is deliberately a pure transformer over already-fetched
# rows so it works on both the per-asset detail endpoint (which has the
# full detections payload) and the grid endpoint (which has only the
# whole-image top-K). Both call sites build the same dict shape so the
# frontend renders one consistent component.

# Default constants. Override per-call from app.py if needed.
_PLANTAE_FLOOR_DEFAULT = 0.10
_YOLO_BBOX_FLOOR_DEFAULT = 0.20
_CROP_SCORE_FLOOR_DEFAULT = 0.50
# Per-row minimum score for whole-image species to appear in the
# summary. BioCLIP's species-rank top-K is exhaustive (typically 5
# rows descending from a confident top-1 down to ~1%) — listing the
# tail as "plants in this image" is noise. 5% is a reasonable cutoff:
# a real second candidate on a 6k-species tree sits well above this,
# while plausible-but-wrong confusion barely reaches it.
_WHOLE_IMAGE_SPECIES_FLOOR_DEFAULT = 0.05
# Per-row minimum score for a YOLO crop to contribute. Looser than the
# whole-image floor because the bbox label already restricts the
# candidate to a plant-sized object, but still needs SOMETHING — a
# 0.03 crop means BioCLIP saw a uniform blob.
_YOLO_CROP_FLOOR_DEFAULT = 0.05


def _attribution_seed_whole_image(
    *,
    taxon_scores: dict,
    top_predictions: list[dict],
    plantae_floor: float,
    species_floor: float,
) -> list[dict]:
    """Return the whole-image rows if Plantae >= plantae_floor, else [].

    Each row is shaped like a PlantAttributionRow with source="whole_image"
    and no detection_id / yolo_score. The species order from the backend
    (BioCLIP top-K descending) is preserved. Two filters apply:
      - kingdom must be Plantae (the summary is plant-focused), and
      - score must be >= species_floor (drops the long tail of the
        top-K — typically 1-5% mass on candidates the model wasn't
        really considering).
    """
    plantae = (taxon_scores or {}).get("Plantae")
    if plantae is None or plantae < plantae_floor:
        return []
    rows: list[dict] = []
    for p in top_predictions or []:
        kingdom = (p.get("kingdom") or "").strip()
        if kingdom.lower() != "plantae":
            continue
        score = float(p.get("score", 0.0))
        if score < species_floor:
            continue
        rows.append(
            {
                "species": p.get("species", ""),
                "common_name": p.get("common_name") or None,
                "score": score,
                "kingdom": p.get("kingdom") or None,
                "family": p.get("family") or None,
                "genus": p.get("genus") or None,
                "source": "whole_image",
                "detection_id": None,
                "yolo_score": None,
            }
        )
    return rows


def _attribution_seed_yolo(
    *,
    taxon_scores: dict,
    detections: list[dict],
    yolo_bbox_floor: float,
    crop_score_floor: float,
    crop_floor: float,
) -> list[dict]:
    """Return YOLO+bbox-bioclip rows whose crop justifies attribution.

    A YOLO detection contributes its top-1 crop species when:
      - the YOLO box score is >= yolo_bbox_floor (drops noise), AND
      - the crop's top-1 BioCLIP species is Plantae (any score above
        crop_floor) OR has score >= crop_score_floor.

    Plantae-on-crop is more permissive than the whole-image floor (it
    uses crop_floor, default 0.05) because the bbox label already
    restricts the candidate to a plant-sized object — a 0.03 Plantae
    crop means BioCLIP saw a uniform blob, not a real plant, so we
    still drop it. The non-Plantae branch is gated on crop_score_floor
    (default 0.50) so generic YOLO boxes only contribute when the
    whole image is also strong plantae.
    """
    plantae = (taxon_scores or {}).get("Plantae")
    has_plantae = plantae is not None and plantae >= 0.10
    rows: list[dict] = []
    for d in detections or []:
        yolo_score = float(d.get("score", 0.0))
        if yolo_score < yolo_bbox_floor:
            continue
        bbox_preds = d.get("bbox_predictions") or []
        if not bbox_preds:
            continue
        top = bbox_preds[0]
        species = (top.get("species") or "").strip()
        if not species:
            continue
        crop_score = float(top.get("score", 0.0))
        kingdom = (top.get("kingdom") or "").strip()
        is_plantae_crop = kingdom.lower() == "plantae"
        # A crop is "justified" (i.e. the bbox is a real plant candidate)
        # when either:
        #   - the crop is Plantae AND its own score >= crop_floor (a
        #     real plant, even a weak one), OR
        #   - the whole image has Plantae context AND the crop itself
        #     is high-confidence (>= crop_score_floor). Whole-image
        #     Plantae alone isn't enough — without the bbox label being
        #     agreed to be a plant, it's just a generic YOLO box.
        # The crop_score >= crop_score_floor alone branch is
        # deliberately NOT included: a non-plant photo (e.g. person /
        # car) has no business contributing rows to a "plants in this
        # image" summary.
        justified = (
            (is_plantae_crop and crop_score >= crop_floor)
            or (has_plantae and crop_score >= crop_score_floor)
        )
        if not justified:
            continue
        rows.append(
            {
                "species": species,
                "common_name": top.get("common_name") or None,
                "score": crop_score,
                "kingdom": top.get("kingdom") or None,
                "family": top.get("family") or None,
                "genus": top.get("genus") or None,
                "source": "yolo",
                "detection_id": d.get("id"),
                "yolo_score": yolo_score,
            }
        )
    return rows


def _merge_attribution_rows(
    whole_rows: list[dict], yolo_rows: list[dict]
) -> list[dict]:
    """Merge whole-image + YOLO rows, deduping by species.

    Match key is case-insensitive species. Score is the max of the two
    contributing scores; source is the higher-priority of the two
    sources (`whole_image > mixed > yolo`). When the species came from
    both sources, the merged row keeps the detection_id / yolo_score
    from the YOLO row (so the bbox can be drawn) and is tagged
    source="mixed".
    """
    # Source priority — lower number wins when picking the tag.
    priority = {"whole_image": 0, "mixed": 1, "yolo": 2}

    by_key: dict[str, dict] = {}
    by_key_meta: dict[str, dict] = {}
    for r in whole_rows:
        key = (r.get("species") or "").strip().lower()
        if not key:
            continue
        by_key[key] = r
        by_key_meta[key] = {"sources": {"whole_image"}}
    for r in yolo_rows:
        key = (r.get("species") or "").strip().lower()
        if not key:
            continue
        existing = by_key.get(key)
        if existing is None:
            by_key[key] = r
            by_key_meta[key] = {"sources": {"yolo"}}
            continue
        # Both sources contributed. Keep the higher score for display
        # but tag as "mixed" and retain the YOLO detection_id so the
        # bbox is drawn.
        if r["score"] > existing["score"]:
            display_score = r["score"]
        else:
            display_score = existing["score"]
        merged = dict(existing)
        merged["score"] = display_score
        merged["source"] = "mixed"
        merged["detection_id"] = r.get("detection_id")
        merged["yolo_score"] = r.get("yolo_score")
        # Prefer non-empty taxonomy fields from the row that's contributing
        # to the display score.
        donor = r if r["score"] >= existing["score"] else existing
        for f in ("common_name", "kingdom", "family", "genus"):
            if not merged.get(f) and donor.get(f):
                merged[f] = donor[f]
        by_key[key] = merged
        by_key_meta[key]["sources"].add("yolo")

    # Stable order: highest score first; source priority breaks ties so
    # whole-image rows beat YOLO-only rows of the same score.
    merged_rows = list(by_key.values())
    merged_rows.sort(
        key=lambda x: (-float(x.get("score") or 0.0), priority.get(x.get("source", "yolo"), 99))
    )
    return merged_rows


def compute_plant_attribution(
    *,
    taxon_scores: dict | None,
    top_predictions: list[dict] | None,
    detections: list[dict] | None = None,
    plantae_floor: float = _PLANTAE_FLOOR_DEFAULT,
    yolo_bbox_floor: float = _YOLO_BBOX_FLOOR_DEFAULT,
    crop_score_floor: float = _CROP_SCORE_FLOOR_DEFAULT,
    whole_image_species_floor: float = _WHOLE_IMAGE_SPECIES_FLOOR_DEFAULT,
    yolo_crop_floor: float = _YOLO_CROP_FLOOR_DEFAULT,
) -> dict:
    """Combine whole-image + YOLO evidence into a single attribution.

    Pure function — no DB access. The DB-bound helpers (`fetch_taxon_scores`,
    `fetch_predictions`, `fetch_detections`) need to be called by the
    caller; this just joins their results.

    Returns a dict shaped like the backend `plant_attribution` field:
        {
          "source": "whole_image" | "yolo" | "mixed" | "none",
          "rows": [PlantAttributionRow, ...],
          "highlight_detection_ids": [int, ...],
          "plantae_score": float | None,
        }
    """
    taxon_scores = taxon_scores or {}
    top_predictions = top_predictions or []
    detections = detections or []
    plantae = taxon_scores.get("Plantae")

    whole_rows = _attribution_seed_whole_image(
        taxon_scores=taxon_scores,
        top_predictions=top_predictions,
        plantae_floor=plantae_floor,
        species_floor=whole_image_species_floor,
    )
    yolo_rows = _attribution_seed_yolo(
        taxon_scores=taxon_scores,
        detections=detections,
        yolo_bbox_floor=yolo_bbox_floor,
        crop_score_floor=crop_score_floor,
        crop_floor=yolo_crop_floor,
    )
    rows = _merge_attribution_rows(whole_rows, yolo_rows)

    # What the canvas should draw. A detection_id is highlighted when
    # ANY of its YOLO crops contributed to the rows (i.e. source was
    # yolo or mixed). Whole-image-only rows leave the canvas untouched.
    highlight_ids = sorted({
        r["detection_id"]
        for r in rows
        if r.get("detection_id") is not None
    })

    if whole_rows and yolo_rows:
        source = "mixed"
    elif whole_rows:
        source = "whole_image"
    elif yolo_rows:
        source = "yolo"
    else:
        source = "none"

    return {
        "source": source,
        "rows": rows,
        "highlight_detection_ids": highlight_ids,
        "plantae_score": float(plantae) if plantae is not None else None,
    }


# ---------- bbox_predictions --------------------------------------------


def replace_bbox_predictions(
    conn: sqlite3.Connection,
    *,
    detection_id: int,
    rank: str,
    rows: Iterable[dict],
) -> None:
    """Delete any cached bbox predictions for (detection, rank) and insert
    the new top-k rows in `position` order. No model versioning."""
    conn.execute(
        "DELETE FROM bbox_predictions WHERE detection_id=? AND rank=?",
        (detection_id, rank),
    )
    conn.executemany(
        """
        INSERT INTO bbox_predictions
          (detection_id, rank, position, species, common_name, score,
           kingdom, family, genus)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                detection_id,
                rank,
                i,
                r.get("species", "?"),
                common_names.clean(r.get("species"), r.get("common_name", "")),
                float(r.get("score", 0.0)),
                r.get("kingdom", ""),
                r.get("family", ""),
                r.get("genus", ""),
            )
            for i, r in enumerate(rows)
        ],
    )


def upsert_bbox_embedding(
    conn: sqlite3.Connection,
    *,
    detection_id: int,
    model_version: str,
    vector: np.ndarray,
) -> None:
    """Store one crop's L2-normalized image embedding (same row format as
    scripts/bbox_backfill_mac.py writes)."""
    arr = np.asarray(vector, dtype="<f4").reshape(-1)
    conn.execute(
        """
        INSERT OR REPLACE INTO bbox_embeddings
          (detection_id, model_version, dim, vector, computed_at)
        VALUES (?, ?, ?, ?, datetime('now'))
        """,
        (detection_id, model_version, arr.size, arr.tobytes()),
    )


def bbox_embedding_exists(conn: sqlite3.Connection, *, detection_id: int) -> bool:
    return conn.execute(
        "SELECT 1 FROM bbox_embeddings WHERE detection_id=?", (detection_id,)
    ).fetchone() is not None


def bbox_predictions_have_detection(
    conn: sqlite3.Connection, *, detection_id: int, rank: str, need: int
) -> bool:
    row = conn.execute(
        """
        SELECT COUNT(*) AS n FROM bbox_predictions
        WHERE detection_id=? AND rank=?
        """,
        (detection_id, rank),
    ).fetchone()
    return bool(row) and row["n"] >= need


def fetch_bbox_predictions(
    conn: sqlite3.Connection, *, detection_ids: list[int], rank: str
) -> dict[int, list[dict]]:
    """Bulk fetch: returns {detection_id: [top-k rows in position order]}."""
    if not detection_ids:
        return {}
    placeholders = ",".join("?" for _ in detection_ids)
    rows = conn.execute(
        f"""
        SELECT detection_id, position, species, common_name, score,
               kingdom, family, genus
        FROM bbox_predictions
        WHERE detection_id IN ({placeholders}) AND rank = ?
        ORDER BY detection_id ASC, position ASC
        """,
        [*detection_ids, rank],
    ).fetchall()
    out: dict[int, list[dict]] = {did: [] for did in detection_ids}
    for row in rows:
        out[row["detection_id"]].append(
            {
                "position": row["position"],
                "species": row["species"],
                "common_name": row["common_name"] or "",
                "score": row["score"],
                "kingdom": row["kingdom"] or "",
                "family": row["family"] or "",
                "genus": row["genus"] or "",
            }
        )
    return out


# ---------- box-level similarity -----------------------------------------
#
# Box crops and whole photos live in the same teacher BioCLIP space (both
# are 768-d L2-normalized vectors). The index below concatenates them so a
# crop query can return both similar crops and similar whole photos — the
# whole photo is the "virtual box" fallback when YOLO found no plant box.
# The matrix is materialized once per (db mtime, model_version, include_photos)
# and cached in-process; 91k boxes + 20k photos is ~340 MB.

_BBOX_INDEX_LOCK = threading.Lock()
_BBOX_INDEX_CACHE: dict | None = None
_BBOX_INDEX_KEY: tuple | None = None


def bbox_embedding(
    conn: sqlite3.Connection, detection_id: int
) -> tuple[int, str, np.ndarray] | None:
    """Return (dim, model_version, vector) for one detection crop."""
    row = conn.execute(
        "SELECT dim, model_version, vector FROM bbox_embeddings WHERE detection_id=?",
        (int(detection_id),),
    ).fetchone()
    if row is None:
        return None
    vector = np.frombuffer(row["vector"], dtype="<f4").copy()
    if vector.size != int(row["dim"]):
        return None
    return int(row["dim"]), str(row["model_version"]), vector


def _bbox_index(conn: sqlite3.Connection, model_version: str, include_photos: bool) -> dict:
    """Materialize the box + photo embedding matrix, cached by DB mtime.

    Each row also carries its source asset_id (and a per-asset box count)
    so the neighbor query can collapse N crops from one photo into one
    result.  The corpus is intentionally still crop-level: a bouquet may
    have ten useful flower crops, and the caller may want the best one;
    only the *result* is deduped per source image.
    """
    global _BBOX_INDEX_CACHE, _BBOX_INDEX_KEY
    path_row = conn.execute("PRAGMA database_list").fetchone()
    db_path = path_row[2] if path_row else ""
    try:
        stat = os.stat(db_path) if db_path else None
    except OSError:
        stat = None
    key = (
        db_path,
        stat.st_mtime_ns if stat else 0,
        stat.st_size if stat else 0,
        model_version,
        bool(include_photos),
    )
    with _BBOX_INDEX_LOCK:
        if _BBOX_INDEX_KEY == key and _BBOX_INDEX_CACHE is not None:
            return _BBOX_INDEX_CACHE

    # Rows stream straight into one preallocated float32 matrix. The old
    # fetchall -> per-row copies -> vstack -> normalized copy path held the
    # vectors ~4x at peak (1.67 GB for a 376 MB matrix on the prod DB, and
    # glibc kept RSS at 1.2 GB afterwards); this one peaks at the matrix
    # plus one row.
    #
    # Join detections so an orphan bbox_embeddings row (shouldn't happen
    # with the FK, but old DBs may have one) is never indexed without a
    # source asset.
    box_sql = """
        FROM bbox_embeddings e
        JOIN detections d ON d.id = e.detection_id
        WHERE e.model_version = ? AND e.dim = 768
    """
    n_box = int(conn.execute(f"SELECT COUNT(*) {box_sql}", (model_version,)).fetchone()[0])
    n_photo = 0
    if include_photos and n_box:
        n_photo = int(conn.execute("SELECT COUNT(*) FROM embeddings WHERE dim = 768").fetchone()[0])

    matrix = np.empty((n_box + n_photo, 768), dtype=np.float32)
    ids: list[tuple[str, int | str]] = []
    asset_by_pos: list[str] = []
    n = 0
    for row in conn.execute(
        f"SELECT e.detection_id, e.vector, d.asset_id {box_sql}", (model_version,)
    ):
        if n >= n_box:
            break  # rows added since the count; the next mtime key rebuilds
        vec = np.frombuffer(row[1], dtype="<f4")
        if vec.size != 768:
            continue
        matrix[n] = vec
        ids.append(("box", int(row[0])))
        asset_by_pos.append(str(row[2]))
        n += 1
    n_box_rows = n
    if n_photo:
        for row in conn.execute(
            "SELECT asset_id, vector FROM embeddings WHERE dim = 768 ORDER BY asset_id"
        ):
            if n >= n_box_rows + n_photo:
                break
            vec = np.frombuffer(row[1], dtype="<f4")
            if vec.size != 768:
                continue
            matrix[n] = vec
            ids.append(("photo", row[0]))
            asset_by_pos.append(str(row[0]))
            n += 1
    if n < len(matrix):
        matrix = matrix[:n].copy()

    asset_box_counts: dict[str, int] = {}
    for aid in asset_by_pos[:n_box_rows]:
        asset_box_counts[aid] = asset_box_counts.get(aid, 0) + 1

    if not ids:
        result = {
            "ids": [],
            "matrix": np.empty((0, 768), dtype="<f4"),
            "index": {},
            "asset_by_pos": [],
            "asset_box_counts": {},
        }
    else:
        # In place, in slices: a full-matrix temporary would double the peak.
        for start in range(0, len(matrix), 16384):
            block = matrix[start:start + 16384]
            block /= np.maximum(np.linalg.norm(block, axis=1, keepdims=True), 1e-12)
        result = {
            "ids": ids,
            "matrix": matrix,
            "index": {key: i for i, key in enumerate(ids)},
            "asset_by_pos": asset_by_pos,
            "asset_box_counts": asset_box_counts,
        }
    with _BBOX_INDEX_LOCK:
        _BBOX_INDEX_KEY = key
        _BBOX_INDEX_CACHE = result
    return result


def bbox_neighbors(
    conn: sqlite3.Connection,
    *,
    detection_id: int,
    k: int = 12,
    offset: int = 0,
    include_photos: bool = True,
) -> dict | None:
    """Top-K similar source images for a detection crop, after skipping the
    first `offset` images.

    Box and photo vectors both live in the teacher BioCLIP space, but the
    result is collapsed to **one row per source asset**. A target photo
    with ten flower crops contributes only its highest-scoring crop; its
    `n_boxes` field records how many crops it had. The query photo is
    excluded entirely — every crop from the same image plus its whole
    photo — so a bouquet cannot fill the list with itself.

    `k` therefore means "k distinct source images", not "k crops".
    """
    query = bbox_embedding(conn, detection_id)
    if query is None:
        return None
    _dim, model_version, vec = query
    norm = float(np.linalg.norm(vec))
    if norm <= 0:
        return None
    vec = vec / norm

    qrow = get_detection_with_asset_url(conn, detection_id=int(detection_id)) or {}
    if not qrow:
        return None
    query_asset = str(qrow.get("asset_id") or "")

    index = _bbox_index(conn, model_version, include_photos)
    ids = index["ids"]
    matrix = index["matrix"]
    if not ids or matrix.size == 0:
        return None
    asset_by_pos = index.get("asset_by_pos") or []
    asset_box_counts = index.get("asset_box_counts") or {}
    if len(asset_by_pos) != len(ids):
        # Old cached index or a hand-built test; no way to dedupe safely.
        return None

    query_pos = index["index"].get(("box", int(detection_id)))
    sims = matrix @ vec
    if query_pos is not None:
        sims[query_pos] = -2.0
    if query_asset:
        for pos, aid in enumerate(asset_by_pos):
            if aid == query_asset:
                sims[pos] = -2.0

    skip = max(0, int(offset))
    take = min(skip + max(1, int(k)), len(ids))
    order = np.argsort(-sims, kind="stable")
    selected: list[tuple[str, int | str, str, float]] = []
    seen_assets: set[str] = {query_asset} if query_asset else set()
    for pos in order:
        if len(selected) >= take:
            break
        score = float(sims[int(pos)])
        if score <= -1.5:
            continue
        kind, ident = ids[int(pos)]
        aid = str(asset_by_pos[int(pos)] or "")
        if not aid or aid in seen_assets:
            continue
        seen_assets.add(aid)
        selected.append((str(kind), ident, aid, score))
    if not selected:
        return None
    selected = selected[skip:]

    box_hits: list[tuple[int, float, str]] = [
        (int(ident), score, aid)
        for kind, ident, aid, score in selected if kind == "box"
    ]
    photo_hits: list[tuple[str, float, str]] = [
        (str(ident), score, aid)
        for kind, ident, aid, score in selected if kind == "photo"
    ]

    box_meta: dict[int, dict] = {}
    box_preds: dict[int, list[dict]] = {}
    if box_hits:
        box_ids = [did for did, _, _ in box_hits]
        placeholders = ",".join("?" for _ in box_ids)
        rows = conn.execute(
            f"""
            SELECT d.id, d.asset_id, d.label, d.score AS yolo_score,
                   d.x, d.y, d.w, d.h, a.original_file_name
            FROM detections d
            JOIN assets a ON a.asset_id = d.asset_id
            WHERE d.id IN ({placeholders})
            """,
            box_ids,
        ).fetchall()
        box_meta = {int(r["id"]): dict(r) for r in rows}
        box_preds = fetch_bbox_predictions(conn, detection_ids=box_ids, rank="species")

    photo_meta: dict[str, dict] = {}
    photo_top: dict[str, dict] = {}
    if photo_hits:
        photo_ids = [aid for aid, _, _ in photo_hits]
        placeholders = ",".join("?" for _ in photo_ids)
        rows = conn.execute(
            f"SELECT asset_id, original_file_name FROM assets WHERE asset_id IN ({placeholders})",
            photo_ids,
        ).fetchall()
        photo_meta = {str(r["asset_id"]): dict(r) for r in rows}
        pred_rows = conn.execute(
            f"""
            SELECT asset_id, species, common_name, score
            FROM predictions
            WHERE rank='species' AND position=0
              AND asset_id IN ({placeholders})
            """,
            photo_ids,
        ).fetchall()
        photo_top = {str(r["asset_id"]): dict(r) for r in pred_rows}

    qpred = (fetch_bbox_predictions(conn, detection_ids=[int(detection_id)], rank="species")
             .get(int(detection_id)) or [])
    qtop = qpred[0] if qpred else {}
    query_payload = {
        "detection_id": int(detection_id),
        "asset_id": qrow.get("asset_id"),
        "label": qrow.get("label"),
        "score": qrow.get("score"),
        "x": qrow.get("x"),
        "y": qrow.get("y"),
        "w": qrow.get("w"),
        "h": qrow.get("h"),
        "original_file_name": qrow.get("original_file_name"),
        "species": qtop.get("species"),
        "common_name": qtop.get("common_name"),
        "species_score": qtop.get("score"),
        "thumb_url": f"/api/bbox/{int(detection_id)}/thumb",
    }

    neighbors: list[dict] = []
    for did, sim, aid in box_hits:
        meta = box_meta.get(did)
        if meta is None:
            continue
        top1 = (box_preds.get(did) or [None])[0] or {}
        neighbors.append({
            "kind": "box",
            "detection_id": did,
            "asset_id": meta["asset_id"],
            "label": meta["label"],
            "yolo_score": meta["yolo_score"],
            "similarity": sim,
            "species": top1.get("species"),
            "common_name": top1.get("common_name"),
            "species_score": top1.get("score"),
            "family": top1.get("family"),
            "genus": top1.get("genus"),
            "original_file_name": meta["original_file_name"],
            "thumb_url": f"/api/bbox/{did}/thumb",
            "n_boxes": int(asset_box_counts.get(aid, 1)),
        })
    for aid, sim, _source_aid in photo_hits:
        meta = photo_meta.get(aid)
        if meta is None:
            continue
        top1 = photo_top.get(aid) or {}
        neighbors.append({
            "kind": "photo",
            "asset_id": aid,
            "similarity": sim,
            "species": top1.get("species"),
            "common_name": top1.get("common_name"),
            "species_score": top1.get("score"),
            "original_file_name": meta["original_file_name"],
            "thumb_url": f"/thumb/{aid}?size=thumbnail",
            "n_boxes": int(asset_box_counts.get(aid, 0)),
        })

    neighbors.sort(key=lambda n: n["similarity"], reverse=True)
    return {
        "query": query_payload,
        "neighbors": neighbors,
        "model_version": model_version,
        "include_photos": bool(include_photos),
    }


# ---------- taxon_scores -------------------------------------------------


def upsert_taxon_scores(
    conn: sqlite3.Connection,
    *,
    asset_id: str,
    rank: str,
    scores: dict[str, float],
) -> None:
    """scores: {taxon_name: score}. Replaces any prior rows for the
    (asset, rank) pair."""
    conn.execute(
        "DELETE FROM taxon_scores WHERE asset_id=? AND rank=?",
        (asset_id, rank),
    )
    if not scores:
        return
    conn.executemany(
        """
        INSERT INTO taxon_scores (asset_id, rank, taxon_name, score)
        VALUES (?, ?, ?, ?)
        """,
        [(asset_id, rank, name, float(s)) for name, s in scores.items()],
    )


def taxon_scores_have_asset(
    conn: sqlite3.Connection, *, asset_id: str, rank: str
) -> bool:
    row = conn.execute(
        "SELECT 1 FROM taxon_scores WHERE asset_id=? AND rank=? LIMIT 1",
        (asset_id, rank),
    ).fetchone()
    return row is not None


def bulk_taxon_scores_have_assets(
    conn: sqlite3.Connection, *, asset_ids: list[str], rank: str
) -> set[str]:
    """Returns the subset of `asset_ids` that have at least one row
    in `taxon_scores` for `rank`. One SELECT for the whole batch —
    replaces per-asset `taxon_scores_have_asset` which was the
    dominant cost (~30 s for 10k cached photos)."""
    if not asset_ids:
        return set()
    placeholders = ",".join("?" for _ in asset_ids)
    rows = conn.execute(
        f"SELECT DISTINCT asset_id FROM taxon_scores "
        f"WHERE rank=? AND asset_id IN ({placeholders})",
        [rank, *asset_ids],
    ).fetchall()
    return {r["asset_id"] for r in rows}


def bulk_fetch_taxon_scores(
    conn: sqlite3.Connection,
    *,
    asset_ids: list[str],
    rank: str,
) -> dict[str, dict[str, float]]:
    """Bulk: returns {asset_id: {taxon_name: score}} for all the
    given asset_ids in a single SELECT. Replaces per-asset
    `fetch_taxon_scores` calls. The earlier bulk version of the
    pipeline search loop confused `bulk_asset_rows` (assets table)
    with `fetch_taxon_scores` (taxon_scores table) — the assets
    table has no Plantae/Fungi columns, so every cached asset was
    scored as 0.0 and the search boundary logic stopped after the
    first batch. This helper fixes that.
    """
    if not asset_ids:
        return {}
    placeholders = ",".join("?" for _ in asset_ids)
    rows = conn.execute(
        f"""
        SELECT asset_id, taxon_name, score
          FROM taxon_scores
         WHERE rank = ? AND asset_id IN ({placeholders})
        """,
        [rank, *asset_ids],
    ).fetchall()
    out: dict[str, dict[str, float]] = {}
    for r in rows:
        out.setdefault(r["asset_id"], {})[r["taxon_name"]] = float(r["score"])
    return out


def fetch_taxon_scores(
    conn: sqlite3.Connection,
    *,
    asset_ids: list[str],
    rank: str,
) -> dict[str, dict[str, float]]:
    """Bulk: returns {asset_id: {taxon_name: score}}."""
    if not asset_ids:
        return {}
    placeholders = ",".join("?" for _ in asset_ids)
    rows = conn.execute(
        f"""
        SELECT asset_id, taxon_name, score
        FROM taxon_scores
        WHERE rank = ? AND asset_id IN ({placeholders})
        """,
        [rank, *asset_ids],
    ).fetchall()
    out: dict[str, dict[str, float]] = {aid: {} for aid in asset_ids}
    for r in rows:
        out[r["asset_id"]][r["taxon_name"]] = float(r["score"])
    return out


def find_plantae_assets(
    conn: sqlite3.Connection,
    *,
    min_score: float,
    people_filter: int | None = None,
) -> list[str]:
    """Backward-compat shim — delegates to find_kingdom_assets with
    kingdom='Plantae'. Used by the existing Plants-album feature;
    new code should call find_kingdom_assets directly so it works for
    any kingdom (Fungi / Animalia / ...). Accepts `people_filter` for
    the new sync-defaults UX; passed through unchanged."""
    return find_kingdom_assets(
        conn,
        kingdom="Plantae",
        min_score=min_score,
        people_filter=people_filter,
    )


# ---------- runs --------------------------------------------------------


def create_run(
    conn: sqlite3.Connection,
    *,
    query: str,
    n_requested: int,
    rank: str = "",
    top_k: int = 0,
) -> int:
    cur = conn.execute(
        """
        INSERT INTO runs (query, n_requested, rank, top_k)
        VALUES (?, ?, ?, ?)
        """,
        (query, n_requested, rank, top_k),
    )
    return int(cur.lastrowid)


def finish_run(
    conn: sqlite3.Connection, *, run_id: int, n_new: int, n_cached: int
) -> None:
    conn.execute(
        """
        UPDATE runs
        SET finished_at = datetime('now'),
            n_new       = ?,
            n_cached    = ?
        WHERE id = ?
        """,
        (n_new, n_cached, run_id),
    )


def list_runs(conn: sqlite3.Connection, *, limit: int = 50) -> list[dict]:
    rows = conn.execute(
        """
        SELECT id, query, n_requested, rank, top_k, n_clusters,
               started_at, finished_at, n_new, n_cached
        FROM runs
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [dict(r) for r in rows]


def get_run(conn: sqlite3.Connection, run_id: int) -> dict | None:
    row = conn.execute(
        """
        SELECT id, query, n_requested, rank, top_k, n_clusters,
               started_at, finished_at, n_new, n_cached
        FROM runs WHERE id = ?
        """,
        (run_id,),
    ).fetchone()
    return dict(row) if row else None


def latest_run(conn: sqlite3.Connection) -> dict | None:
    rows = list_runs(conn, limit=1)
    return rows[0] if rows else None


# ---------- knn_predictions ---------------------------------------------


def replace_knn_predictions(
    conn: sqlite3.Connection,
    *,
    asset_id: str,
    index_version: str,
    k: int,
    rows: Iterable[dict],
) -> None:
    """Delete any cached KNN rows for (asset, version, k) and insert the
    new ones. Caller passes a list with exactly one dict (the KNN result
    for this asset) — same shape regardless of K (top-1 consensus is
    stored as the row; the full neighbor list is in `neighbors` JSON).
    """
    conn.execute(
        "DELETE FROM knn_predictions WHERE asset_id=? AND index_version=? AND k=?",
        (asset_id, index_version, k),
    )
    for r in rows:
        # `neighbors` is a list of {uuid, species, common_name, sim} dicts;
        # serialize once for the JSON column.
        import json as _json
        neighbors_json = r.get("neighbors_json")
        if neighbors_json is None:
            neighbors_json = _json.dumps(r.get("neighbors", []))
        conn.execute(
            """
            INSERT INTO knn_predictions
              (asset_id, index_version, k, top_species, common_name,
               score, kingdom, family, genus, neighbors)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                asset_id,
                index_version,
                k,
                r.get("top_species") or "",
                r.get("common_name") or "",
                float(r.get("score", 0.0)),
                r.get("kingdom") or "",
                r.get("family") or "",
                r.get("genus") or "",
                neighbors_json,
            ),
        )


def fetch_knn_predictions(
    conn: sqlite3.Connection,
    *,
    asset_ids: list[str],
    index_version: str,
    k: int,
) -> dict[str, dict]:
    """Bulk fetch KNN results for a list of asset_ids. Returns
    {asset_id: {top_species, common_name, score, kingdom, family,
                genus, neighbors, computed_at}}. Missing rows are
    omitted from the result dict (caller should default-handle).
    """
    if not asset_ids:
        return {}
    import json as _json
    placeholders = ",".join("?" for _ in asset_ids)
    rows = conn.execute(
        f"""
        SELECT asset_id, top_species, common_name, score, kingdom,
               family, genus, neighbors, computed_at
        FROM knn_predictions
        WHERE index_version=? AND k=? AND asset_id IN ({placeholders})
        """,
        [index_version, k, *asset_ids],
    ).fetchall()
    out: dict[str, dict] = {}
    for r in rows:
        try:
            neighbors = _json.loads(r["neighbors"])
        except Exception as e:
            _log.warning(
                "knn %s: bad neighbors json (%s); defaulting to []",
                r["asset_id"], e,
            )
            neighbors = []
        out[r["asset_id"]] = {
            "top_species": r["top_species"] or None,
            "common_name": r["common_name"] or "",
            "score": float(r["score"]),
            "kingdom": r["kingdom"] or "",
            "family": r["family"] or "",
            "genus": r["genus"] or "",
            "neighbors": neighbors,
            # Echo the cache key back so callers can hand the row
            # straight to the frontend (which types them as required
            # fields on KnnRow) without re-threading their own args.
            "index_version": index_version,
            "k": k,
            "computed_at": r["computed_at"],
        }
    return out


def knn_predictions_have_asset(
    conn: sqlite3.Connection,
    *,
    asset_id: str,
    index_version: str,
    k: int,
) -> bool:
    """Cache check: is there already a KNN row for (asset, version, k)?"""
    row = conn.execute(
        """
        SELECT 1 FROM knn_predictions
        WHERE asset_id=? AND index_version=? AND k=? LIMIT 1
        """,
        (asset_id, index_version, k),
    ).fetchone()
    return row is not None


def knn_reference_url_known(conn: sqlite3.Connection, url: str) -> bool:
    """Is `url` the `identifier` of a neighbor we actually stored?

    Backs the /api/knn/ref-thumb proxy's allowlist. The proxy fetches
    arbitrary external hosts, so it must not accept a caller-supplied
    URL on trust — otherwise it's an open SSRF relay into whatever the
    server can reach (the Immich instance, the router, link-local
    metadata endpoints). Requiring the URL to already appear in a
    neighbors blob closes it to URLs that came out of our own index.

    Substring-matched against the neighbors JSON in both KNN caches.
    The quotes around `url` in the pattern anchor it to a complete JSON
    string value, so a prefix like "https://evil.test/" can't match by
    being a prefix of a legitimate entry. Both tables hold one row per
    asset/detection, so the scan is small.
    """
    # LIKE wildcards in the URL itself would widen the match, so escape
    # them and declare the escape character.
    escaped = url.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    pattern = f'%"{escaped}"%'
    for table in ("knn_predictions", "bbox_knn_predictions"):
        row = conn.execute(
            f"SELECT 1 FROM {table} WHERE neighbors LIKE ? ESCAPE '\\' LIMIT 1",
            (pattern,),
        ).fetchone()
        if row is not None:
            return True
    return False


def list_knn_versions(conn: sqlite3.Connection) -> list[dict]:
    """Distinct (index_version, k) pairs in the cache, with row counts.
    Used by /api/knn-status to surface what's available."""
    rows = conn.execute(
        """
        SELECT index_version, k, COUNT(*) AS n,
               MIN(computed_at) AS first_at,
               MAX(computed_at) AS last_at
        FROM knn_predictions
        GROUP BY index_version, k
        ORDER BY last_at DESC
        """
    ).fetchall()
    return [dict(r) for r in rows]


# ---------- bbox_knn_predictions ----------------------------------------
# Per-detection (cropped bbox) KNN reclassification — separate cache
# from the asset-level knn_predictions so a per-crop rerun doesn't
# invalidate the whole-asset row. Same shape as the asset-level row;
# the cache key is (detection_id, version, k).

def replace_bbox_knn_predictions(
    conn: sqlite3.Connection,
    *,
    detection_id: int,
    index_version: str,
    k: int,
    row: dict,
) -> None:
    """Delete any cached bbox_knn rows for (detection, version, k) and
    insert the new one. `row` mirrors the per-asset KNN dict shape:
    {top_species, common_name, score, kingdom, family, genus,
    neighbors: [{uuid, species, common_name, sim}, ...]}.
    """
    conn.execute(
        "DELETE FROM bbox_knn_predictions "
        "WHERE detection_id=? AND index_version=? AND k=?",
        (detection_id, index_version, k),
    )
    import json as _json
    neighbors_json = _json.dumps(row.get("neighbors", []))
    conn.execute(
        """
        INSERT INTO bbox_knn_predictions
          (detection_id, index_version, k, top_species, common_name,
           score, kingdom, family, genus, neighbors)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            detection_id,
            index_version,
            k,
            row.get("top_species") or "",
            row.get("common_name") or "",
            float(row.get("score", 0.0)),
            row.get("kingdom") or "",
            row.get("family") or "",
            row.get("genus") or "",
            neighbors_json,
        ),
    )


def fetch_bbox_knn_predictions(
    conn: sqlite3.Connection,
    *,
    detection_ids: list[int],
    index_version: str,
    k: int,
) -> dict[int, dict]:
    """Bulk fetch bbox_knn rows. Returns {detection_id: {...}}.
    Missing rows are omitted (caller should default-handle)."""
    if not detection_ids:
        return {}
    import json as _json
    placeholders = ",".join("?" for _ in detection_ids)
    rows = conn.execute(
        f"""
        SELECT detection_id, top_species, common_name, score, kingdom,
               family, genus, neighbors, computed_at
        FROM bbox_knn_predictions
        WHERE index_version=? AND k=? AND detection_id IN ({placeholders})
        """,
        [index_version, k, *detection_ids],
    ).fetchall()
    out: dict[int, dict] = {}
    for r in rows:
        try:
            neighbors = _json.loads(r["neighbors"])
        except Exception:
            neighbors = []
        out[int(r["detection_id"])] = {
            "top_species": r["top_species"] or None,
            "common_name": r["common_name"] or "",
            "score": float(r["score"]),
            "kingdom": r["kingdom"] or "",
            "family": r["family"] or "",
            "genus": r["genus"] or "",
            "neighbors": neighbors,
            "computed_at": r["computed_at"],
        }
    return out


def bbox_knn_predictions_have_detection(
    conn: sqlite3.Connection,
    *,
    detection_id: int,
    index_version: str,
    k: int,
) -> bool:
    """Cache check: is there already a bbox_knn row for (det, ver, k)?"""
    row = conn.execute(
        """
        SELECT 1 FROM bbox_knn_predictions
        WHERE detection_id=? AND index_version=? AND k=? LIMIT 1
        """,
        (detection_id, index_version, k),
    ).fetchone()
    return row is not None


def enrich_with_knn(
    conn: sqlite3.Connection,
    buckets: list[dict],
    *,
    index_version: str | None = None,
    k: int | None = None,
) -> None:
    """Attach a `knn` field to each bucket in-place if a KNN row exists
    for (asset, version, k). If `index_version` / `k` are None, the
    most-populated pair is auto-detected from the knn_predictions table
    (cheap — one GROUP BY query). Missing rows are left with no `knn`
    key, which the UI renders as the "Reclassify with KNN" empty state."""
    if not buckets:
        return
    if index_version is None or k is None:
        row = conn.execute(
            """
            SELECT index_version, k, COUNT(*) AS n
            FROM knn_predictions
            GROUP BY index_version, k
            ORDER BY n DESC, MAX(computed_at) DESC
            LIMIT 1
            """
        ).fetchone()
        if row is None:
            return
        if index_version is None:
            index_version = row["index_version"]
        if k is None:
            k = row["k"]
    asset_ids = [b["asset_id"] for b in buckets]
    rows = fetch_knn_predictions(
        conn, asset_ids=asset_ids, index_version=index_version, k=k
    )
    for b in buckets:
        if b["asset_id"] in rows:
            b["knn"] = rows[b["asset_id"]]


# ---------- near-dup groups ---------------------------------------------


# Cosine similarity >= this between two BioCLIP embeddings means the
# assets are visually (near-)identical — different bytes, same picture.
# 0.99 is a strict threshold tuned for BioCLIP-2 768-d L2-normalized
# vectors: identical-looking JPEGs round to ≥0.99 even when the bytes
# differ slightly (re-encoding, EXIF, etc.).
NEAR_DUP_THRESHOLD = float(
    os.environ.get("NEAR_DUP_THRESHOLD", "0.97")
)  # cosine: 0.99 = exact dup, 0.97 ≈ same plant/slightly different angle.
# 0.97 was calibrated on TEACHER (BioCLIP-2) geometry. Distilled student
# embeddings (ENGINE=mobile-*) compress variance — more distinct photos
# land within 0.97 — so the S0 A/B instance raises this via env (compose
# sets NEAR_DUP_THRESHOLD=0.99) or the grid hides ~37% of photos as
# "near-dups" vs teacher's ~9%.


def compute_near_dup_groups(
    conn: sqlite3.Connection,
    *,
    asset_ids: list[str],
    threshold: float = NEAR_DUP_THRESHOLD,
) -> dict[str, list[str]]:
    """Return {asset_id: [other_asset_ids in same near-dup group]} for the
    given asset_ids. Groups are transitively closed: A~B and B~C put all
    three in one group. The returned lists do NOT include the asset
    itself; only its near-dup siblings.

    Memory-aware: computes the upper-triangle of `mat @ mat.T` in row
    chunks instead of materializing the full N×N matrix. The dense
    matmul was 1.4 GB at N=19k; the chunked path peaks at ~40 MB
    (chunk=512 × N × 4 bytes), and the `np.where` + bulk-union
    replaces the old Python double loop (~180M iterations at N=19k)
    with a single vectorized pass per chunk.
    """
    # Chunk size for the row-wise matmul. 512 rows × 19k cols × 4 B
    # ≈ 39 MB; tweak if your machine's tighter or looser on RAM.
    _CHUNK = 512

    if not asset_ids:
        return {}
    placeholders = ",".join("?" for _ in asset_ids)
    rows = conn.execute(
        f"SELECT asset_id, vector FROM embeddings "
        f"WHERE asset_id IN ({placeholders})",
        asset_ids,
    ).fetchall()
    if not rows:
        return {aid: [] for aid in asset_ids}
    ids = [r["asset_id"] for r in rows]
    mat = np.stack(
        [np.frombuffer(r["vector"], dtype="<f4").copy() for r in rows]
    )
    n = len(ids)
    if n < 2:
        return {aid: [] for aid in ids}

    # Union-Find with path compression.
    parent = {aid: aid for aid in ids}

    def find(x: str) -> str:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    def union(x: str, y: str) -> None:
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py

    # Chunked row matmul. Each block is (chunk, N) float32 — bounded
    # by _CHUNK. np.where surfaces all (i_local, j) pairs above the
    # threshold in one C-level pass; the upper-triangle mask drops
    # half of them (the other half was captured in an earlier chunk).
    for i in range(0, n, _CHUNK):
        sim_block = mat[i:i + _CHUNK] @ mat.T  # (chunk, N) float32
        rows_idx, cols_idx = np.where(sim_block >= threshold)
        i_global = i + rows_idx
        # Only union pairs where j > i_global (upper triangle).
        mask = cols_idx > i_global
        for ii, jj in zip(i_global[mask].tolist(), cols_idx[mask].tolist()):
            union(ids[ii], ids[jj])

    # Group by root.
    members: dict[str, list[str]] = {}
    for aid in ids:
        members.setdefault(find(aid), []).append(aid)

    # Each asset's near-dup list = everyone else in its group.
    out: dict[str, list[str]] = {aid: [] for aid in asset_ids}
    for group in members.values():
        if len(group) < 2:
            continue
        for aid in group:
            out[aid] = [other for other in group if other != aid]
    return out



# Module-level cache for the global near-dup map. Computed once across
# every embedded asset (~10k matmul O(N²) dot products). Invalidate by
# calling invalidate_global_near_dup_cache() after a pipeline run.
_GLOBAL_NEAR_DUP_CACHE: dict[str, list[str]] | None = None


def invalidate_global_near_dup_cache() -> None:
    global _GLOBAL_NEAR_DUP_CACHE
    _GLOBAL_NEAR_DUP_CACHE = None


def save_near_dup_cache(path: str | Path) -> None:
    """Pickle the current near-dup map to `path`. ~1 MB for 19k assets.
    Safe to call when the cache is populated; no-op if it's None (the
    pipeline-end warm should populate then save).

    Wraps the map with the threshold it was computed at, so changing
    NEAR_DUP_THRESHOLD (e.g. the S0 instance's env override) invalidates
    the on-disk cache instead of silently reusing the wrong grouping."""
    if _GLOBAL_NEAR_DUP_CACHE is None:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temp file then rename — atomic, so a crash mid-write
    # doesn't leave a half-baked pickle that the loader would reject.
    tmp = p.with_suffix(p.suffix + ".tmp")
    import pickle
    payload = {"threshold": NEAR_DUP_THRESHOLD, "groups": _GLOBAL_NEAR_DUP_CACHE}
    with open(tmp, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(p)


def load_near_dup_cache(path: str | Path) -> dict[str, list[str]] | None:
    """Load a previously-saved near-dup map. Returns None if the file
    doesn't exist, was computed at a different NEAR_DUP_THRESHOLD, is
    missing/wrong-version, or fails to unpickle (e.g. because the
    embeddings table changed)."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        import pickle
        with open(p, "rb") as f:
            cache = pickle.load(f)
        if not isinstance(cache, dict):
            return None
        # New format: {"threshold": float, "groups": {...}} — reject a
        # map built at a different threshold, it would silently
        # over/under-collapse.
        if "groups" in cache:
            if cache.get("threshold") != NEAR_DUP_THRESHOLD:
                return None
            cache = cache["groups"]
        # else: legacy plain {asset_id: [siblings]} — only ever written
        # at the 0.97 default, so it's valid whenever the threshold is
        # still the default.
        elif NEAR_DUP_THRESHOLD != 0.97:
            return None
        # Sanity: dict[str, list[str]]
        if any(not isinstance(v, list) for v in cache.values()):
            return None
        return cache
    except Exception:
        # Corrupt or mismatched pickle — treat as missing and let the
        # caller recompute.
        return None


def delete_near_dup_cache(path: str | Path) -> None:
    """Remove the on-disk cache. Called when the embeddings change so
    the next load falls back to a fresh compute."""
    p = Path(path)
    try:
        p.unlink()
    except FileNotFoundError:
        pass


def get_global_near_dup_groups(
    conn: sqlite3.Connection,
    *,
    threshold: float = NEAR_DUP_THRESHOLD,
) -> dict[str, list[str]]:
    """Compute (and cache) the corpus-wide near-dup map.

    Returns {asset_id: [sibling_asset_ids]} for every embedded asset.
    An asset never seen by compute_near_dup_groups gets an empty list
    (via the union-find result). This is the data the per-page results
    slice from.
    """
    global _GLOBAL_NEAR_DUP_CACHE
    if _GLOBAL_NEAR_DUP_CACHE is not None:
        return _GLOBAL_NEAR_DUP_CACHE

    # Build the corpus: every asset with an embedding.
    rows = conn.execute("SELECT asset_id FROM embeddings").fetchall()
    if not rows:
        _GLOBAL_NEAR_DUP_CACHE = {}
        return _GLOBAL_NEAR_DUP_CACHE

    asset_ids = [r["asset_id"] for r in rows]
    _GLOBAL_NEAR_DUP_CACHE = compute_near_dup_groups(
        conn, asset_ids=asset_ids, threshold=threshold
    )
    return _GLOBAL_NEAR_DUP_CACHE


# ---------- search_results ----------------------------------------------


def insert_search_results(
    conn: sqlite3.Connection,
    *,
    run_id: int,
    ordered_asset_ids: Iterable[str],
) -> None:
    conn.executemany(
        "INSERT INTO search_results (run_id, asset_id, rank_position) VALUES (?, ?, ?)",
        [(run_id, aid, i) for i, aid in enumerate(ordered_asset_ids)],
    )


def get_run_results(conn: sqlite3.Connection, *, run_id: int) -> list[dict]:
    """Join assets × predictions for the given run in a single SQL
    round-trip, ordered by the run's original search rank. Detections are
    fetched in a second query (joined to assets) and stitched in Python.
    The model_id/rank/top_k are read from the run row itself."""
    run = get_run(conn, run_id)
    if run is None:
        return []
    rank = run["rank"]
    top_k = run["top_k"] or 0

    rows = conn.execute(
        """
        SELECT sr.rank_position,
               a.asset_id,
               a.original_file_name,
               a.original_url,
               a.thumbnail_url,
               a.cluster_id,
               p.position  AS pred_pos,
               p.species   AS pred_species,
               p.common_name AS pred_common,
               p.score     AS pred_score,
               p.kingdom   AS pred_kingdom,
               p.family    AS pred_family,
               p.genus     AS pred_genus
        FROM search_results sr
        JOIN assets a ON a.asset_id = sr.asset_id
        LEFT JOIN predictions p
          ON p.asset_id = a.asset_id AND p.rank = ? AND p.position < ?
        WHERE sr.run_id = ?
        ORDER BY sr.rank_position ASC, p.position ASC
        """,
        (rank, top_k, run_id),
    ).fetchall()

    # Stitch the rows: one bucket per asset, preserving search order.
    by_asset: dict[str, dict] = {}
    order: list[str] = []
    for row in rows:
        aid = row["asset_id"]
        bucket = by_asset.get(aid)
        if bucket is None:
            bucket = {
                "asset_id": aid,
                "rank": row["rank_position"],   # 0-based Immich search rank
                "original_file_name": row["original_file_name"],
                "original_url": row["original_url"],
                "thumbnail_url": row["thumbnail_url"],
                "cluster_id": row["cluster_id"],
                "top_predictions": [],
                "taxon_scores": {},
            }
            by_asset[aid] = bucket
            order.append(aid)
        if row["pred_pos"] is not None:
            bucket["top_predictions"].append(
                {
                    "position": row["pred_pos"],
                    "species": row["pred_species"],
                    "common_name": row["pred_common"] or "",
                    "score": row["pred_score"],
                    "kingdom": row["pred_kingdom"] or "",
                    "family": row["pred_family"] or "",
                    "genus": row["pred_genus"] or "",
                }
            )

    # Detections in one query, indexed by asset. We also pull `id` so we
    # can attach bbox_predictions to each detection below.
    if by_asset:
        placeholders = ",".join("?" for _ in by_asset)
        det_rows = conn.execute(
            f"""
            SELECT id, asset_id, label, score, x, y, w, h
            FROM detections
            WHERE asset_id IN ({placeholders})
            ORDER BY asset_id, score DESC
            """,
            list(by_asset.keys()),
        ).fetchall()
        dets_by_asset: dict[str, list[dict]] = {aid: [] for aid in by_asset}
        all_det_ids: list[int] = []
        for row in det_rows:
            dets_by_asset[row["asset_id"]].append(
                {
                    "id": row["id"],
                    "label": row["label"],
                    "score": row["score"],
                    "x": row["x"],
                    "y": row["y"],
                    "w": row["w"],
                    "h": row["h"],
                    "bbox_predictions": [],
                }
            )
            all_det_ids.append(row["id"])
    else:
        dets_by_asset = {}
        all_det_ids = []

    # Bbox top-K, in one query, attached by detection_id.
    bbox_preds_by_det: dict[int, list[dict]] = {}
    if all_det_ids:
        bbox_preds_by_det = fetch_bbox_predictions(
            conn, detection_ids=all_det_ids, rank=rank
        )
    for aid in order:
        for d in dets_by_asset.get(aid, []):
            d["bbox_predictions"] = bbox_preds_by_det.get(d["id"], [])

    for aid in order:
        by_asset[aid]["detections"] = dets_by_asset.get(aid, [])

    # Near-duplicate groups: assets whose BioCLIP embeddings have
    # cosine similarity >= NEAR_DUP_THRESHOLD. Computed once per run
    # load (cheap — N=634 is ~200K dot products) and attached to each
    # result so the UI can fold the alternatives under one card.
    near_dup_groups = compute_near_dup_groups(
        conn, asset_ids=list(by_asset)
    )
    for aid, others in near_dup_groups.items():
        if aid in by_asset:
            by_asset[aid]["near_dups"] = [
                {
                    "asset_id": oid,
                    "original_file_name": by_asset[oid]["original_file_name"]
                    if oid in by_asset else "",
                    "thumbnail_url": by_asset[oid]["thumbnail_url"]
                    if oid in by_asset else "",
                }
                for oid in others
            ]
        else:
            by_asset[aid]["near_dups"] = []

    # Make sure every result has the key (even if no near-dups).
    for aid in by_asset:
        by_asset[aid].setdefault("near_dups", [])

    # Per-asset taxon-level scores. The kingdom-rank slice is the only
    # taxon rank we currently populate in the pipeline; the badge UI
    # reads `rank=kingdom` regardless of the run's primary rank.
    if by_asset:
        scores = fetch_taxon_scores(
            conn, asset_ids=list(by_asset), rank="kingdom"
        )
        for aid, bucket in by_asset.items():
            bucket["taxon_scores"] = scores.get(aid, {})

    # Attach cached KNN results (if any). enrich_with_knn mutates in place.
    enrich_with_knn(conn, list(by_asset.values()))

    return [by_asset[aid] for aid in order]


def get_run_taxonomy_summary(
    conn: sqlite3.Connection, *, run_id: int, rank_name: str | None = None
) -> dict[str, list[dict]]:
    """Aggregate per-asset taxonomy labels across an entire run.

    Returns {rank: [{name, n}, ...]} where rank is "species" / "genus" /
    "family". Counts reflect unique assets (one row per (asset, position 0)
    prediction). Used by the UI to render pill counts that don't change
    with the current pagination slice.

    `rank_name` is the run's primary rank (e.g. "species") — we filter
    predictions to that rank so genus/family values come from the SAME
    predictions used by get_run_results, not from a different BioCLIP
    rank.
    """
    run = get_run(conn, run_id)
    if run is None:
        return {"species": [], "genus": [], "family": []}
    pred_rank = rank_name or run["rank"]

    rows = conn.execute(
        """
        SELECT p.species, p.genus, p.family, COUNT(*) AS n
        FROM search_results sr
        JOIN assets a ON a.asset_id = sr.asset_id
        JOIN predictions p
          ON p.asset_id = a.asset_id AND p.rank = ? AND p.position = 0
        WHERE sr.run_id = ?
        GROUP BY p.species, p.genus, p.family
        """,
        (pred_rank, run_id),
    ).fetchall()

    # Pivot the rows into per-rank buckets. A row contributes to all three
    # ranks (species/genus/family) — the same asset has all three labels.
    species: dict[str, int] = {}
    genus: dict[str, int] = {}
    family: dict[str, int] = {}
    for r in rows:
        if r["species"]:
            species[r["species"]] = species.get(r["species"], 0) + r["n"]
        if r["genus"]:
            genus[r["genus"]] = genus.get(r["genus"], 0) + r["n"]
        if r["family"]:
            family[r["family"]] = family.get(r["family"], 0) + r["n"]

    def sorted_dict(d: dict[str, int]) -> list[dict]:
        return [
            {"name": k, "n": v}
            for k, v in sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))
        ]

    return {
        "species": sorted_dict(species),
        "genus": sorted_dict(genus),
        "family": sorted_dict(family),
    }


# Plantae-kingdom scored expression. The correlated subquery returns at
# most one row per asset (PRIMARY KEY (asset_id, rank, taxon_name)),
# so it adds zero rows to the outer query. COALESCE catches the rare
# asset that has no Plantae score (verified: exactly 1 out of 19,304)
# and treats it as non_plant.
def _plantae_score_expr(asset_alias: str = "a") -> str:
    """SQL expression for the EFFECTIVE Plantae score of the given asset
    table alias (use `a` in the outer query, `a2` inside correlated
    subqueries that JOIN a different alias).

    The user's `plantae_override` wins over the model score: 1 forces
    plant (1.0, always green-tier / included), 0 forces non-plant (0.0,
    always excluded), NULL defers to the BioCLIP kingdom score. This is
    the single chokepoint every plant/non-plant filter and tier
    predicate goes through, so the override applies everywhere at once.
    """
    score = (
        f"COALESCE((SELECT ts.score FROM taxon_scores ts "
        f"WHERE ts.asset_id = {asset_alias}.asset_id AND ts.rank = 'kingdom' "
        f"AND ts.taxon_name = 'Plantae'), 0)"
    )
    return (
        f"CASE {asset_alias}.plantae_override "
        f"WHEN 1 THEN 1.0 WHEN 0 THEN 0.0 ELSE {score} END"
    )


_PLANTAE_SCORE = _plantae_score_expr("a")


def _asset_filter_sql(
    *,
    cluster_id: int | None = None,
    cluster_ids: list[int] | None = None,
    asset_ids: list[str] | None = None,
    species: str | None = None,
    genus: str | None = None,
    family: str | None = None,
    has_person: int | None = None,
    plantae: str | None = None,
    plantae_green: float = 0.60,
    plantae_yellow: float = 0.35,
    include_non_plants: bool = False,
    near_lat: float | None = None,
    near_lng: float | None = None,
    near_radius_m: float | None = 150.0,
) -> tuple[str, str, list, float | None]:
    """Build the JOIN / WHERE / params shared by /api/results and the map.

    Both surfaces must agree on what "matches the current filters" means,
    so the predicate lives in exactly one place. Returns
    `(joins, where_sql, params, near_radius)`; `near_radius` is the
    effective click-through radius (None when the near filter is off).
    """
    # Build the WHERE / JOIN clauses dynamically. The taxonomy filters
    # need an INNER JOIN on predictions (position=0); the cluster_id
    # filter is a plain WHERE on assets.
    joins = ""
    where = ["1=1"]
    params: list = []
    if cluster_id is not None:
        where.append("a.cluster_id = ?")
        params.append(cluster_id)
    if cluster_ids:
        # Multi-cluster filter (cluster super-groups — /api/results
        # cluster_group resolves to this list). Chunked OR'd IN clauses:
        # SQLITE_MAX_VARIABLE_NUMBER is 999 on older SQLite builds and
        # the Ungrouped bucket can carry hundreds of cluster ids.
        chunks = [
            cluster_ids[i : i + 500] for i in range(0, len(cluster_ids), 500)
        ]
        clause = " OR ".join(
            f"a.cluster_id IN ({','.join('?' for _ in c)})" for c in chunks
        )
        where.append(f"({clause})")
        params.extend(v for c in chunks for v in c)
    if asset_ids is not None:
        # Exact set — used by the map's place click-through, where a disk
        # around the centroid would also catch a neighbouring place's
        # photos. Chunked for the same SQLite variable limit as above;
        # an empty set legitimately means "nothing matches".
        if not asset_ids:
            where.append("0=1")
        else:
            chunks = [asset_ids[i : i + 500] for i in range(0, len(asset_ids), 500)]
            clause = " OR ".join(
                f"a.asset_id IN ({','.join('?' for _ in c)})" for c in chunks
            )
            where.append(f"({clause})")
            params.extend(v for c in chunks for v in c)
    if species is not None:
        joins += " JOIN predictions p_species ON p_species.asset_id = a.asset_id AND p_species.rank = 'species' AND p_species.position = 0"
        where.append("p_species.species = ?")
        params.append(species)
    if genus is not None:
        joins += " JOIN predictions p_genus ON p_genus.asset_id = a.asset_id AND p_genus.rank = 'species' AND p_genus.position = 0"
        where.append("p_genus.genus = ?")
        params.append(genus)
    if family is not None:
        joins += " JOIN predictions p_family ON p_family.asset_id = a.asset_id AND p_family.rank = 'species' AND p_family.position = 0"
        where.append("p_family.family = ?")
        params.append(family)
    if has_person is not None:
        # 0 or 1 — excludes unscanned (NULL) rows in both cases.
        where.append("a.has_person = ?")
        params.append(has_person)
    if plantae == "plant":
        where.append(f"{_PLANTAE_SCORE} >= ?")
        params.append(plantae_green)
    elif plantae == "uncertain":
        where.append(f"{_PLANTAE_SCORE} >= ? AND {_PLANTAE_SCORE} < ?")
        params.append(plantae_yellow)
        params.append(plantae_green)
    elif plantae == "non_plant":
        # Explicit selection always wins — even with include_non_plants
        # off, asking for non_plant returns non_plant rows.
        where.append(f"{_PLANTAE_SCORE} < ?")
        params.append(plantae_yellow)
    elif not include_non_plants:
        # No explicit plantae filter + include_non_plants is off → the
        # all-view scopes to plant photos (same yellow-floor boundary
        # as clusters.CLUSTER_PLANTAE_MIN). When the user does opt in
        # via include_non_plants=True, no Plantae WHERE is added and
        # the all-view returns every photo as before.
        where.append(f"{_PLANTAE_SCORE} >= ?")
        params.append(plantae_yellow)

    # Map click-through: "photos at this place". A SQL bounding box does the
    # cheap pruning; the exact haversine cut happens in Python after the
    # fetch (SQLite has no trig unless built with math functions). The box is
    # widened in longitude by 1/cos(lat) so it can never under-select at
    # high latitudes.
    near_radius = None
    if near_lat is not None and near_lng is not None:
        near_radius = max(1.0, float(near_radius_m or 150.0))
        dlat = near_radius / map_clusters.METERS_PER_DEGREE_LAT
        cos_lat = max(0.01, math.cos(math.radians(min(abs(near_lat) + 1.0, 89.0))))
        dlng = near_radius / (map_clusters.METERS_PER_DEGREE_LAT * cos_lat)
        # Effective location: a real Exif fix wins; a locally inferred
        # coordinate stands in otherwise, so a place's grid includes the
        # same photos the map marker counted.
        joins += " LEFT JOIN location_guesses lg ON lg.asset_id = a.asset_id"
        where.append(
            "COALESCE(a.latitude, lg.latitude) IS NOT NULL"
            " AND COALESCE(a.longitude, lg.longitude) IS NOT NULL"
            " AND COALESCE(a.latitude, lg.latitude) BETWEEN ? AND ?"
            " AND COALESCE(a.longitude, lg.longitude) BETWEEN ? AND ?"
        )
        params.extend([
            near_lat - dlat,
            near_lat + dlat,
            near_lng - dlng,
            near_lng + dlng,
        ])

    where_sql = " AND ".join(where)
    return joins, where_sql, params, near_radius


def get_all_results(
    conn: sqlite3.Connection, *,
    page: int = 0,
    page_size: int = 60,
    cluster_id: int | None = None,
    cluster_ids: list[int] | None = None,
    asset_ids: list[str] | None = None,
    species: str | None = None,
    genus: str | None = None,
    family: str | None = None,
    has_person: int | None = None,
    plantae: str | None = None,
    plantae_green: float = 0.60,
    plantae_yellow: float = 0.35,
    include_non_plants: bool = False,
    near_lat: float | None = None,
    near_lng: float | None = None,
    near_radius_m: float | None = 150.0,
) -> tuple[list[dict], int, int]:
    """Return (page_of_buckets, total_reps, total_assets).

    `total_assets` is the count of every file matching the filters
    (pre-dedup). `total_reps` is the count after collapsing near-dup
    siblings. The grid uses `total_assets` for the breadcrumb + pagination
    "total" so every photo is reflected, and `total_reps` for page-button
    count (pages of representative cards). The "all" tile in FilterCards
    reads `total_assets` so counts reconcile across cluster / genus / the
    photo grid.

    The base set is every asset in the DB. Previously this was restricted
    to assets with predictions, which silently dropped 4,830 non-plants
    (and 7 plants) from the grid even though they were counted on cluster
    cards. Species/genus/family filters still INNER JOIN predictions, so
    selecting a taxon still implies predictions.

    Sort order: each asset's `rank_position` from its MOST RECENT run
    (so the user sees photos in the order Immich last returned them),
    then cluster_id, then filename for ties / assets never in a run.

    Optional filters narrow both the page slice and the `total` count:
    - cluster_id: assets.cluster_id == cluster_id
    - cluster_ids: assets.cluster_id IN (set) — super-group filtering;
      ignored when empty
    - species/genus/family: predictions.position=0 (rank='species') has
      matching label. These are applied via JOIN so the filter is on the
      same prediction row used by the taxonomy pills.
    - has_person: 0 (no person) or 1 (has person). Plain WHERE clause on
      the indexed `assets.has_person` column. NULL rows (not yet
      scanned) are excluded by both 0 and 1 — correct UX: don't claim
      "no person" until you've actually checked.
    - plantae: "plant" (≥plantae_green), "uncertain" (≥plantae_yellow
      and <plantae_green), "non_plant" (<plantae_yellow). Cached on
      every asset via taxon_scores(rank='kingdom', taxon_name='Plantae').
      When the user explicitly picks a tier (anything other than None),
      the explicit filter wins regardless of `include_non_plants` —
      e.g. asking for `plantae="non_plant"` always returns non-plants.
    - include_non_plants: opt-in toggle for the unfiltered "all" view.
      When False (default), the all-view is scoped to plant assets
      (Plantae score ≥ plantae_yellow, i.e. the yellow-floor
      boundary). This is the project-wide "counts don't include
      non-plant photos" policy applied to the grid; see also
      `clusters.CLUSTER_PLANTAE_MIN` for the cluster-side enforcement.
      Set True to restore the legacy behavior of including every
      photo. Has no effect when `plantae` is given explicitly.
    """
    joins, where_sql, params, near_radius = _asset_filter_sql(
        cluster_id=cluster_id,
        cluster_ids=cluster_ids,
        asset_ids=asset_ids,
        species=species,
        genus=genus,
        family=family,
        has_person=has_person,
        plantae=plantae,
        plantae_green=plantae_green,
        plantae_yellow=plantae_yellow,
        include_non_plants=include_non_plants,
        near_lat=near_lat,
        near_lng=near_lng,
        near_radius_m=near_radius_m,
    )

    # Fetch ALL matching assets (no LIMIT/OFFSET) so we can apply
    # near-dup dedup BEFORE pagination. Pagination is done in Python
    # below on the deduped set. When the near filter is active the helper
    # joined location_guesses, so carry the inferred coordinates for the
    # exact haversine cut below.
    guess_cols = (
        ", lg.latitude AS guess_latitude, lg.longitude AS guess_longitude"
        if near_radius is not None else ""
    )
    all_filtered = conn.execute(
        f"""
        SELECT a.asset_id, a.original_file_name, a.original_url,
               a.thumbnail_url, a.cluster_id,
               a.first_seen_at,
               a.captured_at, a.latitude, a.longitude,
               a.has_person, a.plantae_override{guess_cols},
               CASE WHEN a.latitude IS NULL AND EXISTS (
                 SELECT 1 FROM location_guesses lgx
                 WHERE lgx.asset_id = a.asset_id
               ) THEN 1 ELSE 0 END AS location_guessed,
               (SELECT sr.rank_position
                  FROM search_results sr
                  WHERE sr.asset_id = a.asset_id
                  ORDER BY sr.run_id DESC
                  LIMIT 1) AS latest_rank
        FROM assets a {joins}
        WHERE {where_sql}
        ORDER BY latest_rank IS NULL ASC,
                 latest_rank ASC,
                 a.cluster_id ASC,
                 a.original_file_name ASC
        """,
        params,
    ).fetchall()

    if near_radius is not None:
        def _effective_coords(row):
            if row["latitude"] is not None and row["longitude"] is not None:
                return row["latitude"], row["longitude"]
            return row["guess_latitude"], row["guess_longitude"]

        all_filtered = [
            r for r in all_filtered
            if map_clusters.haversine_meters(
                near_lat, near_lng, *_effective_coords(r)
            ) <= near_radius
        ]

    if not all_filtered:
        return [], 0, 0

    # Near-dup dedup: pick ONE representative per group of cosine>=0.97
    # siblings within this filtered set. Hidden members are excluded
    # from total + the page slice. Group detection is scoped to the
    # filtered set so a photo filtered OUT by cluster_id/species doesn't
    # "hide" a representative that IS in the filter.
    near_dup_map = get_global_near_dup_groups(conn)
    rank_lookup = {r["asset_id"]: r["latest_rank"] for r in all_filtered}
    fn_lookup = {r["asset_id"]: r["original_file_name"] for r in all_filtered}
    filtered_ids = set(rank_lookup.keys())
    seen: set[str] = set()
    hidden: set[str] = set()
    for aid in filtered_ids:
        if aid in seen:
            continue
        siblings = near_dup_map.get(aid, [])
        if not siblings:
            seen.add(aid)
            continue
        group = {aid, *siblings} & filtered_ids
        seen.update(group)
        if len(group) < 2:
            continue  # no real group in the filter
        # Pick the lowest-rank member, tiebreak by filename. None ranks
        # sort last so a never-seen-by-Immich photo doesn't win ties.
        rep = min(group, key=lambda a: (
            rank_lookup[a] if rank_lookup[a] is not None else 1_000_000,
            fn_lookup[a],
        ))
        for m in group:
            if m != rep:
                hidden.add(m)

    # Apply dedup before pagination. Two totals: total_assets is the
    # raw file count (the user-facing "all" number), total_reps is the
    # number of representative cards we'll paginate through.
    deduped_rows = [r for r in all_filtered if r["asset_id"] not in hidden]
    total_assets = len(all_filtered)
    total_reps = len(deduped_rows)
    start = page * page_size
    end = start + page_size
    rows = deduped_rows[start:end]
    asset_ids = [r["asset_id"] for r in rows]
    placeholders = ",".join("?" for _ in asset_ids)

    # Fetch predictions for this page only (top-K per asset).
    pred_rows = conn.execute(
        f"""
        SELECT asset_id, position, species, common_name, score,
               kingdom, family, genus
        FROM predictions
        WHERE asset_id IN ({placeholders})
        ORDER BY asset_id ASC, position ASC
        """,
        asset_ids,
    ).fetchall()

    preds_by_asset: dict[str, list[dict]] = {}
    for p in pred_rows:
        preds_by_asset.setdefault(p["asset_id"], []).append({
            "position": p["position"],
            "species": p["species"],
            "common_name": p["common_name"],
            "score": p["score"],
            "kingdom": p["kingdom"],
            "family": p["family"],
            "genus": p["genus"],
        })

    # Kingdom-rank taxon scores (Plantae / Fungi) for the page's assets.
    score_rows = conn.execute(
        f"""
        SELECT asset_id, taxon_name, score
        FROM taxon_scores
        WHERE rank = 'kingdom' AND asset_id IN ({placeholders})
        """,
        asset_ids,
    ).fetchall()
    taxon_by_asset: dict[str, dict[str, float]] = {}
    for s in score_rows:
        taxon_by_asset.setdefault(s["asset_id"], {})[s["taxon_name"]] = float(s["score"])
    # Apply the user's plantae_override to the page's score map too, so
    # the card tier dots match the SQL filter (which uses the same
    # override-aware effective score).
    for r in rows:
        if r["plantae_override"] is not None:
            taxon_by_asset.setdefault(r["asset_id"], {})["Plantae"] = (
                1.0 if r["plantae_override"] == 1 else 0.0
            )

    # Build sibling meta for every asset that passed the SQL filter
    # (so we can populate near_dups with hidden siblings too).
    sib_meta: dict[str, tuple[str, str]] = {}
    for r in all_filtered:
        sib_meta[r["asset_id"]] = (r["original_file_name"], r["thumbnail_url"])

    buckets: list[dict] = []
    for r in rows:  # page slice = representatives only
        aid = r["asset_id"]
        siblings = near_dup_map.get(aid, [])
        near_dups = []
        for sib in siblings:
            # Only show siblings that passed the SQL filter AND were
            # dedup-hidden. Siblings filtered out by cluster/species
            # are skipped (they're not in sib_meta anyway).
            if sib in hidden and sib in sib_meta:
                fn, thumb = sib_meta[sib]
                near_dups.append({
                    "asset_id": sib,
                    "original_file_name": fn,
                    "thumbnail_url": thumb,
                })
        buckets.append({
            "asset_id": aid,
            "rank": r["latest_rank"],  # Immich rank from most recent run
            "original_file_name": r["original_file_name"],
            "original_url": r["original_url"],
            "thumbnail_url": r["thumbnail_url"],
            "cluster_id": r["cluster_id"],
            # first_seen_at is the wall-clock time we first inserted the
            # asset row (set by `DEFAULT (datetime('now'))` and never
            # overwritten by upsert). Drives the "added ↓" sort on the
            # grid so users can see what was recently ingested.
            "first_seen_at": r["first_seen_at"],
            "captured_at": r["captured_at"],
            "latitude": r["latitude"],
            "longitude": r["longitude"],
            # 1 when the plotted position is a local inference from
            # location_guesses, 0 when it came from EXIF/Immich. Per-photo
            # provenance; the map deliberately does NOT colour clusters by
            # this because a place is a mix of individual photos.
            "location_guessed": r["location_guessed"],
            # has_person: 0/1/NULL — drives the "has person" filter
            # chip. NULL means the person stage hasn't scanned this
            # asset yet, so it appears in no filter and is hidden by
            # both has_person=0 and has_person=1.
            "has_person": r["has_person"],
            "top_predictions": preds_by_asset.get(aid, []),
            "taxon_scores": taxon_by_asset.get(aid, {}),
            # Slim attribution for the grid: whole-image seed only.
            # The grid payload doesn't join YOLO detections (the
            # bbox-bioclip query is expensive), so the grid card can't
            # show a YOLO source chip — it just falls back to the
            # whole-image top-K. The asset-detail endpoint carries the
            # full version with YOLO fallback.
            "plant_attribution": compute_plant_attribution(
                taxon_scores=taxon_by_asset.get(aid, {}),
                top_predictions=preds_by_asset.get(aid, []),
                detections=None,
            ),
            "near_dups": near_dups,
        })

    # Attach cached KNN results (if any) so the UI can render the KNN
    # block without a separate fetch. Auto-detects (version, k).
    enrich_with_knn(conn, buckets)

    return buckets, total_reps, total_assets


def get_geo_assets(
    conn: sqlite3.Connection, *,
    cluster_id: int | None = None,
    cluster_ids: list[int] | None = None,
    species: str | None = None,
    genus: str | None = None,
    family: str | None = None,
    has_person: int | None = None,
    plantae: str | None = None,
    plantae_green: float = 0.60,
    plantae_yellow: float = 0.35,
    include_non_plants: bool = False,
    guessed: str = "include",
) -> list[dict]:
    """Lightweight filtered asset coordinates for the map view.

    Same predicates as `get_all_results` (via `_asset_filter_sql`), but only
    the columns location clustering needs. Deliberately does NOT run
    near-dup dedup: a marker's "N photos" must match the grid's
    `pagination.total` after a click-through, and the grid's total counts
    every file, not one representative per duplicate group. Skipping the
    prediction/taxon joins and the embedding-based dedup also keeps the
    first map request cheap (~50 ms vs seconds).

    `guessed` controls locally inferred coordinates (location_guesses):
      include — real Exif fix wins, otherwise the guess (default)
      exclude — real coordinates only
      only    — guessed coordinates only (review mode)
    Each returned row carries `guessed` (1/0) so the map can style the
    marker and report how many of its photos are inferred.

    Rows without any coordinates are returned with NULL latitude/longitude;
    the caller counts them as "unlocated" so the UI can say how many photos
    cannot be plotted.
    """
    joins, where_sql, params, _near_radius = _asset_filter_sql(
        cluster_id=cluster_id,
        cluster_ids=cluster_ids,
        species=species,
        genus=genus,
        family=family,
        has_person=has_person,
        plantae=plantae,
        plantae_green=plantae_green,
        plantae_yellow=plantae_yellow,
        include_non_plants=include_non_plants,
    )
    if guessed not in ("include", "exclude", "only"):
        guessed = "include"
    if guessed == "exclude":
        join = ""
        extra = ""
        columns = (
            "a.latitude AS latitude, a.longitude AS longitude,"
            " 0 AS guessed"
        )
    else:
        join = " LEFT JOIN location_guesses lg ON lg.asset_id = a.asset_id"
        if guessed == "only":
            extra = " AND lg.asset_id IS NOT NULL"
            columns = (
                "lg.latitude AS latitude, lg.longitude AS longitude,"
                " 1 AS guessed"
            )
        else:
            extra = ""
            columns = (
                "COALESCE(a.latitude, lg.latitude) AS latitude,"
                " COALESCE(a.longitude, lg.longitude) AS longitude,"
                " CASE WHEN a.latitude IS NULL AND lg.asset_id IS NOT NULL"
                " THEN 1 ELSE 0 END AS guessed"
            )
    rows = conn.execute(
        f"""
        SELECT a.asset_id, {columns}, a.captured_at
        FROM assets a {joins}{join}
        WHERE {where_sql}{extra}
        """,
        params,
    ).fetchall()
    return [dict(row) for row in rows]


def get_assets_for_location_guess(conn: sqlite3.Connection) -> list[dict]:
    """All assets with the columns the guesser needs.

    Deliberately raw `assets.*` coordinates — the guesser must only look at
    real Exif fixes as anchors, never at previous guesses (otherwise a second
    run would chain guesses and drift).
    """
    rows = conn.execute(
        "SELECT asset_id, captured_at, latitude, longitude FROM assets"
    ).fetchall()
    return [dict(row) for row in rows]


def replace_location_guesses(
    conn: sqlite3.Connection, guesses: list[dict]
) -> int:
    """Replace the whole guess set atomically.

    Recompute-then-swap rather than incremental updates: the partition
    depends on the full timeline, so a partial update can leave stale
    neighbours. DELETE + INSERT runs in the caller's transaction.
    """
    conn.execute("DELETE FROM location_guesses")
    conn.executemany(
        """
        INSERT INTO location_guesses (
          asset_id, latitude, longitude, method, confidence,
          prev_asset_id, next_asset_id, prev_gap_seconds, next_gap_seconds,
          span_meters
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                g["asset_id"],
                g["latitude"],
                g["longitude"],
                g.get("method", "interpolate"),
                g["confidence"],
                g.get("prev_asset_id"),
                g.get("next_asset_id"),
                g.get("prev_gap_seconds"),
                g.get("next_gap_seconds"),
                g.get("span_meters"),
            )
            for g in guesses
        ],
    )
    return len(guesses)


def clear_location_guesses(conn: sqlite3.Connection) -> int:
    cur = conn.execute("DELETE FROM location_guesses")
    return cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0


def get_location_guess_stats(
    conn: sqlite3.Connection, *, plantae_yellow: float = 0.35
) -> dict:
    """Counts for the map panel. Shadowed guesses don't count.

    A guess is only effective while `assets.latitude` is still NULL; if a
    later Immich/EXIF sync supplied the real fix, COALESCE prefers it and
    the guess is inert.
    """
    row = conn.execute(
        f"""
        SELECT COUNT(*) AS total,
               COALESCE(SUM(CASE WHEN g.confidence = 'high' THEN 1 ELSE 0 END), 0) AS high,
               COALESCE(SUM(CASE WHEN g.confidence = 'medium' THEN 1 ELSE 0 END), 0) AS medium,
               MAX(g.applied_at) AS last_applied,
               COALESCE(SUM(CASE WHEN {_PLANTAE_SCORE} >= ? THEN 1 ELSE 0 END), 0) AS plants
        FROM location_guesses g
        JOIN assets a ON a.asset_id = g.asset_id
        WHERE a.latitude IS NULL
        """,
        (plantae_yellow,),
    ).fetchone()
    return {
        "total": int(row["total"] or 0),
        "high": int(row["high"] or 0),
        "medium": int(row["medium"] or 0),
        "plants": int(row["plants"] or 0),
        "last_applied": row["last_applied"],
    }


def get_global_taxonomy_summary(
    conn: sqlite3.Connection,
    *,
    plantae: str | None = None,
    plantae_green: float = 0.60,
    plantae_yellow: float = 0.35,
) -> dict[str, list[dict]]:
    """Aggregate species/genus/family counts across assets matching the
    given `plantae` tier (or all assets if None). Database-wide — does
    NOT depend on any run. Used by the filter cards in the global view
    so counts match the photos in the grid. Also picks a representative
    asset per (rank, name) using the same heuristic as cluster_summary
    (highest top-1 score, filename tie-break) so the cards have a
    thumbnail. Also tracks the most recent captured_at per (rank, name)
    so the FilterCards UI can sort by "latest" — taxa with recent photos
    bubble to the top.

    Counts include `p.rank = 'species'` (all present rows are species
    today — defensive against future ranks). The plantae tier is
    applied via a correlated subquery on `taxon_scores`. Non-plants
    have few/no predictions, so non-plant taxonomy cards are sparse —
    correct.
    """
    # Build the tier predicate. The query aliases `a` for assets.
    tier = _plantae_score_expr("a")
    params: list = []
    if plantae == "plant":
        tier_pred = f"{tier} >= ?"
        tier_params = [plantae_green]
    elif plantae == "uncertain":
        tier_pred = f"{tier} >= ? AND {tier} < ?"
        tier_params = [plantae_yellow, plantae_green]
    elif plantae == "non_plant":
        tier_pred = f"{tier} < ?"
        tier_params = [plantae_yellow]
    else:
        tier_pred = "1=1"
        tier_params = []
    params.extend(tier_params)

    rows = conn.execute(
        f"""
        SELECT p.species, p.genus, p.family, COUNT(*) AS n,
               MAX(a.captured_at) AS latest_captured_at
        FROM predictions p
        JOIN assets a ON a.asset_id = p.asset_id
        WHERE p.rank = 'species' AND p.position = 0 AND {tier_pred}
        GROUP BY p.species, p.genus, p.family
        """,
        params,
    ).fetchall()

    species: dict[str, dict] = {}
    genus: dict[str, dict] = {}
    family: dict[str, dict] = {}
    for r in rows:
        if r["species"]:
            species[r["species"]] = {"n": (species.get(r["species"]) or {"n": 0})["n"] + r["n"],
                                     "latest": _max_iso(species.get(r["species"], {}).get("latest"), r["latest_captured_at"])}
        if r["genus"]:
            genus[r["genus"]] = {"n": (genus.get(r["genus"]) or {"n": 0})["n"] + r["n"],
                                 "latest": _max_iso(genus.get(r["genus"], {}).get("latest"), r["latest_captured_at"])}
        if r["family"]:
            family[r["family"]] = {"n": (family.get(r["family"]) or {"n": 0})["n"] + r["n"],
                                   "latest": _max_iso(family.get(r["family"], {}).get("latest"), r["latest_captured_at"])}

    # Per (rank, name): the asset with the best (person-free first, then
    # score DESC, filename ASC) top-1 prediction — used as the card
    # thumbnail. Same people-demotion rule as cluster_summary.
    sample_rows = conn.execute(
        f"""
        SELECT p.species, p.genus, p.family,
               p.asset_id, p.score,
               a.original_file_name, a.thumbnail_url, a.has_person
        FROM predictions p
        JOIN assets a ON a.asset_id = p.asset_id
        WHERE p.rank = 'species' AND p.position = 0 AND {tier_pred}
        """,
        params,
    ).fetchall()

    # best[rank][name] = sort key (has_person, -score, filename) plus
    # payload (asset_id, thumbnail_url). Minimum key wins: person-free
    # (0/NULL) before people (1), then highest score, filename ASC for
    # stability — same rule as cluster_summary's SQL ORDER BY.
    best: dict[str, dict[str, tuple]] = {"species": {}, "genus": {}, "family": {}}
    for r in sample_rows:
        entry = (1 if r["has_person"] == 1 else 0,
                 -(r["score"] or 0.0), r["original_file_name"] or "",
                 r["asset_id"], r["thumbnail_url"])
        for rank, col in (("species", "species"), ("genus", "genus"), ("family", "family")):
            name = r[col]
            if not name:
                continue
            prev = best[rank].get(name)
            if prev is None or entry < prev:
                best[rank][name] = entry

    _EMPTY = (None, None, None, None, None)

    def to_list(d: dict[str, dict], rank: str) -> list[dict]:
        return [
            {
                "name": k,
                "n": v["n"],
                "latest_captured_at": v["latest"],
                "sample_asset_id": (best[rank].get(k) or _EMPTY)[3],
                "sample_thumbnail_url": (best[rank].get(k) or _EMPTY)[4],
                "sample_original_file_name": (best[rank].get(k) or _EMPTY)[2],
            }
            for k, v in sorted(d.items(), key=lambda kv: (-kv[1]["n"], kv[0]))
        ]

    return {
        "species": to_list(species, "species"),
        "genus": to_list(genus, "genus"),
        "family": to_list(family, "family"),
    }


def _max_iso(a: str | None, b: str | None) -> str | None:
    """Return the lexicographically larger of two ISO 8601 strings
    (chronologically larger for UTC timestamps), or the non-None one if
    the other is None. Used to compute MAX(captured_at) across groups
    where SQLite's MAX skips NULLs but we also want to preserve the
    NULL-vs-non-NULL distinction."""
    if a is None:
        return b
    if b is None:
        return a
    return a if a > b else b


# ---------- bbox_clusters (plant-box clustering) -------------------------


def set_bbox_clusters(
    conn: sqlite3.Connection,
    det_to_cluster: dict[int, int],
    *,
    photo_to_cluster: dict[str, int] | None = None,
) -> None:
    """Replace the unified box+photo clustering assignment atomically."""
    conn.execute("DELETE FROM bbox_clusters")
    conn.execute("DELETE FROM bbox_cluster_photos")
    if det_to_cluster:
        conn.executemany(
            "INSERT INTO bbox_clusters (detection_id, cluster_id) VALUES (?, ?)",
            [(int(did), int(cid)) for did, cid in det_to_cluster.items()],
        )
    if photo_to_cluster:
        conn.executemany(
            "INSERT INTO bbox_cluster_photos (asset_id, cluster_id) VALUES (?, ?)",
            [(str(aid), int(cid)) for aid, cid in photo_to_cluster.items()],
        )


def save_bbox_clusterer_state(
    conn: sqlite3.Connection,
    *,
    n_boxes_at_fit: int,
    n_clusters: int,
    n_noise: int,
    min_cluster_size: int,
    min_samples: int,
    min_score: float,
    min_area: float,
    model_version: str | None = None,
) -> None:
    conn.execute(
        """
        INSERT INTO bbox_clusterer_state (
          id, n_boxes_at_fit, n_clusters, n_noise,
          min_cluster_size, min_samples, min_score, min_area,
          model_version, fitted_at
        )
        VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
        ON CONFLICT(id) DO UPDATE SET
          n_boxes_at_fit   = excluded.n_boxes_at_fit,
          n_clusters       = excluded.n_clusters,
          n_noise          = excluded.n_noise,
          min_cluster_size = excluded.min_cluster_size,
          min_samples      = excluded.min_samples,
          min_score        = excluded.min_score,
          min_area         = excluded.min_area,
          model_version    = excluded.model_version,
          fitted_at        = datetime('now')
        """,
        (
            int(n_boxes_at_fit),
            int(n_clusters),
            int(n_noise),
            int(min_cluster_size),
            int(min_samples),
            float(min_score),
            float(min_area),
            model_version,
        ),
    )


def get_bbox_clusterer_state(conn: sqlite3.Connection) -> dict | None:
    row = conn.execute(
        """
        SELECT n_boxes_at_fit, n_clusters, n_noise,
               min_cluster_size, min_samples, min_score, min_area,
               model_version, fitted_at
        FROM bbox_clusterer_state
        WHERE id = 1
        """
    ).fetchone()
    return dict(row) if row is not None else None


def invalidate_bbox_cluster_names(conn: sqlite3.Connection) -> None:
    conn.execute("DELETE FROM bbox_cluster_names")


def compute_bbox_cluster_names(conn: sqlite3.Connection) -> dict[int, dict]:
    """Aggregate top-1 species/genus predictions per unified cluster
    (bbox_predictions for box members + predictions for fallback photo members)
    using the same 4-rule naming heuristic as compute_cluster_names()."""
    rows = conn.execute(
        """
        SELECT bc.cluster_id AS cid, d.asset_id,
               p.species, p.common_name, p.genus
        FROM bbox_clusters bc
        JOIN detections d ON d.id = bc.detection_id
        LEFT JOIN bbox_predictions p
          ON p.detection_id = bc.detection_id
         AND p.rank = 'species' AND p.position = 0
        UNION ALL
        SELECT bp.cluster_id AS cid, bp.asset_id,
               p.species, p.common_name, p.genus
        FROM bbox_cluster_photos bp
        LEFT JOIN predictions p
          ON p.asset_id = bp.asset_id
         AND p.rank = 'species' AND p.position = 0
        """
    ).fetchall()

    by_cluster: dict[int, list] = {}
    for r in rows:
        by_cluster.setdefault(int(r["cid"]), []).append(r)

    out: dict[int, dict] = {}
    for cid, items in by_cluster.items():
        total = len(items)
        if total == 0:
            continue
        assets_set: set[str] = set()
        species: dict[str, dict] = {}
        genus: dict[str, int] = {}
        pred_total = 0
        for r in items:
            assets_set.add(str(r["asset_id"]))
            sp = r["species"]
            ge = r["genus"]
            if sp or ge:
                pred_total += 1
            if sp:
                entry = species.setdefault(
                    sp, {"species": sp, "common_name": r["common_name"] or "", "count": 0}
                )
                entry["count"] += 1
            if ge:
                genus[ge] = genus.get(ge, 0) + 1

        denom = pred_total or total
        sp_sorted = sorted(species.values(), key=lambda d: -d["count"])
        ge_sorted = sorted(genus.items(), key=lambda kv: -kv[1])

        g1, g1_n = ge_sorted[0] if ge_sorted else ("", 0)
        g2, g2_n = ge_sorted[1] if len(ge_sorted) >= 2 else ("", 0)
        g3, g3_n = ge_sorted[2] if len(ge_sorted) >= 3 else ("", 0)

        g1_share = g1_n / denom
        g2_share = g2_n / denom
        g3_share = g3_n / denom

        top_sp = sp_sorted[0] if sp_sorted else None
        sp_share = (top_sp["count"] / denom) if top_sp else 0.0

        if g2_share >= 0.25 and g3_share >= 0.20:
            name = f"{g1}, {g2} & {g3}"
        elif g2_share >= 0.25:
            name = f"{g1} & {g2}"
        elif g1_share < 0.50:
            name = "Mixed"
        elif sp_share >= 0.65 and top_sp:
            cn = top_sp["common_name"]
            name = cn if cn else top_sp["species"]
        else:
            name = g1 or f"Box cluster #{cid}"

        out[cid] = {
            "name": name,
            "n_boxes": total,
            "n_assets": len(assets_set),
            "top_species": sp_sorted[:3],
            "top_genus": [{"genus": g, "count": c} for g, c in ge_sorted[:3]],
        }
    return out


def save_bbox_cluster_names(conn: sqlite3.Connection, names: dict[int, dict]) -> None:
    import json as _json

    conn.execute("DELETE FROM bbox_cluster_names")
    if names:
        conn.executemany(
            """
            INSERT INTO bbox_cluster_names
              (cluster_id, name, n_boxes, n_assets, top_species_json, top_genus_json, computed_at)
            VALUES (?, ?, ?, ?, ?, ?, datetime('now'))
            """,
            [
                (
                    int(cid),
                    str(info["name"]),
                    int(info["n_boxes"]),
                    int(info["n_assets"]),
                    _json.dumps(info.get("top_species") or []),
                    _json.dumps(info.get("top_genus") or []),
                )
                for cid, info in names.items()
            ],
        )


def ensure_bbox_cluster_names(conn: sqlite3.Connection) -> dict[int, dict]:
    import json as _json

    rows = conn.execute(
        """
        SELECT cluster_id, name, n_boxes, n_assets, top_species_json, top_genus_json
        FROM bbox_cluster_names
        """
    ).fetchall()
    if rows:
        out: dict[int, dict] = {}
        for r in rows:
            out[int(r["cluster_id"])] = {
                "name": r["name"],
                "n_boxes": int(r["n_boxes"]),
                "n_assets": int(r["n_assets"]),
                "top_species": _json.loads(r["top_species_json"] or "[]"),
                "top_genus": _json.loads(r["top_genus_json"] or "[]"),
            }
        return out
    names = compute_bbox_cluster_names(conn)
    if names:
        save_bbox_cluster_names(conn, names)
    return names


def _unclustered_params(conn: sqlite3.Connection) -> dict:
    """Eligibility thresholds for the virtual "Unclustered" bucket — the
    same ones (and the same embedding space) the refit applies, so the
    bucket is exactly the eligible photos the refit left out. Lazy
    import: clusters imports storage."""
    import clusters

    return {
        "model_version": bbox_cluster_model_version(conn),
        "min_score": clusters.BBOX_CLUSTER_MIN_SCORE,
        "min_area": clusters.BBOX_CLUSTER_MIN_AREA,
        "plantae_min": clusters.CLUSTER_PLANTAE_MIN,
    }


def dominant_bbox_model_version(conn: sqlite3.Connection) -> str | None:
    """The bbox_embeddings model_version with the most rows (None if the
    table is empty). The default space a box-cluster refit fits on."""
    row = conn.execute(
        """
        SELECT model_version, COUNT(*) AS n
        FROM bbox_embeddings
        GROUP BY model_version
        ORDER BY n DESC
        LIMIT 1
        """
    ).fetchone()
    return str(row["model_version"]) if row is not None else None


def bbox_cluster_model_version(conn: sqlite3.Connection) -> str | None:
    """model_version the current box clusters were fit on. Fits from
    before the column existed fall back to the dominant version, which is
    what the refit picked then."""
    row = conn.execute(
        "SELECT model_version FROM bbox_clusterer_state WHERE id = 1"
    ).fetchone()
    if row is not None and row["model_version"]:
        return str(row["model_version"])
    return dominant_bbox_model_version(conn)


def bbox_cluster_summary(conn: sqlite3.Connection) -> dict:
    """Summary list of all unified box+photo clusters + corpus-level stats.

    Picks the cleanest representative thumbnail per cluster (preferring a
    high-confidence non-person box crop; falling back to a whole-photo
    thumbnail for photo-only clusters). Also tracks `n_new_assets` — how
    many distinct photos had `assets.cluster_id IS NULL`.
    """
    box_rows = conn.execute(
        """
        SELECT bc.cluster_id, bc.detection_id, d.asset_id, d.label,
               d.score AS det_score, (d.w * d.h) AS area,
               a.captured_at, a.cluster_id AS whole_cluster_id,
               COALESCE(a.has_person, 0) AS has_person,
               COALESCE(p.score, 0.0) AS sp_score
        FROM bbox_clusters bc
        JOIN detections d ON d.id = bc.detection_id
        JOIN assets a ON a.asset_id = d.asset_id
        LEFT JOIN bbox_predictions p
          ON p.detection_id = bc.detection_id
         AND p.rank = 'species' AND p.position = 0
        """
    ).fetchall()

    photo_rows = conn.execute(
        """
        SELECT bp.cluster_id, bp.asset_id,
               a.captured_at, a.cluster_id AS whole_cluster_id,
               COALESCE(a.has_person, 0) AS has_person,
               COALESCE(p.score, 0.0) AS sp_score
        FROM bbox_cluster_photos bp
        JOIN assets a ON a.asset_id = bp.asset_id
        LEFT JOIN predictions p
          ON p.asset_id = bp.asset_id
         AND p.rank = 'species' AND p.position = 0
        """
    ).fetchall()

    names = ensure_bbox_cluster_names(conn)
    state = get_bbox_clusterer_state(conn)

    if not box_rows and not photo_rows:
        return {
            "clusters": [],
            "stats": {
                "n_clusters": 0,
                "n_boxes": 0,
                "n_photo_fallbacks": 0,
                "n_assets": 0,
                "n_new_assets": 0,
                "n_noise": state["n_noise"] if state else 0,
                "n_boxes_at_fit": state["n_boxes_at_fit"] if state else 0,
                "fitted_at": state["fitted_at"] if state else None,
            },
        }

    clusters_agg: dict[int, dict] = {}
    all_assets: set[str] = set()
    all_new_assets: set[str] = set()

    def _ensure_agg(cid: int) -> dict:
        agg = clusters_agg.get(cid)
        if agg is None:
            agg = {
                "cluster_id": cid,
                "n_boxes": 0,
                "n_photo_fallbacks": 0,
                "assets": set(),
                "new_assets": set(),
                "latest_captured_at": None,
                "best_key": None,
                "sample_detection_id": None,
                "sample_asset_id": "",
                "sample_thumb_url": "",
                "sample_label": "",
            }
            clusters_agg[cid] = agg
        return agg

    for r in box_rows:
        cid = int(r["cluster_id"])
        aid = str(r["asset_id"])
        did = int(r["detection_id"])
        is_new = r["whole_cluster_id"] is None
        all_assets.add(aid)
        if is_new:
            all_new_assets.add(aid)

        agg = _ensure_agg(cid)
        agg["n_boxes"] += 1
        agg["assets"].add(aid)
        if is_new:
            agg["new_assets"].add(aid)
        agg["latest_captured_at"] = _max_iso(agg["latest_captured_at"], r["captured_at"])

        # Sharpness counts: a tiny crop is a blurry cover however sure the ID.
        quality = (
            float(r["sp_score"] or 0.0) * float(r["det_score"] or 0.0)
            * min(1.0, float(r["area"] or 0.0) / 0.15) ** 0.5
        )
        area_bonus = min(float(r["area"] or 0.0), 0.5)
        # Prefer box crops (is_box=1) over fallback photos for cluster cover.
        cand_key = (1, 0 if r["has_person"] else 1, round(quality, 4), round(area_bonus, 4), -did)
        if agg["best_key"] is None or cand_key > agg["best_key"]:
            agg["best_key"] = cand_key
            agg["sample_detection_id"] = did
            agg["sample_asset_id"] = aid
            agg["sample_thumb_url"] = f"/api/bbox/{did}/thumb"
            agg["sample_label"] = r["label"]

    for r in photo_rows:
        cid = int(r["cluster_id"])
        aid = str(r["asset_id"])
        is_new = r["whole_cluster_id"] is None
        all_assets.add(aid)
        if is_new:
            all_new_assets.add(aid)

        agg = _ensure_agg(cid)
        agg["n_photo_fallbacks"] += 1
        agg["assets"].add(aid)
        if is_new:
            agg["new_assets"].add(aid)
        agg["latest_captured_at"] = _max_iso(agg["latest_captured_at"], r["captured_at"])

        quality = float(r["sp_score"] or 0.0)
        cand_key = (0, 0 if r["has_person"] else 1, round(quality, 4), 0.0, 0)
        if agg["best_key"] is None or cand_key > agg["best_key"]:
            agg["best_key"] = cand_key
            agg["sample_detection_id"] = None
            agg["sample_asset_id"] = aid
            agg["sample_thumb_url"] = f"/thumb/{aid}?size=thumbnail"
            agg["sample_label"] = "photo"

    out_clusters: list[dict] = []
    for cid, agg in clusters_agg.items():
        info = names.get(cid, {})
        out_clusters.append(
            {
                "cluster_id": cid,
                "name": info.get("name") or f"Cluster #{cid}",
                "n_boxes": agg["n_boxes"],
                "n_photo_fallbacks": agg["n_photo_fallbacks"],
                "n_assets": len(agg["assets"]),
                "n_new_assets": len(agg["new_assets"]),
                "latest_captured_at": agg["latest_captured_at"],
                "sample_detection_id": agg["sample_detection_id"],
                "sample_asset_id": agg["sample_asset_id"],
                "sample_thumb_url": agg["sample_thumb_url"],
                "sample_label": agg["sample_label"],
                "top_species": (info.get("top_species") or [])[:2],
                "top_genus": (info.get("top_genus") or [])[:2],
            }
        )

    out_clusters.sort(key=lambda c: (-c["n_assets"], -c["n_boxes"], c["cluster_id"]))

    # Compute unclustered eligible plant photos count + sample so the UI can
    # surface a 1-click "Unclustered" bucket (cluster_id = -1).
    uncl_row = conn.execute(
        """
        WITH clustered AS (
          SELECT DISTINCT d.asset_id FROM bbox_clusters bc JOIN detections d ON d.id = bc.detection_id
          UNION
          SELECT asset_id FROM bbox_cluster_photos
        ),
        uncl_boxes AS (
          SELECT d.id AS detection_id, d.asset_id, d.score AS det_score,
                 COALESCE(p.score, 0.0) AS sp_score, a.captured_at
          FROM bbox_embeddings b
          JOIN detections d ON d.id = b.detection_id
          JOIN assets a ON a.asset_id = d.asset_id
          JOIN bbox_predictions p ON p.detection_id = b.detection_id AND p.rank='species' AND p.position=0
          WHERE p.kingdom='Plantae' AND d.score >= :min_score AND (d.w * d.h) >= :min_area
            AND b.model_version = :model_version
            AND d.asset_id NOT IN (SELECT asset_id FROM clustered)
        ),
        uncl_whole AS (
          SELECT t.asset_id, a.captured_at
          FROM taxon_scores t
          JOIN assets a ON a.asset_id = t.asset_id
          LEFT JOIN predictions p ON p.asset_id = t.asset_id AND p.rank='species' AND p.position=0
          WHERE t.rank='kingdom' AND t.taxon_name='Plantae' AND t.score >= :plantae_min
            AND (p.kingdom IS NULL OR p.kingdom = '' OR p.kingdom = 'Plantae')
            AND t.asset_id NOT IN (SELECT asset_id FROM clustered)
        ),
        uncl_all AS (
          SELECT asset_id, captured_at FROM uncl_boxes
          UNION
          SELECT asset_id, captured_at FROM uncl_whole
        )
        SELECT COUNT(DISTINCT asset_id) AS n_assets,
               MAX(captured_at) AS latest_captured_at,
               (SELECT detection_id FROM uncl_boxes ORDER BY sp_score * det_score DESC LIMIT 1) AS sample_did,
               (SELECT asset_id FROM uncl_all ORDER BY captured_at DESC LIMIT 1) AS sample_aid
        FROM uncl_all
        """,
        _unclustered_params(conn),
    ).fetchone()
    n_uncl = int(uncl_row["n_assets"]) if uncl_row and uncl_row["n_assets"] else 0
    unclustered = None
    if n_uncl > 0:
        sdid = uncl_row["sample_did"]
        said = uncl_row["sample_aid"]
        unclustered = {
            "cluster_id": -1,
            "name": "Unclustered",
            "n_boxes": 0,
            "n_photo_fallbacks": 0,
            "n_assets": n_uncl,
            "n_new_assets": 0,
            "latest_captured_at": uncl_row["latest_captured_at"],
            "sample_detection_id": int(sdid) if sdid is not None else None,
            "sample_asset_id": str(said) if said else "",
            "sample_thumb_url": (
                f"/api/bbox/{int(sdid)}/thumb"
                if sdid is not None
                else (f"/thumb/{said}?size=thumbnail" if said else "")
            ),
            "sample_label": "unclustered",
            "top_species": [],
            "top_genus": [],
        }

    return {
        "clusters": out_clusters,
        "unclustered": unclustered,
        "stats": {
            "n_clusters": len(out_clusters),
            "n_boxes": len(box_rows),
            "n_photo_fallbacks": len(photo_rows),
            "n_assets": len(all_assets),
            "n_unclustered_assets": n_uncl,
            "n_new_assets": len(all_new_assets),
            "n_noise": state["n_noise"] if state else 0,
            "n_boxes_at_fit": state["n_boxes_at_fit"] if state else (len(box_rows) + len(photo_rows)),
            "fitted_at": state["fitted_at"] if state else None,
        },
    }


def _decile_label(v: float | None) -> str | None:
    if v is None:
        return None
    return f"{min(90, int(max(0.0, float(v)) * 10) * 10)}%"


def scroll_index(rows: list[dict], sort: str) -> dict:
    """Where each label starts in an already-sorted list, for the grid's
    scroll bar: consecutive rows sharing a label collapse into one bucket.

    kind 'month' labels are "YYYY-MM" (None = no date, always last);
    kind 'pct' labels are score deciles ("90%" = 0.90-1.00). Sorts with no
    meaningful label (Immich rank, crop area) return kind 'position' and
    no buckets — the bar then shows positions only.
    """
    def plantae(r: dict) -> float | None:
        return (r.get("taxon_scores") or {}).get("Plantae")

    def top1(r: dict) -> float | None:
        preds = r.get("top_predictions") or []
        return preds[0].get("score") if preds else None

    month_keys = {
        "time": lambda r: (r.get("captured_at") or "")[:7] or None,
        "added": lambda r: (r.get("first_seen_at") or "")[:7] or None,
    }
    pct_keys = {
        "plantae": lambda r: _decile_label(plantae(r)),
        # Photo grid rows carry top_predictions; box-cluster items carry
        # species_score / yolo_score directly.
        "score": lambda r: _decile_label(r["species_score"] if "species_score" in r else top1(r)),
        "yolo": lambda r: _decile_label(r.get("yolo_score")),
    }
    if sort in month_keys:
        kind, key = "month", month_keys[sort]
    elif sort in pct_keys:
        kind, key = "pct", pct_keys[sort]
    else:
        return {"kind": "position", "n": len(rows), "buckets": []}
    buckets: list[dict] = []
    for i, r in enumerate(rows):
        label = key(r)
        if buckets and buckets[-1]["label"] == label:
            buckets[-1]["count"] += 1
        else:
            buckets.append({"label": label, "start": i, "count": 1})
    return {"kind": kind, "n": len(rows), "buckets": buckets}


def get_bbox_cluster_items(
    conn: sqlite3.Connection,
    cluster_id: int | list[int],
    *,
    page: int = 0,
    page_size: int = 60,
    sort: str = "score",
    dedupe_assets: bool = True,
    include_index: bool = False,
) -> dict:
    """Paginated items belonging to one unified box+photo cluster (or a list
    of cluster_ids for a super-group).

    Box members from the same photo are merged into a single photo entry
    carrying `boxes: [...]` (`kind='box'`). Whole-photo fallback members
    appear as clean full-photo entries (`kind='photo'`, `boxes=[]`).
    """
    cids = [int(c) for c in cluster_id] if isinstance(cluster_id, (list, tuple, set)) else [int(cluster_id)]
    if not cids:
        return {
            "cluster": {
                "cluster_id": -1,
                "name": "",
                "n_boxes": 0,
                "n_photo_fallbacks": 0,
                "n_assets": 0,
                "n_new_assets": 0,
                "top_species": [],
                "top_genus": [],
            },
            "items": [],
            "pagination": {"page": 0, "page_size": page_size, "total": 0, "total_pages": 0},
        }
    placeholders = ",".join("?" for _ in cids)
    if cids == [-1]:
        # Virtual "Unclustered" bucket: eligible plant photos where NONE of
        # their boxes (nor whole-photo fallback) landed in any cluster.
        rows = conn.execute(
            """
            WITH clustered AS (
              SELECT DISTINCT d.asset_id FROM bbox_clusters bc JOIN detections d ON d.id = bc.detection_id
              UNION
              SELECT asset_id FROM bbox_cluster_photos
            )
            SELECT b.detection_id, d.asset_id, d.label, d.score AS yolo_score,
                   d.x, d.y, d.w, d.h,
                   a.original_file_name, a.captured_at, a.cluster_id AS whole_cluster_id,
                   a.has_person,
                   p.species, p.common_name, p.score AS sp_score,
                   p.kingdom, p.family, p.genus
            FROM bbox_embeddings b
            JOIN detections d ON d.id = b.detection_id
            JOIN assets a ON a.asset_id = d.asset_id
            JOIN bbox_predictions p
              ON p.detection_id = b.detection_id
             AND p.rank = 'species' AND p.position = 0
            WHERE p.kingdom = 'Plantae'
              AND d.score >= :min_score AND (d.w * d.h) >= :min_area
              AND b.model_version = :model_version
              AND d.asset_id NOT IN (SELECT asset_id FROM clustered)
            """,
            _unclustered_params(conn),
        ).fetchall()
        box_aids_uncl = {str(r["asset_id"]) for r in rows}
        photo_rows_raw = conn.execute(
            """
            WITH clustered AS (
              SELECT DISTINCT d.asset_id FROM bbox_clusters bc JOIN detections d ON d.id = bc.detection_id
              UNION
              SELECT asset_id FROM bbox_cluster_photos
            )
            SELECT t.asset_id,
                   a.original_file_name, a.captured_at, a.cluster_id AS whole_cluster_id,
                   a.has_person,
                   p.species, p.common_name, p.score AS sp_score,
                   p.kingdom, p.family, p.genus
            FROM taxon_scores t
            JOIN assets a ON a.asset_id = t.asset_id
            LEFT JOIN predictions p
              ON p.asset_id = t.asset_id
             AND p.rank = 'species' AND p.position = 0
            WHERE t.rank = 'kingdom' AND t.taxon_name = 'Plantae' AND t.score >= :plantae_min
              AND (p.kingdom IS NULL OR p.kingdom = '' OR p.kingdom = 'Plantae')
              AND t.asset_id NOT IN (SELECT asset_id FROM clustered)
            """,
            _unclustered_params(conn),
        ).fetchall()
        photo_rows = [r for r in photo_rows_raw if str(r["asset_id"]) not in box_aids_uncl]
    else:
        rows = conn.execute(
            f"""
            SELECT bc.detection_id, d.asset_id, d.label, d.score AS yolo_score,
                   d.x, d.y, d.w, d.h,
                   a.original_file_name, a.captured_at, a.cluster_id AS whole_cluster_id,
                   a.has_person,
                   p.species, p.common_name, p.score AS sp_score,
                   p.kingdom, p.family, p.genus
            FROM bbox_clusters bc
            JOIN detections d ON d.id = bc.detection_id
            JOIN assets a ON a.asset_id = d.asset_id
            LEFT JOIN bbox_predictions p
              ON p.detection_id = bc.detection_id
             AND p.rank = 'species' AND p.position = 0
            WHERE bc.cluster_id IN ({placeholders})
            """,
            cids,
        ).fetchall()

        photo_rows = conn.execute(
            f"""
            SELECT bp.asset_id,
                   a.original_file_name, a.captured_at, a.cluster_id AS whole_cluster_id,
                   a.has_person,
                   p.species, p.common_name, p.score AS sp_score,
                   p.kingdom, p.family, p.genus
            FROM bbox_cluster_photos bp
            JOIN assets a ON a.asset_id = bp.asset_id
            LEFT JOIN predictions p
              ON p.asset_id = bp.asset_id
             AND p.rank = 'species' AND p.position = 0
            WHERE bp.cluster_id IN ({placeholders})
            """,
            cids,
        ).fetchall()

    raw_boxes: list[dict] = []
    assets_seen: set[str] = set()
    new_assets_seen: set[str] = set()
    for r in rows:
        aid = str(r["asset_id"])
        assets_seen.add(aid)
        if r["whole_cluster_id"] is None:
            new_assets_seen.add(aid)
        did = int(r["detection_id"])
        area = float(r["w"]) * float(r["h"])
        raw_boxes.append(
            {
                "kind": "box",
                "detection_id": did,
                "asset_id": aid,
                "original_file_name": r["original_file_name"],
                "captured_at": r["captured_at"],
                "label": r["label"],
                "yolo_score": round(float(r["yolo_score"]), 4),
                "x": float(r["x"]),
                "y": float(r["y"]),
                "w": float(r["w"]),
                "h": float(r["h"]),
                "area": round(area, 4),
                "thumb_url": f"/api/bbox/{did}/thumb",
                "whole_cluster_id": r["whole_cluster_id"],
                "is_new_asset": r["whole_cluster_id"] is None,
                "has_person": None if r["has_person"] is None else bool(r["has_person"]),
                "species": r["species"] or "",
                "common_name": r["common_name"] or "",
                "species_score": round(float(r["sp_score"]), 4) if r["sp_score"] is not None else None,
                "kingdom": r["kingdom"] or "",
                "family": r["family"] or "",
                "genus": r["genus"] or "",
            }
        )

    def _box_brief(b: dict) -> dict:
        return {
            "detection_id": b["detection_id"],
            "label": b["label"],
            "yolo_score": b["yolo_score"],
            "x": b["x"],
            "y": b["y"],
            "w": b["w"],
            "h": b["h"],
            "area": b["area"],
            "thumb_url": b["thumb_url"],
            "species": b["species"],
            "common_name": b["common_name"],
            "species_score": b["species_score"],
        }

    if dedupe_assets:
        by_asset: dict[str, list[dict]] = {}
        for b in raw_boxes:
            by_asset.setdefault(b["asset_id"], []).append(b)
        items: list[dict] = []
        for aid, blist in by_asset.items():
            blist.sort(key=lambda x: (-(x["species_score"] or 0.0), -x["yolo_score"], -x["area"]))
            best = dict(blist[0])
            best["n_boxes"] = len(blist)
            best["boxes"] = [_box_brief(b) for b in blist]
            items.append(best)
    else:
        items = [dict(b, n_boxes=1, boxes=[_box_brief(b)]) for b in raw_boxes]

    for r in photo_rows:
        aid = str(r["asset_id"])
        assets_seen.add(aid)
        if r["whole_cluster_id"] is None:
            new_assets_seen.add(aid)
        items.append(
            {
                "kind": "photo",
                "detection_id": None,
                "asset_id": aid,
                "original_file_name": r["original_file_name"],
                "captured_at": r["captured_at"],
                "label": "photo",
                "yolo_score": 0.0,
                "x": 0.0,
                "y": 0.0,
                "w": 1.0,
                "h": 1.0,
                "area": 1.0,
                "thumb_url": f"/thumb/{aid}?size=thumbnail",
                "whole_cluster_id": r["whole_cluster_id"],
                "is_new_asset": r["whole_cluster_id"] is None,
                "has_person": None if r["has_person"] is None else bool(r["has_person"]),
                "species": r["species"] or "",
                "common_name": r["common_name"] or "",
                "species_score": round(float(r["sp_score"]), 4) if r["sp_score"] is not None else None,
                "kingdom": r["kingdom"] or "",
                "family": r["family"] or "",
                "genus": r["genus"] or "",
                "n_boxes": 0,
                "boxes": [],
            }
        )

    if sort == "time":
        with_time = sorted([x for x in items if x["captured_at"]], key=lambda x: x["captured_at"], reverse=True)
        without_time = [x for x in items if not x["captured_at"]]
        items = with_time + without_time
    elif sort == "area":
        items.sort(key=lambda x: (-x["area"], -(x["species_score"] or 0.0)))
    elif sort == "yolo":
        items.sort(key=lambda x: (-x["yolo_score"], -(x["species_score"] or 0.0)))
    else:  # 'score' default
        items.sort(key=lambda x: (-(x["species_score"] or 0.0), -x["yolo_score"]))

    total = len(items)
    ps = max(1, min(int(page_size), 200))
    pg = max(0, int(page))
    total_pages = max(1, (total + ps - 1) // ps) if total else 0
    start = pg * ps
    page_items = items[start : start + ps]

    names = ensure_bbox_cluster_names(conn)
    primary_cid = cids[0]
    if cids == [-1]:
        cluster_name = "Unclustered"
        info = {}
    else:
        info = names.get(primary_cid, {}) if len(cids) == 1 else {}
        cluster_name = info.get("name") or f"Cluster #{primary_cid}"

    out = {
        "cluster": {
            "cluster_id": primary_cid,
            "name": cluster_name,
            "n_boxes": len(rows),
            "n_photo_fallbacks": len(photo_rows),
            "n_assets": len(assets_seen),
            "n_new_assets": len(new_assets_seen),
            "top_species": (info.get("top_species") or [])[:3],
            "top_genus": (info.get("top_genus") or [])[:3],
        },
        "items": page_items,
        "pagination": {
            "page": pg,
            "page_size": ps,
            "total": total,
            "total_pages": total_pages,
        },
    }
    if include_index:
        out["scroll_index"] = scroll_index(items, sort)
    return out


# ---------- BotaniSense diary links -----------------------------------------


def upsert_botanisense_link(conn: sqlite3.Connection, link: dict) -> None:
    """Store one diary_match.match_photo result (keyed by cloud photo id).
    Optional cloud_* keys carry the cloud photo's name/time/vector."""
    vec = link.get("cloud_vector")
    blob = np.asarray(vec, dtype="<f4").tobytes() if vec is not None else None
    conn.execute(
        """
        INSERT INTO botanisense_links
          (cloud_photo_id, status, method, asset_id, asset_ids, score, candidates, matched_at,
           cloud_name, cloud_captured_at, cloud_model_version, cloud_vector)
        VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'), ?, ?, ?, ?)
        ON CONFLICT(cloud_photo_id) DO UPDATE SET
          status=excluded.status, method=excluded.method, asset_id=excluded.asset_id,
          asset_ids=excluded.asset_ids, score=excluded.score,
          candidates=excluded.candidates, matched_at=excluded.matched_at,
          cloud_name=excluded.cloud_name, cloud_captured_at=excluded.cloud_captured_at,
          cloud_model_version=excluded.cloud_model_version, cloud_vector=excluded.cloud_vector
        """,
        (
            str(link["cloud_photo_id"]),
            str(link["status"]),
            str(link["method"]),
            link.get("asset_id"),
            json.dumps(link.get("asset_ids") or []),
            link.get("score"),
            json.dumps(link.get("candidates") or []),
            link.get("cloud_name"),
            link.get("cloud_captured_at"),
            link.get("cloud_model_version") if blob is not None else None,
            blob,
        ),
    )


def upsert_s0_embeddings(conn: sqlite3.Connection, rows: Iterable[tuple[str, str, np.ndarray]]) -> int:
    """(asset_id, model_version, unit vector) -> s0_embeddings."""
    n = 0
    for aid, mv, vec in rows:
        conn.execute(
            """INSERT INTO s0_embeddings (asset_id, model_version, vector, computed_at)
               VALUES (?, ?, ?, datetime('now'))
               ON CONFLICT(asset_id) DO UPDATE SET model_version=excluded.model_version,
                 vector=excluded.vector, computed_at=excluded.computed_at""",
            (str(aid), str(mv), np.asarray(vec, dtype="<f4").tobytes()),
        )
        n += 1
    return n


_S0_INDEX_LOCK = threading.Lock()
_S0_INDEX: tuple[tuple, dict] | None = None


def s0_index(conn: sqlite3.Connection, model_version: str) -> dict:
    """{asset_ids, matrix} of S0 vectors for SCANNED assets (the only ones the
    UI can show), cached until the s0_embeddings row count changes."""
    global _S0_INDEX
    sql = """FROM s0_embeddings s JOIN embeddings e ON e.asset_id = s.asset_id
               WHERE s.model_version = ?"""
    n = int(conn.execute(f"SELECT COUNT(*) {sql}", (model_version,)).fetchone()[0])
    key = (model_version, n)
    with _S0_INDEX_LOCK:
        if _S0_INDEX is not None and _S0_INDEX[0] == key:
            return _S0_INDEX[1]
    matrix = np.empty((n, 768), dtype=np.float32)
    ids: list[str] = []
    for row in conn.execute(f"SELECT s.asset_id, s.vector {sql}", (model_version,)):
        if len(ids) >= n:
            break
        v = np.frombuffer(row[1], dtype="<f4")
        if v.size != 768:
            continue
        matrix[len(ids)] = v / max(float(np.linalg.norm(v)), 1e-12)
        ids.append(str(row[0]))
    out = {"asset_ids": ids, "matrix": matrix[: len(ids)]}
    with _S0_INDEX_LOCK:
        _S0_INDEX = (key, out)
    return out


def fetch_botanisense_links(
    conn: sqlite3.Connection, cloud_photo_ids: list[str] | None = None
) -> dict[str, dict]:
    """cloud_photo_id -> stored link (all links when ids is None)."""
    if cloud_photo_ids is None:
        rows = conn.execute("SELECT * FROM botanisense_links").fetchall()
    else:
        rows = []
        ids = [str(i) for i in cloud_photo_ids]
        for start in range(0, len(ids), 500):
            chunk = ids[start:start + 500]
            rows += conn.execute(
                f"SELECT * FROM botanisense_links WHERE cloud_photo_id IN ({','.join('?' * len(chunk))})",
                chunk,
            ).fetchall()
    out: dict[str, dict] = {}
    for r in rows:
        out[str(r["cloud_photo_id"])] = {
            "cloud_photo_id": str(r["cloud_photo_id"]),
            "status": r["status"],
            "method": r["method"],
            "asset_id": r["asset_id"],
            "asset_ids": json.loads(r["asset_ids"] or "[]"),
            "score": r["score"],
            "candidates": json.loads(r["candidates"] or "[]"),
            "matched_at": r["matched_at"],
            "cloud_name": r["cloud_name"],
            "cloud_captured_at": r["cloud_captured_at"],
            "cloud_model_version": r["cloud_model_version"],
            "cloud_vector": (
                np.frombuffer(r["cloud_vector"], dtype="<f4").copy() if r["cloud_vector"] else None
            ),
        }
    return out


def bbox_similarity_index(conn: sqlite3.Connection) -> tuple[str | None, dict]:
    """(model_version, box + whole-photo matrix) in the space the box
    clusters use — the same cached index the box-neighbour panel reads."""
    mv = bbox_cluster_model_version(conn)
    if not mv:
        return None, {"ids": [], "matrix": np.empty((0, 768), dtype="<f4"),
                      "index": {}, "asset_by_pos": [], "asset_box_counts": {}}
    return mv, _bbox_index(conn, mv, True)


def detections_for_assets(
    conn: sqlite3.Connection, asset_ids: list[str], model_version: str
) -> dict[str, list[dict]]:
    """asset_id -> detections that have a box embedding in `model_version`."""
    out: dict[str, list[dict]] = {}
    ids = [str(a) for a in asset_ids]
    for start in range(0, len(ids), 500):
        chunk = ids[start:start + 500]
        for r in conn.execute(
            f"""
            SELECT d.id, d.asset_id, d.x, d.y, d.w, d.h
            FROM detections d JOIN bbox_embeddings e ON e.detection_id = d.id
            WHERE e.model_version = ? AND d.asset_id IN ({','.join('?' * len(chunk))})
            """,
            [model_version, *chunk],
        ):
            out.setdefault(str(r["asset_id"]), []).append(dict(r))
    return out
