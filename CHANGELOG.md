# Changelog

All notable changes to BotaniSense for Immich are documented here.
The format is loosely based on [Keep a Changelog](https://keepachangelog.com/),
and the project does **not** follow Semantic Versioning until v1.0.

## Unreleased

## 0.3.1 — 2026-12-28

### Fixed

- Leaving the Diary tab, or switching between diaries, broke the page with
  "Something went wrong" in recent versions of Chrome, also without a
  BotaniSense account.
- A page left open across an upgrade now loads the new version by itself
  instead of failing when Diary is opened.

## 0.3.0 — 2026-12-28

A redesigned interface built around photos, and an optional plant diary.

### Added

- **Photo viewer.** Photos open full screen with a filmstrip and an info
  panel; arrow keys or a swipe step through the list. Every plant has a
  box. Picking one lists the photos in the library that look like it,
  then what it could be. "Show more" continues without a cut-off.
- **Plant pages.** Each group opens with its best photos, a chart of
  photos per month, a small map, and similar groups.
- **Seasonal Plants page.** The plants you photograph most at this time of
  year, and photos from around this day in earlier years.
- **Photos tab,** now the first page: every plant photo, newest first,
  with a scroll bar that jumps to any date.
- **Plant diary (optional).** Connect a BotaniSense account to read your
  diaries next to the library, find more photos of a diary's plant, and
  add photos to a diary. Nothing is sent before you connect. The README
  lists what is uploaded; `VITE_BOTANISENSE_ENABLED=0` builds without it.
- **API:** `/api/home`, `/api/asset/{id}/similar`, and `offset` on
  `/api/bbox/{id}/neighbors`.

### Changed

- The map opens on the area with the most photos instead of the whole
  world.
- A new layout for phones, with the tabs at the bottom.
- The browser's Back button undoes one action at a time everywhere, and
  the open photo is part of the address.
- Photo details load in about 20 ms instead of 450 ms on a 20k-photo
  library. The similarity vectors stay in memory for this (about 72 MB on
  that library).
- A new install no longer greets you with a red "Configuration problem".

### Upgrading

- No re-scan: an existing 0.2.x database is used as it is (new tables are
  added on first start). From 0.1.0, read the 0.2.0 notes first.
- Reload the page once after the upgrade if it still looks like the old one.

## 0.2.1 — 2026-11-28

### Fixed

- **Non-English and junk common names.** BioCLIP-2's label table
  carries one vernacular name per species, pooled from many sources;
  about 5,000 plant and fungus names are Swedish or Danish
  ("hortensia", "krypros", "sommarbegonia") or placeholders
  ("plants"), and they became cluster titles — on a 20k-photo library,
  the Bigleaf hydrangea cluster was called "hortensia" and a viola
  cluster "bukettviol". A generated table (`common_name_fixes.json`,
  built by `scripts/build_common_name_fixes.py`) now cleans them:
  a lowercase name is kept, capitalised, only if every word appears
  in the table's own English names; otherwise the scientific name is
  shown. About 50 hand-checked overrides cover common garden plants
  whose upstream name is non-English, vague ("oak", "ash") or wrong
  (Salix nigra "willow oak" → Black willow). New predictions are
  cleaned on write; existing ones are rewritten once on the first boot
  of this version (~1 s for 22k rows), and cluster names recompute.
  No re-run needed.

### Changed

- **Browsing downloads far less data.** Every image was already lazy
  (`loading="lazy"`; a 5,320-card species list issues 109 requests, not
  5,320), but two payload bugs made each of those requests expensive:
  - `/thumb` defaults to Immich's `preview` (~1440 px, 400–700 KB).
    The taxonomy cards and the related-cluster chips omitted the size
    argument, so cards drawn at ~250 px and 32×32 avatars pulled full
    previews. The default is now `thumbnail`; only the photo-detail
    modal asks for a preview explicitly. Species list: 50.3 → 2.6 MB.
  - The species/genus/family summary (~2.6 MB of JSON, 459 KB
    gzipped) rode on **every** `/api/results` response and was copied
    into each cached (filter, sort) entry. Only the Level-1 filter
    cards render it, so it is now opt-in via `include_taxonomy=1`
    and memoized separately from the results cache. The `page_size=1`
    "how many photos" probes went from 459 KB to 899 bytes; the first
    browse page went from ~4.0 to ~3.2 MB, and the cluster detail
    from 8.5 to 3.4 MB.

  Both matter most over a VPN (Tailscale) or a phone connection.

- **Cluster detail remembers its sort.** The Level-2 sort was a plain
  component state, so every cluster opened at "ID confidence ↓".
  It is now a per-browser preference (`localStorage`, not the URL — a
  shared link shouldn't carry your private ordering). The Level-1 card
  list already persisted one sort per group chip.

## 0.2.0 — 2026-11-27

### Features

- **Native Mac install with Core ML.** On Apple Silicon (macOS 15+),
  `ENGINE=auto` runs the BioCLIP-2 image encoder through Core ML
  (GPU / Neural Engine): at least 3× faster than torch on the same
  Mac's CPU (M4: 23.7 vs 8.0 crops/s), embedding cosine ≥ .998 against
  the PyTorch model. The first run downloads the encoder from
  [`cxcxcxcx/bioclip-2-coreml`](https://huggingface.co/cxcxcxcx/bioclip-2-coreml)
  (~625 MB), checks its sha256 and a golden self-test, and falls back
  to torch with the reason shown if anything fails
  (`COREML_AUTO_DOWNLOAD=0` turns the download off,
  `COREML_COMPUTE_UNITS` picks `all` / `cpu_gpu` / `cpu`). New
  `uv sync --extra mac` adds coremltools; Python is pinned to 3.13.
  README has copy-paste steps, and `scripts/macos/install_launchd.sh`
  runs it as a login service. Docker stays the default on Linux and
  is unchanged.
- **Engine badge.** The header's ⓘ menu and `/api/health` → `engine`
  show which encoder is in use (`auto → Core ML`, or the torch
  fallback and why).
- **Box clusters.** Plant boxes are clustered crop-first (FAISS kNN →
  HDBSCAN → merge → rescue), with whole-photo fallback for plant
  photos without a usable box. Browse them in the UI, including an
  Unclustered bucket; related clusters and the grid's cluster filter
  use them when present. The refit runs in a child process, so its
  working set (~1.9 GB on a 69k-box library) leaves uvicorn when it's
  done, and a fit only reads embeddings from the model it was fitted
  with.

### Changed

- **Memory peaks are lower.** Replaying the same run on a 24k-photo
  library, the pipeline process peaked at 7.7 GB before and 6.7 GB
  after: the person stage left the detector loaded while the box
  classifier loaded on top of it (the two now never coexist), the
  detector's `unload_model` gives its pages back with `malloc_trim`,
  thumbnail decoding uses one reused thread pool instead of a fresh
  one per chunk, and the web server's crop decoding is capped at 4
  threads (browsing two clusters used to grow uvicorn from ~250 MB to
  ~1.4 GB and keep it there; it now plateaus under ~0.8 GB). The
  README memory requirement went from ~6 GB to ~7 GB: the old figure
  counted BioCLIP alone.

- **Box species predictions are more accurate.** Boxes are now cropped
  from the full Immich preview instead of a 448 px decode (median crop
  96 → 430 px). On 64 real boxes, top-1 species agreement with a
  full-resolution reference went from 20% to 100%. Each crop is
  encoded once and its embedding is stored (`bbox_embeddings`), which
  box clustering needs. The first run after upgrading re-encodes every
  existing plant box once, so it is long (see the v0.2.0 release notes).
- **Removed cluster → Immich album sync.** Album names came from photo
  clusters while members came from box clusters, so the albums were
  never coherent. Albums an older version created can still be listed
  and deleted.

## 0.1.0 — 2026-11-24

First public release. The codebase has been under active private
development since the BotaniSense-for-Immich rebrand in mid-2026.

### Features

- **In-app setup — no config files.** The Immich URL and API key are
  entered in the web UI (Welcome screen), stored in the app's SQLite
  DB, and take effect immediately; edit them later via the health
  banner's "Fix connection" or the Run page's Sync section.
  `IMMICH_BASE_URL` / `IMMICH_API_KEY` environment variables still
  work and pin the connection. `config.toml` is gone; an existing
  file is migrated automatically on first boot of the new version
  (base URL → DB, KNN/CORS values → environment).
- **Immich smart-search ingestion.** Runs Immich's `/api/search/smart`
  with a configurable seed query and ingests the top-N matching assets
  (default 10 000).
- **BioCLIP-2 zero-shot classification.** Lazy-loaded, runs in a
  child process so uvicorn never holds the ~5 GB weights.
  Top-K predictions (default 5) per asset, with full taxonomy
  (kingdom → family → genus → species). Thumbnails are fetched from
  Immich in parallel during the kingdom, species and detection stages.
- **Bundled plant/people detector.** A trained RTMDet-Ins-tiny model
  (`plant`, `person`, `hand`, `flower`, `tree`; 20.5 MB ONNX, CPU
  onnxruntime) is the default detection backend and ships in the repo
  and the Docker image — nothing to download. It replaces the
  YOLO-World open-vocabulary detector; the `ultralytics` dependency is
  gone and the image shrank from 2.53 to 2.17 GB. Each detected box
  is drawn on its own. See `docs/detector_backends.md`.
- **Similar boxes.** Click a detection box (or its Similar button) in
  the photo detail to see the most similar crops and photos from the
  rest of the library (`/api/bbox/{id}/neighbors`).
- **Hierarchical browse.** Cluster cards (HDBSCAN over BioCLIP
  embeddings, auto-refit on growth), plus two extra levels: a
  **related-clusters** strip on every cluster (nearest clusters by
  centroid cosine) and **super-groups** that merge genuinely-close
  clusters into plant families. The same cards exist per species,
  genus, and family. The near-duplicate threshold that collapses
  burst shots is configurable (`NEAR_DUP_THRESHOLD`, default 0.97).
- **People-aware photos.** A `has_person` flag drives a filter and
  the album-sync "with/without people" toggle. It combines three
  signals — the detector's person/hand boxes, a YuNet face-detection
  rescue pass (catches people the box model misses), and a
  BioCLIP-based classifier veto (a confident `p < 0.05` negative
  suppresses hand-holding-a-plant false positives). Card cover
  photos prefer person-free members; a people photo is used only
  when a whole group has none.
- **Map view.** New `#map` tab plots geotagged assets on an
  OpenStreetMap/Leaflet map, grouped into places by distance alone
  (150 m / 1 km / 10 km, optionally including single-photo places).
  Ported from the Solar app's location clustering. `GET /api/map/clusters`
  returns the place partition under the same filters as `/api/results`.
  A marker click opens a photo sheet over the map (thumbnails, "Load more",
  "Open in grid"); "Open in grid" uses exact membership (`place_id`) so the
  marker count and the grid total agree. Markers are uniform green sized by
  photo count; inferred positions are shown per photo (small amber dot in
  the place sheet), never as a cluster colour. The **Map tab is independent**
  of the Browse filters; the new map pin in a filtered grid opens the same
  component as a **scoped modal**. Switching
  radius keeps the current viewport; a Fit button re-frames. `/api/results`
  also gained `near_lat/near_lng/near_radius` disk filtering. Requires no
  tile API key.
- **Locally inferred locations.** For cameras without built-in GPS, the
  map can interpolate coordinates from GPS-tagged photos within ±15
  minutes / 1 km (`location_guesses` table; anchors recorded for audit).
  Local only: `assets.latitude/longitude` and Immich are never modified,
  real EXIF wins via `COALESCE`, inferred markers are amber, and the map
  panel can recompute or clear the set. Script:
  `scripts/guess_locations.py`.
- **Live run updates.** Results stream in while a pipeline run is in
  progress (committed per batch, not once at the end), and the home
  page shows current run status; an optional in-app scheduler
  (`PIPELINE_CRON=HH:MM`) runs the pipeline daily.
- **Optional KNN reclassification.** Against a FAISS index over
  TreeOfLife-200M — download the official imageomics index
  (~20 GB, `scripts/download_knn_index.py`) or build your own from a
  parquet export — see README → "KNN reclassification". A debug /
  understanding tool, not recommended over zero-shot.
- **Immich album sync.** Per-cluster album sync (always-deletes on
  remove; **beta**), smart-album sync for Plantae and Fungi photos,
  and bulk remove.
- **FastAPI backend + React/Vite SPA.** SSE pipeline progress, light
  and dark themes, mobile-responsive, installable as a PWA
  (add-to-home-screen). New app icon, and an About menu in the header
  (version, GitHub, bug report with the version pre-filled, feedback,
  license). Copy-to-clipboard falls back gracefully on plain-HTTP
  LAN setups.

### Notes

- **Licensing.** The code is MIT. The bundled detector weights
  (`models/obj6_rtmdet_ep97.onnx`) are licensed separately under
  **CC BY-NC 4.0** — see `models/README.md`.
- Cluster sync is **beta**. Per-cluster `Delete` and bulk `Remove
  synced clusters` always delete the Immich album alongside the local
  mapping (no orphans). Cluster titles may go stale after a cluster
  rename — re-sync to refresh.
- KNN reclassification is **opt-in** and requires an index (downloaded
  official, or self-built). Without it, the app still works for
  browsing and zero-shot predictions.
- Single-user, no auth. See README → "Known limits".

### Credits

- [BioCLIP-2](https://arxiv.org/abs/2311.18803) (Stevens et al.,
  CVPR 2024) — the underlying zero-shot species classifier.
- [TreeOfLife-200M](https://huggingface.co/datasets/imageomics/TreeOfLife-200M)
  — the label set used by BioCLIP-2.
- [Immich](https://immich.app) — the photo library this app reads
  from and writes back to.
- Author: [Xing Chen](https://github.com/cxcxcxcx).