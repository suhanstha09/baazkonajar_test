# 08 — Retention and Storage

**Status:** Stage 1 retention primitives implemented in `retention.py` and
tested (`tests/test_retention.py`, 12 tests: 11 pass, 1 skip on Windows hosts
without symlink privilege). Runtime wiring into the service and
config-to-policy construction belong to Stage 3 (`pipeline.py`/`service.py`
remain stubs).

## 1. Goal

On a 1 TB disk, the vision pipeline must never be the reason the VMS or the
operating system runs out of space. Every artifact category has a size budget,
TTL, and a deletion order. Emergency mode protects the core system first.

## 2. Ownership rules

| Category | Owner | Retention policy applies? |
|---|---|---|
| NVR clips / recorder output | External recorder (not this pipeline) | **No** — never delete; read-only input |
| Vision crops (person/vehicle/plate) | `data/vision/crops`, `data/vision/plates` | Yes |
| Events (JSONL/SQLite) | `data/vision/events` | Yes |
| Telemetry/app logs | `logs/vision` | Yes |
| Datasets | `data/vision/datasets` | Yes (capped, manual cleanup allowed) |
| Training runs/weights | `data/vision/runs`, `data/vision/models` | Yes (keep last/best N) |
| Model engines | `data/vision/models` | Keep current + one known-good prior |

The retention worker refuses to operate outside configured vision roots. It
does not follow symlinks out of those roots.

## 3. Default disk budget (proposal for 1 TB)

Reserve headroom for OS, Docker images, NVR recorder, and growth. Totals below
are **caps**, not reservations; actual usage is monitored.

| Category | Default cap | TTL | Notes |
|---|---:|---:|---|
| Vision crops (person/vehicle) | 40 GB | 72 h | Debug/evidence crops; optional |
| Plate crops | 20 GB | 30 days | Needed for ALPR audit/eval |
| Events JSONL/SQLite | 5 GB | 90 days | Rotate JSONL at 64 MB, keep 20 files |
| Logs/telemetry | 5 GB | 7 days | Rotate at 32 MB, keep 10 files |
| Datasets | 150 GB | none (manual) | Cap protects disk; old versions pruned manually |
| Training runs/checkpoints | 100 GB | none (keep last N) | Keep best + last + one prior known-good |
| **Vision total (excl. external clips)** | **≈ 320 GB** | | Leaves > 600 GB for OS/clips/other |

These defaults are configurable; adjust after measuring real clip/crop volume.
If external clip recording uses most of the 1 TB, reduce vision caps and raise
`retention.min_free_gb`.

## 4. Retention worker behavior

Stage 1 provides the synchronous sweeper primitives; the service timer
(Stage 3) will call `RetentionSweeper.sweep()` every
`retention.sweep_interval_s`. One sweep:

1. Computes disk free (`disk_usage` callable, default `shutil.disk_usage`, on
   the nearest existing ancestor of `policy.data_root`).
2. Scans each configured category root without following symlinks; only
   regular files whose resolved path stays inside the category root are
   considered.
3. **Emergency flag** is set when free < `policy.emergency_free_bytes`.
   `SweepResult.emergency` reports it and an optional logger receives a warning;
   higher layers decide whether to stop non-critical writes (using
   `FreeSpaceGuard`). Stage 3 will emit the `telemetry_alert` event.
4. **TTL deletion** (oldest-first) removes files older than each category's
   `ttl_seconds`; `ttl_seconds == 0` disables time-based deletion. TTL applies
   to `keep` categories too.
5. **Size caps** (oldest-first) bring each non-`keep` category under
   `max_bytes`; `keep=True` categories are exempt from size-cap deletion.
6. **Free-space reserve** (normal and emergency): if
   `estimated_free_bytes < policy.min_free_bytes`, delete oldest files in
   `policy.deletion_order` until the target is reached or the per-sweep delete
   budget runs out. `estimated_free_bytes` starts at actual free bytes and adds
   sizes of files deleted during this sweep (there is no full-disk rescan).
7. Prunes empty directories under categories that had deletions (best effort).
8. Returns a serializable `SweepResult` (`free_bytes`, `estimated_free_bytes`,
   `emergency`, `scanned_counts`, `deleted_counts`, `deleted_bytes`,
   `total_deleted`, `errors`).

Default deletion order:
`crops → plates → logs → events → datasets → runs` (other configured
categories follow in config order). `max_deletes_per_sweep` (default 500)
caps deletions per sweep to avoid long I/O bursts; the next sweep continues.

Implementation API (`retention.py`):

- `RetentionCategory(name, path, max_bytes, ttl_seconds=0.0, keep=False)`.
- `RetentionPolicy(data_root, categories, min_free_bytes,
  emergency_free_bytes, max_deletes_per_sweep=500, enabled=True,
  deletion_order=())` — validates thresholds, unique names, and deletion order.
- `RetentionSweeper(policy, *, clock=time.time,
  disk_usage=shutil.disk_usage, logger=None)` — injectable clock/disk for
  tests; `scan_category(category)` and `sweep()`; `_delete` refuses paths
  resolving outside the category root.
- `FreeSpaceGuard(data_root, *, min_free_bytes, emergency_free_bytes,
  disk_usage=shutil.disk_usage, cache_seconds=5.0,
  clock=time.monotonic)` — `refresh()`, `free_bytes()` (cached),
  `emergency()`, `allow_write(size_bytes=0)` (`free - size >= min_free_bytes`).
- `atomic_write_bytes(path, data, *, fsync=True)` and
  `atomic_write_text(path, text, *, encoding="utf-8", fsync=True)` — write to
  a sibling temp file, flush/fsync, then `os.replace`; clean up the temp file
  on failure.
- `prune_empty_dirs(root, *, keep_root=True)` — bottom-up empty-directory
  cleanup, skipping symlinks.
- `SweepResult` and `FileEntry` value objects for telemetry/tests.

Safety notes:
- Categories are independent roots: deleting is refused for any entry whose
  resolved path is outside its category root, and symlinked files/directories
  are skipped during scans.
- External clips remain outside every configured category root, so the sweeper
  never scans or deletes them.
- `retention.py` operates on byte/second fields; mapping `config.py`'s
  `max_gb`/`ttl_hours` into a `RetentionPolicy` (with resolved paths) will be
  done by the Stage 3 service wiring and is not part of Stage 1.

## 5. Rotation and atomic writes

- **JSONL events:** file per time window (`events-YYYYMMDD-HHMMSS.jsonl`),
  rotate at `events.max_file_mb` (64 MB); keep `events.keep_files` (20); write
  one JSON object per line, flush per event or small batch.
- **Telemetry:** same pattern, `telemetry.log_interval_s` (5 s), rotate at
  32 MB, keep 10.
- **App log:** rotating file handler (size + backup count), configured under
  `logs`.
- **SQLite (if used):** WAL mode, periodic prune by timestamp, `VACUUM` only
  during a maintenance window (not during peak), bounded DB size; backups are
  not required for Stage 2, but corruption should fail safe (stop writes, log).
- **Atomic writes:** `atomic_write_bytes` / `atomic_write_text` write a temp
  file in the same directory, fsync (default; can be disabled), and rename via
  `os.replace`; failures remove the temp file and leave the destination
  untouched. Dataset/export files will reuse this helper. Never leave partial
  images/labels that a training run could ingest.
- **File naming:** UTC date partitions (`<YYYY-MM-DD>/`) to make TTL sweeps
  cheap; include `track_id` and epoch ms in crop names. (Stage 2/3 writers.)

## 6. Pre-write guard

Before writing any crop/event file:
- check `free_bytes >= retention.min_free_gb` (or emergency threshold);
- check the category is under cap (best-effort; the sweeper is authoritative);
- if the write would exceed the cap, drop with a counted reason instead of
  writing and alerting later.

The guard is cheap (cached free-space sample updated every sweep and after large
writes) and never performs a full disk scan in the frame path. Stage 1
implements it as `FreeSpaceGuard`; Stage 3 wires it before crop/event writes.
`allow_write(size_bytes)` returns `False` when `free - size_bytes` would fall
below `min_free_bytes`, and `emergency()` reports free < `emergency_free_bytes`.

## 7. Configuration (validated by `config.py`)

```yaml
retention:
  enabled: true
  sweep_interval_s: 60
  min_free_gb: 50
  emergency_free_gb: 20
  max_deletes_per_sweep: 500
  categories:
    crops:    { path: data/vision/crops,   max_gb: 40,  ttl_hours: 72 }
    plates:   { path: data/vision/plates,  max_gb: 20,  ttl_hours: 720 }
    events:   { path: data/vision/events,  max_gb: 5,   ttl_hours: 2160 }
    logs:     { path: logs/vision,         max_gb: 5,   ttl_hours: 168 }
    datasets: { path: data/vision/datasets, max_gb: 150, ttl_hours: 0, keep: true }
    runs:     { path: data/vision/runs,    max_gb: 100, ttl_hours: 0, keep: true }
  keep_model_versions: 2
```

`ttl_hours: 0` means no time-based deletion; only the size cap applies (used for
datasets/runs where the operator chooses what to keep).

## 8. Telemetry and alerting

- `disk_free_gb`, `disk_used_gb{category}`, `retention_deleted_bytes{category}`,
  `retention_errors`, `emergency_mode` (0/1).
- Alert once per transition into warning/emergency, not every sweep.
- Soak test asserts free space never falls below the emergency threshold and
  that retention keeps category usage near caps.

## 9. Test plan (Stage 1 — implemented)

`tests/test_retention.py` (12 tests; runs entirely in `tmp_path` with injected
clock and disk usage):
- TTL deletion removes only expired files in the category root.
- Size cap deletes oldest-first until under cap; `keep` categories are never
  size-capped.
- Emergency flag and deletion order: oldest e.g. crops deleted before events
  until the estimated reserve target is met.
- `max_deletes_per_sweep` limits deletions per sweep.
- Deletion outside a category root is refused with an error, file untouched.
- Symlinks are not followed during scans (skipped when the OS denies symlink
  creation).
- Atomic write leaves no temp files; a simulated `os.replace` failure keeps
  the previous file contents intact and cleans up the temp file.
- `FreeSpaceGuard` caches free space, enforces write headroom, and reports
  emergency.
- Policy rejects inconsistent thresholds and unknown deletion-order categories.
- No test touches real NVR clips or the live data directory.

Stage 3 will add runtime tests for: emergency mode stopping crop writes through
the guard/event sink and telemetry counters.
