#!/usr/bin/env python3
"""Safely migrate legacy JPEG photo BLOBs out of vehicle_tracker.db into vehicle_tracker_photos.db
and compact vehicle_tracker.db (e.g. 2.4 GB -> ~40 MB).

Run while vehicle-tracker is stopped (or on a copy) for maximum safety:
    python3 migrate_photos_db.py /data/vehicle_tracker.db
"""
import os
import pathlib
import sqlite3
import sys
import time


def migrate(records_path: str, batch_size: int = 500, vacuum: bool = True):
    p_obj = pathlib.Path(records_path)
    if not p_obj.is_file():
        raise FileNotFoundError(f"Records DB not found: {records_path}")
    suf = p_obj.suffix or ".db"
    photos_path = str(p_obj.with_name(f"{p_obj.stem}_photos{suf}"))

    before_mb = os.path.getsize(records_path) / 1048576.0
    print(f"[migrate] Records DB: {records_path} ({before_mb:.1f} MB)")
    print(f"[migrate] Photos  DB: {photos_path}")

    rec = sqlite3.connect(records_path, timeout=60)
    pho = sqlite3.connect(photos_path, timeout=60)
    for c in (rec, pho):
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA synchronous=NORMAL")
        c.execute("PRAGMA temp_store=MEMORY")

    pho.executescript('''
        CREATE TABLE IF NOT EXISTS sighting_photos(id TEXT PRIMARY KEY, photo BLOB, plate_photo BLOB, ts INTEGER NOT NULL);
        CREATE INDEX IF NOT EXISTS sp_ts ON sighting_photos(ts);
        CREATE TABLE IF NOT EXISTS vc_photos(id TEXT PRIMARY KEY, photo BLOB, plate_photo BLOB, ts INTEGER NOT NULL);
        CREATE INDEX IF NOT EXISTS vcp2_ts ON vc_photos(ts);
        CREATE TABLE IF NOT EXISTS alert_photos(id TEXT PRIMARY KEY, photo BLOB, plate_photo BLOB, ts INTEGER NOT NULL);
        CREATE INDEX IF NOT EXISTS ap_ts ON alert_photos(ts);
        CREATE TABLE IF NOT EXISTS crowd_photos(id TEXT PRIMARY KEY, snapshot BLOB, ts INTEGER NOT NULL);
        CREATE INDEX IF NOT EXISTS cp_ts ON crowd_photos(ts);
    ''')
    pho.commit()

    # Ensure lightweight flag columns exist before NULLing legacy BLOBs
    for tbl, col in (
        ("vehicle_alerts", "has_photo"),
        ("vehicle_alerts", "has_plate_photo"),
        ("overcrowding_events", "has_snapshot"),
    ):
        try:
            rec.execute(f"ALTER TABLE {tbl} ADD COLUMN {col} INTEGER NOT NULL DEFAULT 0")
        except Exception:
            pass
    rec.commit()

    t0 = time.time()

    # 1. Sightings photos
    moved_s = 0
    while True:
        rows = rec.execute(
            "SELECT id, photo, plate_photo, ts FROM sightings WHERE photo IS NOT NULL OR plate_photo IS NOT NULL LIMIT ?",
            (batch_size,),
        ).fetchall()
        if not rows:
            break
        pho.executemany(
            "INSERT OR IGNORE INTO sighting_photos(id, photo, plate_photo, ts) VALUES(?,?,?,?)",
            rows,
        )
        pho.commit()
        ids = [(r[0],) for r in rows]
        rec.executemany("UPDATE sightings SET photo=NULL, plate_photo=NULL WHERE id=?", ids)
        rec.commit()
        moved_s += len(rows)
        if moved_s % 5000 == 0:
            print(f"  sightings migrated: {moved_s}")
    print(f"[1/4] Migrated sighting photos: {moved_s}")

    # 2. Vehicle count photos
    moved_vc = 0
    while True:
        rows = rec.execute(
            "SELECT id, photo, plate_photo, ts FROM vehicle_count_photos LIMIT ?",
            (batch_size,),
        ).fetchall()
        if not rows:
            break
        pho.executemany(
            "INSERT OR IGNORE INTO vc_photos(id, photo, plate_photo, ts) VALUES(?,?,?,?)",
            rows,
        )
        pho.commit()
        ids = [(r[0],) for r in rows]
        rec.executemany("DELETE FROM vehicle_count_photos WHERE id=?", ids)
        rec.commit()
        moved_vc += len(rows)
    print(f"[2/4] Migrated vehicle_count photos: {moved_vc}")

    # 3. Vehicle alerts photos
    moved_al = 0
    while True:
        rows = rec.execute(
            "SELECT id, photo, plate_photo, triggered_at FROM vehicle_alerts WHERE photo IS NOT NULL OR plate_photo IS NOT NULL LIMIT ?",
            (batch_size,),
        ).fetchall()
        if not rows:
            break
        pho.executemany(
            "INSERT OR IGNORE INTO alert_photos(id, photo, plate_photo, ts) VALUES(?,?,?,?)",
            rows,
        )
        pho.commit()
        rec.executemany(
            "UPDATE vehicle_alerts SET has_photo=CASE WHEN photo IS NOT NULL THEN 1 ELSE has_photo END, "
            "has_plate_photo=CASE WHEN plate_photo IS NOT NULL THEN 1 ELSE has_plate_photo END, "
            "photo=NULL, plate_photo=NULL WHERE id=?",
            [(r[0],) for r in rows],
        )
        rec.commit()
        moved_al += len(rows)
    print(f"[3/4] Migrated alert photos: {moved_al}")

    # 4. Overcrowding snapshots
    moved_cr = 0
    while True:
        rows = rec.execute(
            "SELECT id, snapshot, ts FROM overcrowding_events WHERE snapshot IS NOT NULL LIMIT ?",
            (batch_size,),
        ).fetchall()
        if not rows:
            break
        pho.executemany(
            "INSERT OR IGNORE INTO crowd_photos(id, snapshot, ts) VALUES(?,?,?)",
            rows,
        )
        pho.commit()
        rec.executemany(
            "UPDATE overcrowding_events SET has_snapshot=1, snapshot=NULL WHERE id=?",
            [(r[0],) for r in rows],
        )
        rec.commit()
        moved_cr += len(rows)
    print(f"[4/4] Migrated overcrowding snapshots: {moved_cr}")

    if vacuum:
        print("[VACUUM] Compacting records DB & checkpointing WAL...")
        rec.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        rec.execute("VACUUM")
        rec.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        pho.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    rec.close()
    pho.close()

    after_mb = os.path.getsize(records_path) / 1048576.0
    photos_mb = os.path.getsize(photos_path) / 1048576.0
    print(
        f"[DONE in {time.time() - t0:.1f}s] Records DB: {before_mb:.1f} MB -> {after_mb:.1f} MB | "
        f"Photos DB: {photos_mb:.1f} MB"
    )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 migrate_photos_db.py /data/vehicle_tracker.db [--no-vacuum]")
        sys.exit(1)
    migrate(sys.argv[1], vacuum=("--no-vacuum" not in sys.argv))
