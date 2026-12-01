import csv
import hashlib
import hmac
import io
import json
import math
import os
import secrets
import sqlite3
import uuid
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
from fastapi import Cookie, Depends, FastAPI, File, Form, Header, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import ExifTags, Image
from pydantic import BaseModel

project_root = Path(r"D:\bharatpot hole")
os.environ["YOLO_CONFIG_DIR"] = str(project_root / ".ultralytics")

from ultralytics import YOLO

WEIGHTS_PATH = project_root / "weights" / "potholenet_v1" / "Vision Classification.pt"
STATIC_DIR = project_root / "static"
UPLOADS_DIR = STATIC_DIR / "uploads"
ANNOTATED_DIR = STATIC_DIR / "annotated"
REPORTS_FILE = project_root / "reports.json"
DB_PATH = project_root / "bharatpothole.db"
MYSQL_HOST = os.environ.get("MYSQL_HOST", "").strip()
MYSQL_PORT = int(os.environ.get("MYSQL_PORT", "3306"))
MYSQL_USER = os.environ.get("MYSQL_USER", "root").strip()
MYSQL_PASSWORD = os.environ.get("MYSQL_PASSWORD", "")
MYSQL_DATABASE = os.environ.get("MYSQL_DATABASE", "bharatpothole").strip()
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
MAX_VIDEO_SECONDS = 20.0
VIDEO_SAMPLE_FPS = 4.0

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Bharat Pothole Reporting Platform")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

model = YOLO(str(WEIGHTS_PATH))


# Convert an EXIF rational tuple or numeric value into a finite float.
def _ratio_to_float(val) -> float:
    if isinstance(val, tuple) and len(val) == 2:
        if float(val[1]) == 0:
            raise ValueError("Zero denominator in EXIF rational")
        res = float(val[0]) / float(val[1])
    else:
        res = float(val)
    if not math.isfinite(res):
        raise ValueError("Non-finite EXIF GPS value")
    return res


# Convert GPS degrees/minutes/seconds (DMS) and N/S/E/W reference to signed decimal coordinates.
def _dms_to_decimal(dms, ref: str) -> float:
    degrees = _ratio_to_float(dms[0])
    minutes = _ratio_to_float(dms[1])
    seconds = _ratio_to_float(dms[2])
    decimal = degrees + (minutes / 60.0) + (seconds / 3600.0)
    if str(ref).upper().startswith(("S", "W")):
        decimal = -decimal
    if not math.isfinite(decimal):
        raise ValueError("Non-finite GPS coordinate")
    return round(decimal, 6)


# Extract EXIF GPS coordinates, timestamp, and camera model from an image file.
def extract_photo_metadata(image_path: Path) -> dict:
    meta = {
        "found": False,
        "latitude": None,
        "longitude": None,
        "timestamp": None,
        "camera": None,
        "debug": "",
    }
    try:
        with Image.open(image_path) as img:
            exif = img.getexif()
            gps_raw = None
            debug_parts = [f"format={img.format}", f"exif_keys={len(exif) if exif else 0}"]

            if exif:
                make = str(exif.get(271, "")).strip()
                model_name = str(exif.get(272, "")).strip()
                if make or model_name:
                    meta["camera"] = f"{make} {model_name}".strip()
                dt_str = exif.get(36867) or exif.get(306)
                if dt_str:
                    meta["timestamp"] = str(dt_str).strip()
                try:
                    gps_ifd = exif.get_ifd(ExifTags.IFD.GPSInfo)
                    if gps_ifd:
                        gps_raw = gps_ifd
                        debug_parts.append(f"gps_ifd={list(gps_ifd.keys())}")
                except Exception as e:
                    debug_parts.append(f"ifd_err={e}")

            if not gps_raw and hasattr(img, "_getexif"):
                legacy = img._getexif() or {}
                for tag_id, val in legacy.items():
                    tag_name = ExifTags.TAGS.get(tag_id, tag_id)
                    if tag_name == "GPSInfo" and isinstance(val, dict):
                        gps_raw = val
                        debug_parts.append(f"legacy_gps={list(val.keys())}")
                    elif tag_name == "DateTimeOriginal" and not meta["timestamp"]:
                        meta["timestamp"] = str(val).strip()

            if gps_raw:
                gps_data = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps_raw.items()}
                if (
                    "GPSLatitude" in gps_data
                    and "GPSLatitudeRef" in gps_data
                    and "GPSLongitude" in gps_data
                    and "GPSLongitudeRef" in gps_data
                ):
                    try:
                        lat = _dms_to_decimal(gps_data["GPSLatitude"], gps_data["GPSLatitudeRef"])
                        lon = _dms_to_decimal(gps_data["GPSLongitude"], gps_data["GPSLongitudeRef"])
                        if (lat, lon) != (0.0, 0.0):
                            meta["latitude"] = lat
                            meta["longitude"] = lon
                            meta["found"] = True
                        else:
                            debug_parts.append("gps_zeroed")
                    except Exception as gps_err:
                        debug_parts.append(f"gps_invalid={gps_err}")
                else:
                    debug_parts.append(f"incomplete_gps_keys={list(gps_data.keys())}")
            meta["debug"] = ", ".join(debug_parts)
    except Exception as e:
        meta["debug"] = f"open_err={e}"
    return meta


# Parse an EXIF or ISO-8601 timestamp string into a Unix epoch float.
def _parse_iso_or_exif_time(ts: Optional[str]) -> Optional[float]:
    if not ts:
        return None
    ts = ts.strip().replace("Z", "+00:00")
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(ts[:19], fmt).timestamp()
        except Exception:
            continue
    try:
        return datetime.fromisoformat(ts).timestamp()
    except Exception:
        return None


# Parse a .gpx or .csv GPS log and return the coordinates closest to the photo timestamp (or the latest point).
def match_gps_log(log_bytes: bytes, filename: str, photo_ts: Optional[str]) -> Optional[tuple[float, float]]:
    points: list[tuple[Optional[float], float, float]] = []
    lower = (filename or "").lower()

    if lower.endswith(".gpx"):
        root = ET.fromstring(log_bytes.decode("utf-8", errors="ignore"))
        for elem in root.iter():
            if elem.tag.endswith(("trkpt", "wpt")):
                lat = elem.attrib.get("lat")
                lon = elem.attrib.get("lon")
                if lat and lon:
                    t_val = None
                    for child in elem:
                        if child.tag.endswith("time") and child.text:
                            t_val = _parse_iso_or_exif_time(child.text)
                    points.append((t_val, round(float(lat), 6), round(float(lon), 6)))
    elif lower.endswith(".csv"):
        reader = csv.DictReader(io.StringIO(log_bytes.decode("utf-8", errors="ignore")))
        for row in reader:
            norm = {k.strip().lower(): v.strip() for k, v in row.items() if k and v is not None}
            lat_key = next((k for k in ("lat", "latitude") if k in norm), None)
            lon_key = next((k for k in ("lon", "lng", "long", "longitude") if k in norm), None)
            time_key = next((k for k in ("time", "timestamp", "date time", "datetime") if k in norm), None)
            if lat_key and lon_key:
                t_val = _parse_iso_or_exif_time(norm[time_key]) if time_key else None
                points.append((t_val, round(float(norm[lat_key]), 6), round(float(norm[lon_key]), 6)))

    if not points:
        return None

    target_t = _parse_iso_or_exif_time(photo_ts)
    if target_t is not None:
        timed = [p for p in points if p[0] is not None]
        if timed:
            best = min(timed, key=lambda p: abs(p[0] - target_t))
            return best[1], best[2]

    # Fallback to latest point in log
    return points[-1][1], points[-1][2]


USE_MYSQL = bool(MYSQL_HOST)


# Adapt SQLite '?' placeholders to MySQL '%s' placeholders when MySQL is enabled.
def _q(sql: str) -> str:
    return sql.replace("?", "%s") if USE_MYSQL else sql


# Open and return a database connection (MySQL if MYSQL_HOST is set, otherwise SQLite).
def db_connect():
    if USE_MYSQL:
        try:
            import pymysql
        except ImportError as exc:
            raise RuntimeError("MYSQL_HOST is set, but pymysql is not installed. Run: pip install pymysql") from exc
        return pymysql.connect(
            host=MYSQL_HOST,
            port=MYSQL_PORT,
            user=MYSQL_USER,
            password=MYSQL_PASSWORD,
            database=MYSQL_DATABASE,
            cursorclass=pymysql.cursors.DictCursor,
            autocommit=False,
        )
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


# Convert a database row into a plain Python dictionary, or None if missing.
def _row_to_dict(row) -> Optional[dict]:
    if row is None:
        return None
    return dict(row)


# Format a raw database report row for API responses, parsing JSON fields and setting ownership.
def _report_from_row(row: dict, current_user_id: Optional[int] = None) -> dict:
    r = dict(row)
    r["verified"] = bool(r.get("verified"))
    r["detection_timestamps"] = json.loads(r.pop("detection_timestamps_json", None) or "[]")
    r["detected_ranges"] = json.loads(r.pop("detected_ranges_json", None) or "[]")
    r["is_owner"] = current_user_id is not None and r.get("user_id") == current_user_id
    return r


# Create database tables (users, sessions, reports) if missing and migrate legacy reports.json once.
def init_db() -> None:
    if USE_MYSQL:
        import pymysql
        boot = pymysql.connect(host=MYSQL_HOST, port=MYSQL_PORT, user=MYSQL_USER, password=MYSQL_PASSWORD)
        try:
            with boot.cursor() as cur:
                cur.execute(f"CREATE DATABASE IF NOT EXISTS `{MYSQL_DATABASE}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
            boot.commit()
        finally:
            boot.close()

    auto_id = "INT AUTO_INCREMENT PRIMARY KEY" if USE_MYSQL else "INTEGER PRIMARY KEY AUTOINCREMENT"
    conn = db_connect()
    try:
        cur = conn.cursor()
        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS users (
                id {auto_id},
                username VARCHAR(64) NOT NULL UNIQUE,
                email VARCHAR(255) NOT NULL UNIQUE,
                password_hash VARCHAR(255) NOT NULL,
                created_at VARCHAR(32) NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                token VARCHAR(128) PRIMARY KEY,
                user_id INT NOT NULL,
                created_at VARCHAR(32) NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS reports (
                id VARCHAR(32) PRIMARY KEY,
                user_id INT NULL,
                username VARCHAR(64) NULL,
                timestamp VARCHAR(64) NOT NULL,
                camera VARCHAR(128) NULL,
                latitude DOUBLE NOT NULL,
                longitude DOUBLE NOT NULL,
                gps_source VARCHAR(32) NOT NULL,
                pothole_count INT NOT NULL,
                max_confidence DOUBLE NOT NULL,
                severity VARCHAR(32) NOT NULL,
                verified INT NOT NULL,
                notes TEXT NULL,
                annotated_url VARCHAR(255) NOT NULL,
                original_url VARCHAR(255) NOT NULL,
                media_type VARCHAR(16) NOT NULL DEFAULT 'image',
                duration_sec DOUBLE NULL,
                detection_timestamps_json TEXT NULL,
                detected_ranges_json TEXT NULL,
                created_at VARCHAR(32) NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL
            )
            """
        )

        # Migrate legacy reports.json once if reports table is empty
        cur.execute("SELECT COUNT(*) AS cnt FROM reports")
        row = _row_to_dict(cur.fetchone())
        if row and row["cnt"] == 0 and REPORTS_FILE.exists():
            try:
                legacy = json.loads(REPORTS_FILE.read_text(encoding="utf-8"))
                for item in legacy:
                    cur.execute(
                        _q(
                            """
                            INSERT INTO reports (
                                id, user_id, username, timestamp, camera, latitude, longitude, gps_source,
                                pothole_count, max_confidence, severity, verified, notes,
                                annotated_url, original_url, media_type, duration_sec,
                                detection_timestamps_json, detected_ranges_json, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """
                        ),
                        (
                            item["id"],
                            None,
                            item.get("username") or "legacy",
                            item.get("timestamp") or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            item.get("camera"),
                            float(item["latitude"]),
                            float(item["longitude"]),
                            item.get("gps_source") or "manual",
                            int(item.get("pothole_count", 0)),
                            float(item.get("max_confidence", 0.0)),
                            item.get("severity") or "None",
                            1 if item.get("verified") else 0,
                            item.get("notes") or "",
                            item["annotated_url"],
                            item["original_url"],
                            item.get("media_type") or "image",
                            item.get("duration_sec"),
                            json.dumps(item.get("detection_timestamps") or []),
                            json.dumps(item.get("detected_ranges") or []),
                            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        ),
                    )
            except Exception as exc:
                print(f"[DB] Legacy migration skipped: {exc}")

        conn.commit()
    finally:
        conn.close()


init_db()


# Hash a plaintext password with a random 16-byte salt using PBKDF2-HMAC-SHA256.
def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000)
    return f"{salt}${dk.hex()}"


# Verify a plaintext password against a stored 'salt$hash' PBKDF2-HMAC-SHA256 string.
def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt, hex_dk = stored_hash.split("$", 1)
    except ValueError:
        return False
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000)
    return hmac.compare_digest(dk.hex(), hex_dk)


# Generate a random session token, store it in the sessions table, and return it.
def create_session(user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = db_connect()
    try:
        cur = conn.cursor()
        cur.execute(_q("INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)"), (token, user_id, now))
        conn.commit()
    finally:
        conn.close()
    return token


# Extract the session token from the Authorization Bearer header or session_token cookie.
def _extract_token(
    session_token: Optional[str] = Cookie(default=None),
    authorization: Optional[str] = Header(default=None),
) -> Optional[str]:
    if authorization and authorization.lower().startswith("bearer "):
        return authorization.split(" ", 1)[1].strip()
    return session_token


# Look up and return the currently signed-in user for the given session token, or None.
def get_current_user(token: Optional[str] = Depends(_extract_token)) -> Optional[dict]:
    if not token:
        return None
    conn = db_connect()
    try:
        cur = conn.cursor()
        cur.execute(
            _q(
                """
                SELECT u.id, u.username, u.email, u.created_at
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token = ?
                """
            ),
            (token,),
        )
        return _row_to_dict(cur.fetchone())
    finally:
        conn.close()


# FastAPI dependency that enforces authentication and raises 401 if no user is signed in.
def require_current_user(user: Optional[dict] = Depends(get_current_user)) -> dict:
    if not user:
        raise HTTPException(status_code=401, detail="Please sign in to perform this action.")
    return user


# Insert a new pothole report record into the reports table.
def insert_report_db(report: dict) -> None:
    conn = db_connect()
    try:
        cur = conn.cursor()
        cur.execute(
            _q(
                """
                INSERT INTO reports (
                    id, user_id, username, timestamp, camera, latitude, longitude, gps_source,
                    pothole_count, max_confidence, severity, verified, notes,
                    annotated_url, original_url, media_type, duration_sec,
                    detection_timestamps_json, detected_ranges_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """
            ),
            (
                report["id"],
                report.get("user_id"),
                report.get("username"),
                report["timestamp"],
                report.get("camera"),
                float(report["latitude"]),
                float(report["longitude"]),
                report["gps_source"],
                int(report["pothole_count"]),
                float(report["max_confidence"]),
                report["severity"],
                1 if report["verified"] else 0,
                report.get("notes") or "",
                report["annotated_url"],
                report["original_url"],
                report.get("media_type") or "image",
                report.get("duration_sec"),
                json.dumps(report.get("detection_timestamps") or []),
                json.dumps(report.get("detected_ranges") or []),
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            ),
        )
        conn.commit()
    finally:
        conn.close()


# Fetch pothole reports ordered newest-first, optionally filtered to the current user.
def list_reports_db(current_user_id: Optional[int] = None, only_mine: bool = False) -> list[dict]:
    conn = db_connect()
    try:
        cur = conn.cursor()
        if only_mine and current_user_id is not None:
            cur.execute(_q("SELECT * FROM reports WHERE user_id = ? ORDER BY created_at DESC"), (current_user_id,))
        else:
            cur.execute("SELECT * FROM reports ORDER BY created_at DESC")
        rows = cur.fetchall()
        return [_report_from_row(dict(r), current_user_id) for r in rows]
    finally:
        conn.close()


# Delete a report by ID after verifying it exists and belongs to the current user.
def delete_report_db(report_id: str, current_user_id: int) -> None:
    conn = db_connect()
    try:
        cur = conn.cursor()
        cur.execute(_q("SELECT id, user_id FROM reports WHERE id = ?"), (report_id,))
        row = _row_to_dict(cur.fetchone())
        if not row:
            raise HTTPException(status_code=404, detail="Report not found")
        if row["user_id"] != current_user_id:
            raise HTTPException(status_code=403, detail="You can only delete your own reports.")
        cur.execute(_q("DELETE FROM reports WHERE id = ?"), (report_id,))
        conn.commit()
    finally:
        conn.close()


# Classify pothole severity (None, Low, Moderate, High) from detection count and largest box area ratio.
def compute_severity(boxes, img_w: int, img_h: int) -> str:
    if len(boxes) == 0:
        return "None"
    img_area = max(img_w * img_h, 1)
    max_ratio = 0.0
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        area_ratio = ((x2 - x1) * (y2 - y1)) / img_area
        max_ratio = max(max_ratio, area_ratio)
    if max_ratio >= 0.08 or len(boxes) >= 3:
        return "High"
    if max_ratio >= 0.025 or len(boxes) == 2:
        return "Moderate"
    return "Low"


# Format a duration in seconds as MM:SS.s for video detection timestamps.
def _format_timestamp(seconds: float) -> str:
    mins = int(seconds // 60)
    secs = seconds % 60
    return f"{mins:02d}:{secs:04.1f}"


# Read a video file with OpenCV and return its duration in seconds, or None on failure.
def get_video_duration(video_path: Path) -> Optional[float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        if fps > 0 and frame_count > 0:
            return round(frame_count / fps, 2)
        return None
    finally:
        cap.release()


# Group consecutive detection timestamps within max_gap seconds into readable time range strings.
def _merge_timestamp_ranges(timestamps: list[float], max_gap: float = 1.0) -> list[str]:
    if not timestamps:
        return []
    ranges = []
    start = prev = timestamps[0]
    for ts in timestamps[1:]:
        if ts - prev <= max_gap:
            prev = ts
        else:
            ranges.append(
                _format_timestamp(start) if start == prev else f"{_format_timestamp(start)} - {_format_timestamp(prev)}"
            )
            start = prev = ts
    ranges.append(
        _format_timestamp(start) if start == prev else f"{_format_timestamp(start)} - {_format_timestamp(prev)}"
    )
    return ranges


# Sample video frames, run YOLO pothole detection, filter isolated false positives, and save annotated frames.
def detect_potholes_in_video(video_path: Path, annotated_path: Path, conf: float, report_id: str) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail="Could not open uploaded video file.")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0 or not math.isfinite(fps):
            fps = 30.0
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        duration_sec = round(frame_count / fps, 2) if frame_count > 0 else None

        if duration_sec is not None and duration_sec > MAX_VIDEO_SECONDS:
            raise HTTPException(
                status_code=400,
                detail=f"Video duration ({duration_sec:.1f}s) exceeds the {int(MAX_VIDEO_SECONDS)}-second limit.",
            )

        step = max(1, int(round(fps / VIDEO_SAMPLE_FPS)))
        detections: list[dict] = []
        severity_rank = {"None": 0, "Low": 1, "Moderate": 2, "High": 3}
        best_severity = "None"
        peak_count = 0
        peak_conf = 0.0
        peak_result = None
        first_frame = None
        frame_idx = 0
        last_ts = 0.0

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if first_frame is None:
                first_frame = frame.copy()

            ts_sec = round(frame_idx / fps, 2)
            last_ts = ts_sec
            if ts_sec > MAX_VIDEO_SECONDS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Video duration exceeds the {int(MAX_VIDEO_SECONDS)}-second limit.",
                )

            if frame_idx % step == 0:
                results = model.predict(source=frame, conf=conf, classes=[0], device=0, verbose=False)
                res = results[0]
                boxes = res.boxes
                count = len(boxes)
                if count > 0:
                    img_h, img_w = res.orig_shape
                    frame_conf = round(max([float(c) for c in boxes.conf], default=0.0), 3)
                    frame_sev = compute_severity(boxes, img_w, img_h)
                    detections.append({
                        "timestamp_sec": ts_sec,
                        "timestamp": _format_timestamp(ts_sec),
                        "pothole_count": count,
                        "max_confidence": frame_conf,
                        "severity": frame_sev,
                        "_res": res,
                    })
                    if severity_rank[frame_sev] > severity_rank[best_severity]:
                        best_severity = frame_sev
                    if (count, frame_conf) > (peak_count, peak_conf):
                        peak_count = count
                        peak_conf = frame_conf
                        peak_result = res
                    elif peak_result is None:
                        peak_result = res
                    peak_count = max(peak_count, count)
                    peak_conf = max(peak_conf, frame_conf)

            frame_idx += 1

        if duration_sec is None:
            duration_sec = round(last_ts, 2)

        # Filter out isolated single-frame false positives (require persistence across >= 2 sampled frames)
        sample_interval = step / fps
        max_neighbor_gap = sample_interval * 1.6
        confirmed: list[dict] = []
        frames_dir = ANNOTATED_DIR / f"{report_id}_frames"
        for i, d in enumerate(detections):
            has_prev = i > 0 and (d["timestamp_sec"] - detections[i - 1]["timestamp_sec"]) <= max_neighbor_gap
            has_next = i + 1 < len(detections) and (detections[i + 1]["timestamp_sec"] - d["timestamp_sec"]) <= max_neighbor_gap
            if has_prev or has_next:
                frames_dir.mkdir(parents=True, exist_ok=True)
                frame_name = f"frame_{len(confirmed) + 1:03d}.jpg"
                frame_path = frames_dir / frame_name
                cv2.imwrite(str(frame_path), d["_res"].plot(), [cv2.IMWRITE_JPEG_QUALITY, 85])
                confirmed.append({
                    "timestamp_sec": d["timestamp_sec"],
                    "timestamp": d["timestamp"],
                    "pothole_count": d["pothole_count"],
                    "max_confidence": d["max_confidence"],
                    "severity": d["severity"],
                    "frame_url": f"/static/annotated/{report_id}_frames/{frame_name}",
                })

        if not confirmed:
            peak_result = None
            peak_count = 0
            peak_conf = 0.0
            best_severity = "None"

        if peak_result is not None:
            peak_result.save(filename=str(annotated_path))
        elif first_frame is not None:
            cv2.imwrite(str(annotated_path), first_frame)

        timestamps = [d["timestamp_sec"] for d in confirmed]
        return {
            "duration_sec": duration_sec,
            "pothole_count": peak_count,
            "max_confidence": peak_conf,
            "severity": best_severity,
            "detection_timestamps": confirmed,
            "detected_ranges": _merge_timestamp_ranges(timestamps),
        }
    finally:
        cap.release()


class RegisterRequest(BaseModel):
    username: str
    email: str
    password: str


class LoginRequest(BaseModel):
    username_or_email: str
    password: str


# Register a new user account, create a session, and set the session_token cookie.
@app.post("/api/auth/register")
def register_user(payload: RegisterRequest, response: Response):
    username = payload.username.strip()
    email = payload.email.strip().lower()
    if len(username) < 3:
        raise HTTPException(status_code=400, detail="Username must be at least 3 characters.")
    if "@" not in email:
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")
    if len(payload.password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters.")

    pw_hash = hash_password(payload.password) 
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S") 
    conn = db_connect()
    try:
        cur = conn.cursor()
        cur.execute(_q("SELECT id FROM users WHERE username = ? OR email = ?"), (username, email))
        if cur.fetchone():
            raise HTTPException(status_code=409, detail="Username or email is already registered.")
        cur.execute(
            _q("INSERT INTO users (username, email, password_hash, created_at) VALUES (?, ?, ?, ?)"),
            (username, email, pw_hash, now),
        )
        user_id = cur.lastrowid
        conn.commit()
    finally:
        conn.close()

    token = create_session(user_id)
    response.set_cookie(key="session_token", value=token, httponly=True, samesite="lax", max_age=60 * 60 * 24 * 7)
    return {"user": {"id": user_id, "username": username, "email": email}, "token": token}


# Authenticate a user by username/email and password, create a session, and set the session_token cookie.
@app.post("/api/auth/login")
def login_user(payload: LoginRequest, response: Response):
    ident = payload.username_or_email.strip()
    conn = db_connect()
    try:
        cur = conn.cursor()
        cur.execute(
            _q("SELECT id, username, email, password_hash FROM users WHERE username = ? OR email = ?"),
            (ident, ident.lower()),
        )
        user = _row_to_dict(cur.fetchone())
    finally:
        conn.close()

    if not user or not verify_password(payload.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid username/email or password.")

    token = create_session(user["id"])
    response.set_cookie(key="session_token", value=token, httponly=True, samesite="lax", max_age=60 * 60 * 24 * 7)
    return {"user": {"id": user["id"], "username": user["username"], "email": user["email"]}, "token": token}


# Invalidate the current session in the database and clear the session_token cookie.
@app.post("/api/auth/logout")
def logout_user(response: Response, token: Optional[str] = Depends(_extract_token)):
    if token:
        conn = db_connect()
        try:
            cur = conn.cursor()
            cur.execute(_q("DELETE FROM sessions WHERE token = ?"), (token,))
            conn.commit()
        finally:
            conn.close()
    response.delete_cookie(key="session_token")
    return {"ok": True}


# Return the currently authenticated user, or null if not signed in.
@app.get("/api/auth/me")
def auth_me(user: Optional[dict] = Depends(get_current_user)):
    return {"user": user}


# Serve the main frontend HTML page.
@app.get("/")
def home():
    return FileResponse(str(STATIC_DIR / "index.html"))


# Return all pothole reports (or only the current user's reports when mine=true).
@app.get("/api/reports")
def get_reports(mine: bool = False, user: Optional[dict] = Depends(get_current_user)):
    uid = user["id"] if user else None
    return {"reports": list_reports_db(current_user_id=uid, only_mine=mine)}


# Inspect an uploaded photo or video to extract EXIF GPS/metadata, video duration, or matched GPS log coordinates.
@app.post("/api/extract-gps")
async def api_extract_gps(
    file: UploadFile = File(...),
    gps_log: Optional[UploadFile] = File(None),
):
    ext = (Path(file.filename or "photo.jpg").suffix or ".jpg").lower()
    is_video = ext in VIDEO_EXTENSIONS
    tmp_path = UPLOADS_DIR / f"tmp_{uuid.uuid4().hex}{ext}"
    tmp_path.write_bytes(await file.read())
    try:
        if is_video:
            duration_sec = get_video_duration(tmp_path)
            meta = {
                "found": False,
                "is_video": True,
                "duration_sec": duration_sec,
                "max_video_seconds": MAX_VIDEO_SECONDS,
                "latitude": None,
                "longitude": None,
                "timestamp": None,
                "camera": None,
                "debug": f"video_duration={duration_sec}s",
            }
        else:
            meta = extract_photo_metadata(tmp_path)
            meta["is_video"] = False
    finally:
        tmp_path.unlink(missing_ok=True)

    print(f"[EXTRACT-GPS] file={file.filename} is_video={is_video} camera={meta.get('camera')} found={meta['found']} debug={meta.get('debug')}")

    if not meta["found"] and gps_log is not None:
        log_bytes = await gps_log.read()
        matched = match_gps_log(log_bytes, gps_log.filename or "", meta.get("timestamp"))
        if matched:
            meta["found"] = True
            meta["latitude"], meta["longitude"] = matched
            meta["gps_source"] = "gps_log"
    elif meta["found"]:
        meta["gps_source"] = "exif"

    return meta


# Receive an uploaded photo or video, resolve GPS, run YOLO pothole detection, and save the report to the DB.
@app.post("/api/report")
async def create_report(
    file: UploadFile = File(...),
    gps_log: Optional[UploadFile] = File(None),
    latitude: Optional[float] = Form(None),
    longitude: Optional[float] = Form(None),
    notes: str = Form(""),
    conf: float = Form(0.25),
    user: dict = Depends(require_current_user),
):
    report_id = uuid.uuid4().hex[:10]
    ext = (Path(file.filename or "photo.jpg").suffix or ".jpg").lower()
    is_video = ext in VIDEO_EXTENSIONS
    upload_path = UPLOADS_DIR / f"{report_id}{ext}"
    upload_path.write_bytes(await file.read())

    meta = {"found": False, "timestamp": None, "camera": None} if is_video else extract_photo_metadata(upload_path)
    if meta["found"]:
        lat, lon = meta["latitude"], meta["longitude"]
        gps_source = "exif"
    elif gps_log is not None:
        log_bytes = await gps_log.read()
        matched = match_gps_log(log_bytes, gps_log.filename or "", meta.get("timestamp"))
        if matched:
            lat, lon = matched
            gps_source = "gps_log"
        elif latitude is not None and longitude is not None:
            lat, lon = round(latitude, 6), round(longitude, 6)
            gps_source = "manual"
        else:
            upload_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Could not read GPS from file or log; please select location on map.")
    elif latitude is not None and longitude is not None:
        lat, lon = round(latitude, 6), round(longitude, 6)
        gps_source = "manual"
    else:
        upload_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="No EXIF GPS found; please provide latitude and longitude.")

    annotated_path = ANNOTATED_DIR / f"{report_id}.jpg"

    if is_video:
        try:
            video_res = detect_potholes_in_video(upload_path, annotated_path, conf, report_id)
        except Exception:
            upload_path.unlink(missing_ok=True)
            annotated_path.unlink(missing_ok=True)
            raise
        pothole_count = video_res["pothole_count"]
        max_conf = video_res["max_confidence"]
        severity = video_res["severity"]
        report_extra = {
            "media_type": "video",
            "duration_sec": video_res["duration_sec"],
            "detection_timestamps": video_res["detection_timestamps"],
            "detected_ranges": video_res["detected_ranges"],
        }
    else:
        results = model.predict(source=str(upload_path), conf=conf, classes=[0], device=0, verbose=False)
        res = results[0]
        res.save(filename=str(annotated_path)) 
        img_h, img_w = res.orig_shape
        boxes = res.boxes
        pothole_count = len(boxes)
        max_conf = round(max([float(c) for c in boxes.conf], default=0.0), 3)
        severity = compute_severity(boxes, img_w, img_h) 
        report_extra = {
            "media_type": "image",
        }

    report = {
        "id": report_id,
        "user_id": user["id"],
        "username": user["username"],
        "is_owner": True,
        "timestamp": meta.get("timestamp") or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "camera": meta.get("camera"),
        "latitude": lat,
        "longitude": lon,
        "gps_source": gps_source,
        "pothole_count": pothole_count,
        "max_confidence": max_conf,
        "severity": severity,
        "verified": pothole_count > 0,
        "notes": notes.strip(),
        "annotated_url": f"/static/annotated/{report_id}.jpg",
        "original_url": f"/static/uploads/{report_id}{ext}",
        **report_extra,
    }

    insert_report_db(report)
    return {"report": report}


# Delete a pothole report owned by the currently signed-in user.
@app.delete("/api/reports/{report_id}")
def delete_report(report_id: str, user: dict = Depends(require_current_user)):
    delete_report_db(report_id, user["id"])
    return {"deleted": report_id}
