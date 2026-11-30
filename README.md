# Bharat Pothole Reporting Platform

A local/web pothole reporting platform where citizens upload road photos or short videos (max 20s) with GPS location (EXIF GPS, `.gpx`/`.csv` GPS logger, or map click), verified in real time by a YOLO11m pothole detection model and plotted on an interactive OpenStreetMap dashboard.

## Features
- **AI Pothole Detection:** Uses `PotholeNet-V1` (YOLO11m, `weights/potholenet_v1/Vision Classification.pt`) for image & video pothole detection and severity grading (`Low`, `Moderate`, `High`).
- **Multi-Source GPS Tagging:** Automatic EXIF GPS extraction, `.gpx`/`.csv` GPS logger timestamp matching, or interactive map pin selection.
- **Interactive Map:** Leaflet.js + OpenStreetMap with severity-colored markers and annotated bounding-box popups.
- **Video Frame Gallery:** Extracts and displays all confirmed pothole frames from uploaded videos with timestamps.
- **User Accounts:** Built-in registration/login and `All Reports` / `My Reports` filtering backed by SQLite (`bharatpothole.db`, with optional MySQL support via `MYSQL_HOST`).

## Quickstart

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Start server
uvicorn server:app --host 0.0.0.0 --port 8085
```

Open `http://127.0.0.1:8085` in your browser.
