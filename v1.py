"""
Real-time detection & snapshot uploader (robust)
- Filters low-confidence / tiny boxes
- Optional ByteTrack tracking to avoid duplicate uploads
- Uploads off the main thread with retries & timeouts
- Structured logging, CLI/env config, graceful shutdown
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import signal
import logging
import threading
from queue import Queue, Empty
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Dict, Any, Tuple

import cv2
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import supervision as sv
from inference import get_model


# =========================
# Configuration & Defaults
# =========================

@dataclass
class Config:
    api_url: str = os.getenv("API_URL", "http://localhost:5260/api/DetectedImages")
    model_id: str = os.getenv("MODEL_ID", "garbage-yzrfd/1")
    cam_index: int = int(os.getenv("CAM_INDEX", "0"))
    width: int = int(os.getenv("FRAME_WIDTH", "1280"))
    height: int = int(os.getenv("FRAME_HEIGHT", "720"))
    target_fps: int = int(os.getenv("TARGET_FPS", "20"))
    jpeg_quality: int = int(os.getenv("JPEG_QUALITY", "90"))

    # detection filters
    conf_thresh: float = float(os.getenv("CONF_THRESH", "0.45"))
    min_box_rel_area: float = float(os.getenv("MIN_BOX_REL_AREA", "0.0015"))  # area vs frame area

    # upload policy
    upload_interval_s: int = int(os.getenv("UPLOAD_INTERVAL", "810"))  # seconds (13.5 min)
    min_new_tracks_to_upload: int = int(os.getenv("MIN_NEW_TRACKS_TO_UPLOAD", "1"))

    # geo
    latitude: float = float(os.getenv("LATITUDE", "26.123456"))
    longitude: float = float(os.getenv("LONGITUDE", "-80.987654"))

    # networking
    http_timeout_s: int = int(os.getenv("HTTP_TIMEOUT", "10"))
    http_max_retries: int = int(os.getenv("HTTP_MAX_RETRIES", "3"))
    http_backoff_factor: float = float(os.getenv("HTTP_BACKOFF", "0.5"))

    # tracking (optional)
    enable_tracking: bool = os.getenv("ENABLE_TRACKING", "1") == "1"
    bytetrack_box_thresh: float = float(os.getenv("BT_BOX_THRESH", "0.4"))
    bytetrack_track_thresh: float = float(os.getenv("BT_TRACK_THRESH", "0.45"))
    bytetrack_track_buffer: int = int(os.getenv("BT_TRACK_BUFFER", "30"))

    # misc
    window_title: str = os.getenv("WINDOW_TITLE", "Real-time Waste Detection")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")


# ================
# Logging Utility
# ================

def setup_logging(level: str) -> None:
    numeric = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)]
    )


# ===================
# HTTP Session (Retry)
# ===================

def build_session(cfg: Config) -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=cfg.http_max_retries,
        read=cfg.http_max_retries,
        connect=cfg.http_max_retries,
        backoff_factor=cfg.http_backoff_factor,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=frozenset(["POST"])
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


# ======================
# Upload Worker Thread
# ======================

class Uploader(threading.Thread):
    def __init__(self, cfg: Config, session: requests.Session):
        super().__init__(daemon=True)
        self.cfg = cfg
        self.session = session
        self.q: Queue[Tuple[bytes, str, float, float]] = Queue()
        self._stop = threading.Event()

    def enqueue(self, jpg_bytes: bytes, detected_iso: str) -> None:
        self.q.put((jpg_bytes, detected_iso, self.cfg.latitude, self.cfg.longitude))

    def stop(self):
        self._stop.set()

    def run(self):
        logging.info("Uploader thread started")
        while not self._stop.is_set():
            try:
                jpg_bytes, detected_iso, lat, lon = self.q.get(timeout=0.25)
            except Empty:
                continue

            files = {
                "image": ("detected.jpg", jpg_bytes, "image/jpeg"),
                "detectedDate": (None, detected_iso),
                "latitude": (None, str(lat)),
                "longitude": (None, str(lon)),
            }
            try:
                resp = self.session.post(self.cfg.api_url, files=files, timeout=self.cfg.http_timeout_s)
                logging.info("✅ Uploaded: HTTP %s %s", resp.status_code, (resp.text or "").strip()[:200])
            except Exception as e:
                logging.error("❌ Upload error: %s", e, exc_info=False)


# ======================
# Utility: Label Builder
# ======================

def build_labels(dets: sv.Detections, class_names: Optional[Dict[int, str]] = None) -> List[str]:
    labels = []
    for i in range(len(dets)):
        cls_id = int(dets.class_id[i]) if dets.class_id is not None else -1
        name = class_names.get(cls_id, str(cls_id)) if class_names else str(cls_id)
        conf = float(dets.confidence[i]) if dets.confidence is not None else 0.0
        labels.append(f"{name} {conf:.2f}")
    return labels


# ======================
# Filters & Postprocess
# ======================

def filter_detections_by_conf_and_area(
    dets: sv.Detections, frame_shape: Tuple[int, int, int], conf_thresh: float, min_rel_area: float
) -> sv.Detections:
    if len(dets) == 0:
        return dets

    H, W = frame_shape[:2]
    frame_area = float(H * W)

    # Confidence filter
    conf_ok = dets.confidence >= conf_thresh if dets.confidence is not None else np.ones(len(dets), dtype=bool)

    # Area filter
    xyxy = dets.xyxy
    box_areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    area_ok = (box_areas / frame_area) >= min_rel_area

    keep = conf_ok & area_ok
    return dets[keep]


# ======================
# Graceful Shutdown
# ======================

class GracefulKiller:
    def __init__(self):
        self.kill_now = False
        signal.signal(signal.SIGINT, self._exit)
        signal.signal(signal.SIGTERM, self._exit)

    def _exit(self, *_):
        self.kill_now = True


# ======================
# Main Real-time Loop
# ======================

def realtime_detection(cfg: Config) -> None:
    setup_logging(cfg.log_level)
    logging.info("Starting with config: %s", cfg)

    # Load model (Roboflow Inference / Inference Server SDK)
    model = get_model(model_id=cfg.model_id)

    # Try to discover class names if exposed by the model result
    class_names: Optional[Dict[int, str]] = None

    # Camera
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW if os.name == "nt" else 0)
    if not cap.isOpened():
        logging.error("Cannot open camera index %d", cfg.cam_index)
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
    cap.set(cv2.CAP_PROP_FPS, cfg.target_fps)

    # Annotators
    box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator(text_scale=0.6, text_thickness=1)

    # Optional tracking
    tracker = None
    if cfg.enable_tracking:
        try:
            tracker = sv.ByteTrack(
                track_thresh=cfg.bytetrack_track_thresh,
                track_buffer=cfg.bytetrack_track_buffer,
                match_thresh=0.8,
                frame_rate=cfg.target_fps,
                mot20=False,
            )
            logging.info("ByteTrack enabled")
        except Exception as e:
            logging.warning("ByteTrack unavailable, continuing without tracking: %s", e)
            tracker = None

    # HTTP uploader
    session = build_session(cfg)
    uploader = Uploader(cfg, session)
    uploader.start()

    killer = GracefulKiller()
    last_upload_time = 0.0
    last_uploaded_track_ids: set[int] = set()  # avoid re-uploading the same track immediately

    # Timing control
    frame_interval = 1.0 / max(cfg.target_fps, 1)
    last_frame_time = 0.0

    try:
        while not killer.kill_now:
            now = time.time()
            if now - last_frame_time < frame_interval:
                # simple FPS throttle (no busy wait)
                time.sleep(0.001)
                continue
            last_frame_time = now

            ok, frame = cap.read()
            if not ok or frame is None:
                logging.warning("Camera frame read failed, attempting to continue...")
                time.sleep(0.1)
                continue

            # Inference (avoid passing args that may not exist in your inference SDK)
            results = model.infer(frame)[0]  # raw result for supervision adapter
            if class_names is None:
                # Best-effort guess for class name mapping
                for key in ("class_names", "names", "class_map"):
                    if key in results and isinstance(results[key], (dict, list)):
                        if isinstance(results[key], list):
                            class_names = {i: n for i, n in enumerate(results[key])}
                        else:
                            class_names = {int(k): v for k, v in results[key].items()}
                        logging.info("Class names discovered: %s", class_names)
                        break

            dets = sv.Detections.from_inference(results)

            # Filtering
            dets = filter_detections_by_conf_and_area(
                dets,
                frame.shape,
                conf_thresh=cfg.conf_thresh,
                min_rel_area=cfg.min_box_rel_area,
            )

            # Tracking
            new_track_ids: List[int] = []
            if tracker is not None and len(dets) > 0:
                dets = tracker.update_with_detections(dets)
                # Identify new track IDs (not uploaded before)
                if dets.tracker_id is not None:
                    for tid in dets.tracker_id.tolist():
                        if tid not in last_uploaded_track_ids:
                            new_track_ids.append(tid)

            # Annotate
            labels = build_labels(dets, class_names)
            annotated = box_annotator.annotate(frame.copy(), dets)
            annotated = label_annotator.annotate(annotated, dets, labels=labels)

            # Overlay HUD (FPS & counts)
            fps = 1.0 / max((time.time() - now), 1e-6)
            count_text = f"Detections: {len(dets)}"
            fps_text = f"FPS: {fps:.1f}"
            cv2.putText(annotated, count_text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(annotated, fps_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Decide upload
            should_upload = False
            reason = ""
            if len(dets) > 0:
                if (time.time() - last_upload_time) >= cfg.upload_interval_s:
                    should_upload = True
                    reason = f"interval>={cfg.upload_interval_s}s"
                elif tracker is not None and len(new_track_ids) >= cfg.min_new_tracks_to_upload:
                    # If a truly new object appears, allow early upload
                    should_upload = True
                    reason = f"new_tracks>={cfg.min_new_tracks_to_upload}"

            if should_upload:
                # Encode JPEG
                encode_ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), cfg.jpeg_quality])
                if encode_ok:
                    detected_date = datetime.utcnow().isoformat() + "Z"
                    uploader.enqueue(buf.tobytes(), detected_date)
                    last_upload_time = time.time()
                    if tracker is not None and dets.tracker_id is not None:
                        last_uploaded_track_ids.update(dets.tracker_id.tolist())
                    logging.info("Snapshot queued for upload (%s).", reason)
                else:
                    logging.error("JPEG encoding failed, skipping upload.")

            # Show
            cv2.imshow(cfg.window_title, annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                logging.info("Quit signal from window")
                break

    except Exception as e:
        logging.exception("Fatal error in main loop: %s", e)
    finally:
        logging.info("Shutting down...")
        try:
            cap.release()
        except Exception:
            pass
        try:
            uploader.stop()
        except Exception:
            pass
        cv2.destroyAllWindows()


# =============
# CLI Entrypoint
# =============

def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Real-time detection & uploader")
    parser.add_argument("--api-url", type=str, help="POST endpoint for snapshots")
    parser.add_argument("--model-id", type=str, help="Inference model id")
    parser.add_argument("--cam-index", type=int, help="Camera index (default 0)")
    parser.add_argument("--width", type=int, help="Capture width")
    parser.add_argument("--height", type=int, help="Capture height")
    parser.add_argument("--fps", type=int, help="Target FPS")
    parser.add_argument("--conf", type=float, help="Confidence threshold [0-1]")
    parser.add_argument("--min-rel-area", type=float, help="Min relative bbox area (e.g. 0.0015)")
    parser.add_argument("--upload-interval", type=int, help="Seconds between forced uploads")
    parser.add_argument("--lat", type=float, help="Latitude to send with uploads")
    parser.add_argument("--lon", type=float, help="Longitude to send with uploads")
    parser.add_argument("--log-level", type=str, help="DEBUG, INFO, WARNING, ERROR")

    args = parser.parse_args()
    cfg = Config()
    if args.api_url: cfg.api_url = args.api_url
    if args.model_id: cfg.model_id = args.model_id
    if args.cam_index is not None: cfg.cam_index = args.cam_index
    if args.width: cfg.width = args.width
    if args.height: cfg.height = args.height
    if args.fps: cfg.target_fps = args.fps
    if args.conf is not None: cfg.conf_thresh = args.conf
    if args.min_rel_area is not None: cfg.min_box_rel_area = args.min_rel_area
    if args.upload_interval: cfg.upload_interval_s = args.upload_interval
    if args.lat is not None: cfg.latitude = args.lat
    if args.lon is not None: cfg.longitude = args.lon
    if args.log_level: cfg.log_level = args.log_level
    return cfg


if __name__ == "__main__":
    cfg = parse_args()
    realtime_detection(cfg)
