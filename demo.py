"""Video analytics demo with YOLOv8 segmentation, ByteTrack tracking, and optional
OpenAI VLM enrichment.

This script reads `input.mp4`, performs instance segmentation with YOLOv8, tracks
objects with ByteTrack, and renders annotated output to `demo_out.mp4`. Optionally,
it calls a Vision-Language Model (VLM) to attach short, structured descriptions to
tracked objects (e.g., dominant color, vehicle type/state, apparel).

Environment:
- Set `OPENAI_API_KEY` to enable VLM features (otherwise they are skipped).

Run this module as a script to process the default `input.mp4`.
"""

import os
import time
import base64
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from tqdm import tqdm
import torch
from collections import defaultdict, deque

try:
    from dotenv import load_dotenv  # optional
    load_dotenv()
except Exception:
    pass

# 3rd party ML libs
from ultralytics import YOLO
import supervision as sv


# ==============================
# Config knobs (edit as desired)
# ==============================
TARGET_W = 1280  # downscale width for speed; try 1920 if fast enough
FRAME_STRIDE = 1  # set 2 to process every other frame
MODEL = "yolov8n-seg.pt"  # fast; upgrade to "yolov8s-seg.pt" if stable

# VLM description controls (optional)
DESCRIBE_CLASSES = {"person", "car"}
MAX_CONCURRENT_DESCS = 3
DESC_COOLDOWN_S = 12

# Restrict detections to these classes (names). Synonyms handled below.
ALLOWED_CLASSES = {"person", "car", "truck", "scooter", "motorcycle", "bike"}

# VLM logging
VLM_DEBUG = True
VLM_VALIDATE_KEY = True  # perform a small test call at startup to confirm key works

# False-positive suppression around static street furniture
SUPPRESS_OVERLAP_CLASSES = {"bench", "dining table", "chair", "couch", "sofa", "table"}
SUPPRESS_OVERLAP_IOU = 0.25  # drop trucks that overlap benches/tables above this IoU
TRUCK_MIN_CONF = 0.60  # confidence floor for trucks
INPUT_PATH = "input.mp4"
OUTPUT_PATH = "demo_out.mp4"


# ==============================
# Optional OpenAI VLM client
# ==============================
_openai_client = None
_openai_validated = False


def _maybe_init_openai_client():
    """Initialize and cache the OpenAI client from OPENAI_API_KEY.

    Returns:
        object | None: New-style OpenAI client (Responses API), legacy client,
        or None if unavailable.
    """
    global _openai_client
    if _openai_client is not None:
        return _openai_client
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        if VLM_DEBUG:
            print("[VLM] OPENAI_API_KEY not set; VLM disabled.")
        return None
    # Sanitize key (strip smart quotes and raw quotes)
    api_key = _normalize_ascii(str(api_key)).strip().strip('"').strip("'")
    if VLM_DEBUG:
        masked = (api_key[:7] + "..." + api_key[-4:]) if len(api_key) >= 12 else "***"
        print(f"[VLM] API key loaded (masked): {masked}")
    try:
        # New-style OpenAI client (>=1.0)
        from openai import OpenAI  # type: ignore

        _openai_client = OpenAI(api_key=api_key)
        if VLM_DEBUG:
            print("[VLM] OpenAI client initialized (Responses API available).")
        return _openai_client
    except Exception:
        try:
            # Legacy client fallback
            import openai  # type: ignore

            openai.api_key = api_key
            _openai_client = openai
            if VLM_DEBUG:
                print("[VLM] Legacy OpenAI client initialized.")
            return _openai_client
        except Exception:
            if VLM_DEBUG:
                print("[VLM] Failed to initialize OpenAI client.")
            return None


def _validate_openai_key_once() -> bool:
    """Perform a tiny Responses call to verify the key. Returns True if OK."""
    global _openai_validated, _openai_client
    if _openai_validated:
        return True
    client = _maybe_init_openai_client()
    if client is None:
        return False
    try:
        from openai import OpenAI  # type: ignore

        if isinstance(client, OpenAI):
            # Minimal text-only request
            prompt = _normalize_ascii("ping")
            resp = client.responses.create(
                model="gpt-4o-mini",
                input=[{"role": "user", "content": [{"type": "input_text", "text": prompt}]}],
            )
            _ = getattr(resp, "id", None)
            if VLM_DEBUG:
                print("[VLM] Key validation OK (Responses API).")
            _openai_validated = True
            return True
        else:
            if VLM_DEBUG:
                print("[VLM] Key validation skipped (legacy client).")
            # We don't validate legacy client here
            _openai_validated = True
            return True
    except Exception as e:
        if VLM_DEBUG:
            print(f"[VLM] Key validation failed: {e}")
        # Disable client to avoid repeated failures
        _openai_client = None
        return False


def _encode_image_b64(image_bgr: np.ndarray) -> str:
    """Encode a BGR image as JPEG and return an ASCII base64 string.

    Raises:
        RuntimeError: If OpenCV fails to encode the image.
    """
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise RuntimeError("Failed to encode image for VLM")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _downscale_for_vlm(image_bgr: np.ndarray, max_side: int = 384) -> np.ndarray:
    """Downscale image so the longest side is at most max_side.

    Uses area interpolation when reducing size; returns the input if no
    downscaling is needed.
    """
    h, w = image_bgr.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h, w)))
    if scale < 1.0:
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        return cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return image_bgr


def _encode_image_b64_png(image_bgr: np.ndarray) -> str:
    """Encode a BGR image as PNG and return an ASCII base64 string.

    Raises:
        RuntimeError: If OpenCV fails to encode the image.
    """
    ok, buf = cv2.imencode(".png", image_bgr, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    if not ok:
        raise RuntimeError("Failed to encode image for VLM")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _normalize_ascii(text: str) -> str:
    """Normalize punctuation and ensure an ASCII-only string.

    Replaces common Unicode quotes/dashes/bullets and drops remaining
    non-ASCII characters.
    """
    # Replace common Unicode punctuation and symbols with ASCII equivalents
    replacements = {
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "–": "-",
        "—": "-",
        "≤": "<=",
        "≥": ">=",
        "×": "x",
        "•": "-",
        "…": "...",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    try:
        # Ensure ASCII by ignoring any remaining non-ASCII
        return text.encode("ascii", "ignore").decode("ascii")
    except Exception:
        return text


def describe_chip(image_bgr: np.ndarray, class_name: str):
    """Call VLM (Responses API) for a strict JSON description of visual attributes.

    Returns a dict with keys {primary_color, secondary_color, notable} or None on failure.
    """
    client = _maybe_init_openai_client()
    if client is None:
        return None

    prompt = (
        "Return ONLY valid JSON with keys {\"primary_color\",\"secondary_color\",\"type\",\"state\",\"make_model\",\"apparel\",\"notable\"}. "
        "Each value <= 3 words. If unsure use \"unknown\". "
        "If the object is a vehicle (car, truck, motorcycle, bicycle), set type (e.g., sedan, suv, pickup), state (e.g., parked, driving), and make_model (e.g., tesla, honda). "
        "If the object is a person, set apparel (e.g., black outfit, red jacket) and state (e.g., walking, standing). "
        "For non-applicable fields use \"unknown\". Do not wrap in code fences; no backticks; output raw JSON only."
    )
    prompt = _normalize_ascii(prompt)

    chip = _downscale_for_vlm(image_bgr, max_side=384)
    b64 = _encode_image_b64_png(chip)

    # Preferred: OpenAI Responses API
    try:
        from openai import OpenAI  # type: ignore

        if isinstance(client, OpenAI):
            data_url = f"data:image/png;base64,{b64}"
            if VLM_DEBUG:
                print(f"[VLM] Request start cls={_normalize_ascii(str(class_name))}")
                print(f"[VLM] Prompt (ascii): {prompt}")
            resp = client.responses.create(
                model="gpt-4o-mini",
                input=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": _normalize_ascii(f"Class: {class_name}. {prompt}")},
                            {"type": "input_image", "image_url": data_url},
                        ],
                    }
                ],
                temperature=0.0,
            )
            text = None
            try:
                text = resp.output_text
            except Exception:
                pass
            if not text:
                try:
                    parts = []
                    for out in getattr(resp, "output", []) or []:
                        for c in getattr(out, "content", []) or []:
                            t = getattr(c, "text", None)
                            if t:
                                parts.append(t)
                    text = "\n".join(parts)
                except Exception:
                    text = None
            if not text:
                if VLM_DEBUG:
                    print("[VLM] Empty response text")
                return None
            if VLM_DEBUG:
                print(f"[VLM] Raw text: {text}")
            # Robust JSON extraction: remove code fences or grab the JSON segment
            def _extract_json(text_in: str):
                t = text_in.strip()
                # Match ```json ... ``` blocks
                m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", t, flags=re.IGNORECASE)
                if m:
                    t = m.group(1).strip()
                # If still not plain, cut from first { to last }
                if not t.strip().startswith("{"):
                    start = t.find("{")
                    end = t.rfind("}")
                    if start != -1 and end != -1 and end > start:
                        t = t[start : end + 1]
                return t

            parsed = None
            try:
                parsed = json.loads(text)
            except Exception:
                try:
                    cleaned = _extract_json(text)
                    parsed = json.loads(cleaned)
                except Exception as e:
                    if VLM_DEBUG:
                        print(f"[VLM] JSON parse error after cleanup: {e}")
                    return None

            if not isinstance(parsed, dict):
                if VLM_DEBUG:
                    print("[VLM] Parsed JSON is not an object")
                return None

            result = {
                "primary_color": str(parsed.get("primary_color", "unknown")).strip()[:64],
                "secondary_color": str(parsed.get("secondary_color", "unknown")).strip()[:64],
                "type": str(parsed.get("type", "unknown")).strip()[:64],
                "state": str(parsed.get("state", "unknown")).strip()[:64],
                "make_model": str(parsed.get("make_model", "unknown")).strip()[:64],
                "apparel": str(parsed.get("apparel", "unknown")).strip()[:64],
                "notable": str(parsed.get("notable", "unknown")).strip()[:64],
            }
            if VLM_DEBUG:
                print(f"[VLM] Parsed attrs: {result}")
            return result
    except Exception as e:
        if VLM_DEBUG:
            print(f"[VLM] Responses API error: {e}")
        pass

    # Legacy fallback: return None if Responses API unavailable
    return None


def ensure_video_writer(path: str, fps: float, width: int, height: int) -> cv2.VideoWriter:
    """Create an MP4 writer (mp4v) with XVID fallback.

    Raises:
        RuntimeError: If both backends fail to open.
    Returns:
        cv2.VideoWriter: Opened video writer configured with fps and size.
    """
    # Try mp4v first
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (width, height))
    if writer is None or not writer.isOpened():
        # Fallback to XVID
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(path, fourcc, fps, (width, height))
    if writer is None or not writer.isOpened():
        raise RuntimeError("Failed to open VideoWriter with mp4v or XVID")
    return writer


def main():
    """Run the end-to-end video processing pipeline.

    - Reads frames from INPUT_PATH and resizes to TARGET_W
    - Runs YOLOv8 segmentation filtered to allowed classes
    - Tracks with ByteTrack; draws masks, labels, and motion trails
    - Schedules optional VLM descriptions for stable tracks
    - Writes annotated video to OUTPUT_PATH
    """
    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(f"Input video not found at {INPUT_PATH}")

    cap = cv2.VideoCapture(INPUT_PATH)
    if not cap.isOpened():
        raise RuntimeError("Failed to open input video")

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    scale = TARGET_W / float(src_w)
    out_w = int(round(src_w * scale))
    out_h = int(round(src_h * scale))

    writer = ensure_video_writer(OUTPUT_PATH, fps, out_w, out_h)

    # Benchmark/stat tracking
    processing_start = time.time()
    processing_end = None
    frames_read = 0
    frames_processed = 0  # frames where inference/tracking/annot were executed
    frames_written = 0
    infer_times = []
    track_times = []
    annotate_times = []
    total_detections = 0
    per_class_counts = defaultdict(int)
    sum_confidence = 0.0
    num_confidence = 0
    sum_active_tracks = 0
    max_active_tracks = 0
    vlm_scheduled_count = 0
    vlm_completed_count = 0

    # Best-effort codec string from writer
    writer_codec = None
    try:
        fourcc_val = int(writer.get(cv2.CAP_PROP_FOURCC) or 0)
        if fourcc_val:
            writer_codec = "".join(chr((fourcc_val >> (8 * i)) & 0xFF) for i in range(4))
    except Exception:
        writer_codec = None

    # Device selection & logging
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"CUDA available: {torch.cuda.is_available()} | device={device}")
    if torch.cuda.is_available():
        try:
            print(f"GPU: {torch.cuda.get_device_name(0)}")
        except Exception:
            pass

    # Validate OpenAI key (optional)
    if VLM_VALIDATE_KEY:
        ok = _validate_openai_key_once()
        print(f"OpenAI key valid: {bool(ok)}")

    # Load model
    model = YOLO(MODEL)
    class_id_to_name = model.model.names if hasattr(model, "model") else model.names
    try:
        model.to(device)
    except Exception:
        pass

    # Map allowed class names to model IDs, with simple synonyms
    synonyms = {
        "bike": "bicycle",
        "bikes": "bicycle",
        "pushbike": "bicycle",
        "scooter": "motorcycle",
    }
    normalized_allowed = set()
    for name in ALLOWED_CLASSES:
        key = name.strip().lower()
        normalized_allowed.add(synonyms.get(key, key))

    allowed_class_ids = set()
    resolved_names = []
    try:
        if isinstance(class_id_to_name, dict):
            for cid, cname in class_id_to_name.items():
                if str(cname).lower() in normalized_allowed:
                    allowed_class_ids.add(int(cid))
                    resolved_names.append(str(cname))
        elif isinstance(class_id_to_name, (list, tuple)):
            for cid, cname in enumerate(class_id_to_name):
                if str(cname).lower() in normalized_allowed:
                    allowed_class_ids.add(int(cid))
                    resolved_names.append(str(cname))
    except Exception:
        pass

    if allowed_class_ids:
        print(f"Restricting to classes: {sorted(resolved_names)} -> ids {sorted(allowed_class_ids)}")
    else:
        print("Warning: no allowed classes matched model names; proceeding without class filter.")

    # Tracker and annotators
    tracker = sv.ByteTrack()
    mask_annotator = sv.MaskAnnotator(opacity=0.35)
    label_annotator = sv.LabelAnnotator(text_scale=0.5, text_thickness=1)

    # Track history for visible trails
    track_history = defaultdict(lambda: deque(maxlen=64))  # track_id -> deque[(x, y)]
    last_seen_frame = {}

    def color_for_id(track_id: int) -> tuple:
        """Return a stable BGR color tuple derived from a track id."""
        # Stable bright-ish color per id
        r = (37 * track_id) % 255
        g = (17 * track_id + 64) % 255
        b = (29 * track_id + 128) % 255
        return int(b), int(g), int(r)  # BGR for OpenCV

    # VLM concurrency state
    vlm_executor = ThreadPoolExecutor(max_workers=MAX_CONCURRENT_DESCS)
    last_desc_time = {}  # track_id -> last time (sec)
    pending_tracks = set()  # track_ids currently in-flight
    track_attrs = {}  # track_id -> {primary_color, secondary_color, notable}
    pending_lock = threading.Lock()
    debug_logged_stability_skip = set()
    debug_logged_cooldown_skip = set()
    debug_logged_pending_skip = set()

    def maybe_schedule_description(track_id: int, class_name: str, crop_bgr: np.ndarray):
        nonlocal vlm_scheduled_count, vlm_completed_count
        """Throttle and schedule a VLM attribute request for a stable track.

        Ensures one in-flight request per track, enforces cooldown, and saves
        results to track_attrs on success.
        """
        now = time.time()
        # Only once per track if we already have attributes
        if track_id in track_attrs:
            if VLM_DEBUG and track_id not in debug_logged_pending_skip:
                print(f"[VLM] Track {track_id} already has attrs; skip")
                debug_logged_pending_skip.add(track_id)
            return
        # Basic stability: wait until the track has some history
        if len(track_history.get(track_id, [])) < 5:
            if VLM_DEBUG and track_id not in debug_logged_stability_skip:
                print(f"[VLM] Track {track_id} not stable yet; waiting")
                debug_logged_stability_skip.add(track_id)
            return
        # Cooldown guard in case of retries
        last_t = last_desc_time.get(track_id, 0.0)
        if (now - last_t) < float(DESC_COOLDOWN_S):
            if VLM_DEBUG and track_id not in debug_logged_cooldown_skip:
                print(f"[VLM] Track {track_id} on cooldown; skipping")
                debug_logged_cooldown_skip.add(track_id)
            return
        with pending_lock:
            if track_id in pending_tracks:
                if VLM_DEBUG:
                    print(f"[VLM] Track {track_id} request already pending")
                return
            pending_tracks.add(track_id)
            vlm_scheduled_count += 1
            if VLM_DEBUG:
                print(f"[VLM] Scheduling request for track {track_id} (class={class_name})")

        def task():
            try:
                data = describe_chip(crop_bgr, class_name)
                if data:
                    track_attrs[track_id] = data
                    vlm_completed_count += 1
                    if VLM_DEBUG:
                        print(f"[VLM] Stored attrs for track {track_id}: {data}")
                last_desc_time[track_id] = time.time()
            finally:
                with pending_lock:
                    pending_tracks.discard(track_id)
                    if VLM_DEBUG:
                        print(f"[VLM] Request finished for track {track_id}")

        vlm_executor.submit(task)

    pbar = tqdm(total=total_frames if total_frames > 0 else None, desc="Processing", unit="frame")
    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frames_read += 1
            frame_idx += 1
            # resize
            frame_resized = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

            if (FRAME_STRIDE > 1) and ((frame_idx - 1) % FRAME_STRIDE != 0):
                # passthrough unannotated on skipped frames
                writer.write(frame_resized)
                pbar.update(1)
                continue

            # Inference
            _t0 = time.time()
            result = model.predict(
                source=frame_resized,
                verbose=False,
                imgsz=max(out_w, out_h),
                device=device,
                classes=sorted(list(allowed_class_ids)) if allowed_class_ids else None,
            )[0]
            infer_times.append(time.time() - _t0)

            # Quick confirmation after first forward pass
            if torch.cuda.is_available() and frame_idx == 1:
                try:
                    mb = torch.cuda.memory_allocated(0) / (1024 ** 2)
                    print(f"CUDA memory allocated after first inference: {mb:.1f} MB")
                except Exception:
                    pass

            # Convert to supervision Detections
            detections = sv.Detections.from_ultralytics(result)

            # Fallback post-filter by allowed classes (in case the model ignored 'classes')
            if allowed_class_ids and detections.class_id is not None and len(detections) > 0:
                keep_idx = [i for i, c in enumerate(detections.class_id) if int(c) in allowed_class_ids]
                if len(keep_idx) != len(detections):
                    detections = detections[keep_idx]

            # Optional false-positive suppression: trucks overlapping benches/tables/chairs
            try:
                if len(detections) > 0 and SUPPRESS_OVERLAP_CLASSES:
                    # run a tiny second pass on furniture classes only (if model knows them)
                    suppress_names = set(SUPPRESS_OVERLAP_CLASSES)
                    suppress_ids = []
                    if isinstance(class_id_to_name, dict):
                        for cid, cname in class_id_to_name.items():
                            if str(cname).lower() in {s.lower() for s in suppress_names}:
                                suppress_ids.append(int(cid))
                    elif isinstance(class_id_to_name, (list, tuple)):
                        for cid, cname in enumerate(class_id_to_name):
                            if str(cname).lower() in {s.lower() for s in suppress_names}:
                                suppress_ids.append(int(cid))

                    furniture_det = None
                    if suppress_ids:
                        r2 = model.predict(
                            source=frame_resized,
                            verbose=False,
                            imgsz=max(out_w, out_h),
                            device=device,
                            classes=sorted(suppress_ids),
                        )[0]
                        furniture_det = sv.Detections.from_ultralytics(r2)

                    if furniture_det is not None and len(furniture_det) > 0:
                        # Compute IoU between trucks and furniture in xyxy space
                        truck_idx = [i for i, c in enumerate(detections.class_id) if int(c) in allowed_class_ids and str(class_id_to_name.get(int(c), c)).lower() == "truck"]
                        if truck_idx:
                            trucks_xyxy = np.array([detections.xyxy[i] for i in truck_idx])
                            furn_xyxy = furniture_det.xyxy if furniture_det.xyxy is not None else np.empty((0, 4))
                            if len(furn_xyxy) > 0:
                                ious = sv.box_iou(trucks_xyxy, furn_xyxy)  # shape [T, F]
                                drop_set = set()
                                for ti, row in enumerate(ious):
                                    if row.size and float(np.max(row)) >= float(SUPPRESS_OVERLAP_IOU):
                                        drop_set.add(truck_idx[ti])
                                if drop_set:
                                    keep = [i for i in range(len(detections)) if i not in drop_set]
                                    detections = detections[keep]

            except Exception:
                # Best effort; never break the run
                pass

            # Confidence floor for trucks
            try:
                if len(detections) > 0 and TRUCK_MIN_CONF is not None and detections.confidence is not None:
                    keep_idx = []
                    for i in range(len(detections)):
                        cid = int(detections.class_id[i]) if detections.class_id is not None else -1
                        cname = str(class_id_to_name.get(cid, cid)) if isinstance(class_id_to_name, dict) else str(cid)
                        if cname == "truck" and float(detections.confidence[i]) < float(TRUCK_MIN_CONF):
                            continue
                        keep_idx.append(i)
                    if len(keep_idx) != len(detections):
                        detections = detections[keep_idx]
            except Exception:
                pass

            # Track
            _tt0 = time.time()
            detections = tracker.update_with_detections(detections)
            track_times.append(time.time() - _tt0)

            # Build labels and optionally schedule VLM descriptions
            _ta0 = time.time()
            labels = []
            for i in range(len(detections)):
                xyxy = detections.xyxy[i].astype(int)
                class_id = int(detections.class_id[i]) if detections.class_id is not None else -1
                conf = float(detections.confidence[i]) if detections.confidence is not None else 0.0
                tid = detections.tracker_id[i] if detections.tracker_id is not None else None
                class_name = str(class_id_to_name.get(class_id, str(class_id))) if isinstance(class_id_to_name, dict) else str(class_id)

                # Stats: detection/class/confidence
                total_detections += 1
                per_class_counts[class_name] += 1
                if detections.confidence is not None:
                    sum_confidence += conf
                    num_confidence += 1

                desc_suffix = ""
                if tid is not None:
                    # Attach enriched text if available
                    if tid in track_attrs:
                        attrs = track_attrs[tid]
                        primary = attrs.get("primary_color", "unknown")
                        vtype = attrs.get("type", "unknown")
                        state = attrs.get("state", "unknown")
                        make_model = attrs.get("make_model", "unknown")
                        apparel = attrs.get("apparel", "unknown")
                        notable = attrs.get("notable", "unknown")

                        parts = []
                        # Vehicle-like description
                        if class_name in {"car", "truck", "motorcycle", "bicycle"}:
                            if primary != "unknown":
                                parts.append(primary)
                            if vtype != "unknown":
                                parts.append(vtype)
                            if state != "unknown":
                                parts.append(state)
                            if make_model != "unknown":
                                parts.append(make_model)
                            if not parts and notable != "unknown":
                                parts.append(notable)
                        else:
                            # Person/other
                            if apparel != "unknown":
                                parts.append(apparel)
                            if state != "unknown":
                                parts.append(state)
                            if not parts and primary != "unknown":
                                parts.append(primary)
                            if not parts and notable != "unknown":
                                parts.append(notable)

                        if parts:
                            desc_suffix = " (" + ", ".join(parts[:4]) + ")"
                    # Schedule VLM if not yet populated
                    x1, y1, x2, y2 = xyxy
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(out_w - 1, x2), min(out_h - 1, y2)
                    if (x2 > x1) and (y2 > y1):
                        crop_bgr = frame_resized[y1:y2, x1:x2].copy()
                        maybe_schedule_description(int(tid), class_name, crop_bgr)

                # Update history for trails
                if tid is not None:
                    x1, y1, x2, y2 = xyxy
                    cx = int(0.5 * (x1 + x2))
                    cy = int(0.5 * (y1 + y2))
                    track_history[int(tid)].append((cx, cy))
                    last_seen_frame[int(tid)] = frame_idx

                label = f"{class_name}{desc_suffix}"
                labels.append(label)

            # Overlays
            annotated = frame_resized.copy()
            if getattr(detections, "mask", None) is not None:
                annotated = mask_annotator.annotate(
                    scene=annotated,
                    detections=detections,
                )
            annotated = label_annotator.annotate(
                scene=annotated,
                detections=detections,
                labels=labels,
            )
            annotate_times.append(time.time() - _ta0)

            # Draw tracking trails
            for tid, points in track_history.items():
                if len(points) < 2:
                    continue
                color = color_for_id(tid)
                # Draw polyline for the trail
                pts = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(annotated, [pts], isClosed=False, color=color, thickness=2)
                # Draw a small circle at the latest position
                cx, cy = points[-1]
                cv2.circle(annotated, (cx, cy), 3, color, thickness=-1)

            # Prune stale tracks
            if frame_idx % 30 == 0 and last_seen_frame:
                stale = [tid for tid, f in last_seen_frame.items() if (frame_idx - f) > 120]
                for tid in stale:
                    last_seen_frame.pop(tid, None)
                    track_history.pop(tid, None)

            # Stats: tracks and frame counters
            active_tracks = 0
            try:
                if detections.tracker_id is not None:
                    active_tracks = int(np.sum([1 for t in detections.tracker_id if t is not None]))
            except Exception:
                active_tracks = 0
            sum_active_tracks += active_tracks
            if active_tracks > max_active_tracks:
                max_active_tracks = active_tracks
            frames_processed += 1

            # Write
            writer.write(annotated)
            frames_written += 1
            pbar.update(1)
        processing_end = time.time()
    finally:
        cap.release()
        writer.release()
        vlm_executor.shutdown(wait=False)
        pbar.close()

        # Benchmark summary
        try:
            wall_s = (processing_end - processing_start) if processing_end else 0.0
            eff_fps_processed = (frames_processed / wall_s) if wall_s > 0 else 0.0
            eff_fps_read = (frames_read / wall_s) if wall_s > 0 else 0.0
            avg_infer_ms = (sum(infer_times) / len(infer_times) * 1000.0) if infer_times else 0.0
            avg_track_ms = (sum(track_times) / len(track_times) * 1000.0) if track_times else 0.0
            avg_annot_ms = (sum(annotate_times) / len(annotate_times) * 1000.0) if annotate_times else 0.0
            avg_conf = (sum_confidence / max(1, num_confidence)) if num_confidence else 0.0
            avg_dets_per_frame = (total_detections / max(1, frames_processed)) if frames_processed else 0.0

            # Top classes
            top_classes = sorted(per_class_counts.items(), key=lambda kv: kv[1], reverse=True)
            top_classes_str = ", ".join([f"{k}:{v}" for k, v in top_classes[:5]]) if top_classes else "none"

            print("\n=== Benchmark Summary ===")
            print(f"Frames read: {frames_read} | processed: {frames_processed} | written: {frames_written}")
            print(f"Wall time: {wall_s:.2f}s | Effective FPS (processed): {eff_fps_processed:.2f} | (read): {eff_fps_read:.2f}")
            print(f"Stage timings (avg ms): infer={avg_infer_ms:.2f}, track={avg_track_ms:.2f}, annotate={avg_annot_ms:.2f}")
            print(f"Detections: total={total_detections} | avg/frame={avg_dets_per_frame:.2f} | avg conf={avg_conf:.3f}")
            print(f"Top classes: {top_classes_str}")
            print(f"Tracks: avg active/frame={ (sum_active_tracks / max(1, frames_processed)) :.2f} | max active={max_active_tracks}")
            print(f"Video out: {out_w}x{out_h} @ {fps:.2f} fps | codec={writer_codec or 'unknown'} | stride={FRAME_STRIDE}")
            print(f"VLM: scheduled={vlm_scheduled_count} | completed={vlm_completed_count}")
        except Exception:
            pass


if __name__ == "__main__":
    # Allow manual override via env
    # If you use a .env file, this was already loaded at import time.
    # Otherwise, you can set OPENAI_API_KEY via the shell before running.
    main()


