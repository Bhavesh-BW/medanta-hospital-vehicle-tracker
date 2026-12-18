"""Vehicle Tracker — continuous backend service for end-to-end vehicle journeys.
Runs on the GPU host next to objects-gpu/anpr-gpu. Owns:
  - device registry (camera stream + entry/exit/checkpoint role + ANPR toggle)
  - journey rules (visit gap, exit grace, passage correlation)
  - a continuous multi-stream ANPR collector (PP-OCRv3 + CRNN, same models as anpr-gpu)
  - vehicle_passage polling from the objects-gpu services for checkpoint cameras
  - per-plate journey computation: entry -> cameras seen -> dwell -> exit
Storage: SQLite at DB_PATH (mount a volume at /data).
Auth: X-Local-Vision-Key header, same shared key as the other vision services.
"""
import base64
import collections
import contextlib
import gzip
import hmac
import html
import json
import math
import os
import pathlib
import queue
import re
import socket
import sqlite3
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
os.environ.setdefault('OPENCV_FFMPEG_CAPTURE_OPTIONS', 'rtsp_transport;tcp')
import cv2
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parent
DIST_DIR = ROOT / 'dist'
KEY = os.environ.get('VISION_SERVICE_KEY', '')
MODELS = ROOT / '.vision-models'
import sys
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MODELS))
try:
    from lpd_yunet import LPD_YuNet
except Exception:
    LPD_YuNet = None

def _make_ort_session(model_path, warmup_shapes=None):
    """Create an ONNXRuntime InferenceSession preferring CUDAExecutionProvider with clean fallback."""
    if ort is None or not model_path or not pathlib.Path(model_path).is_file():
        return None, [], [], 'OpenCV-DNN'
    try:
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        avail = ort.get_available_providers()
        providers = [p for p in ('CUDAExecutionProvider', 'CPUExecutionProvider') if p in avail]
        if not providers:
            providers = ['CPUExecutionProvider']
        sess = ort.InferenceSession(str(model_path), opts, providers=providers)
        in_names = [i.name for i in sess.get_inputs()]
        out_names = [o.name for o in sess.get_outputs()]
        for shape_map in (warmup_shapes or ()):
            feed = {k: np.zeros(sh, dtype=np.float32) for k, sh in shape_map.items() if k in in_names}
            if feed:
                for _ in range(2):
                    sess.run(out_names, feed)
        prov = sess.get_providers()[0] if sess.get_providers() else 'CPUExecutionProvider'
        return sess, in_names, out_names, f"ONNXRuntime ({prov})"
    except Exception:
        return None, [], [], 'OpenCV-DNN'


if LPD_YuNet is not None:
    class MultiPlateYuNet(LPD_YuNet):
        """YuNet subclass with GPU ONNXRuntime execution when available, axis-aligned NMS, and cached priors."""
        def __init__(self, modelPath, inputSize=[320, 240], confThreshold=0.8, nmsThreshold=0.3, topK=5000, keepTopK=750, backendId=0, targetId=0):
            super().__init__(modelPath, inputSize=inputSize, confThreshold=confThreshold, nmsThreshold=nmsThreshold,
                             topK=topK, keepTopK=keepTopK, backendId=backendId, targetId=targetId)
            iw, ih = int(self.input_size[0]), int(self.input_size[1])
            self.ort_sess, self.ort_in_names, self.ort_out_names, self.engine_lbl = _make_ort_session(
                modelPath, warmup_shapes=[{'input': (1, 3, ih, iw)}]
            )
            self.ort_in_name = self.ort_in_names[0] if self.ort_in_names else None

        def setInputSize(self, inputSize):
            if tuple(self.input_size) == tuple(inputSize):
                return
            self.input_size = np.array(inputSize)
            self._priorGen()

        def infer(self, image):
            assert image.shape[0] == self.input_size[1]
            assert image.shape[1] == self.input_size[0]
            inputBlob = self._preprocess(image)
            if self.ort_sess is not None and self.ort_in_name is not None and tuple(self.input_size) == (320, 240):
                outs = self.ort_sess.run(self.output_names, {self.ort_in_name: inputBlob})
                outputBlob = [o[0] if (isinstance(o, np.ndarray) and o.ndim == 3 and o.shape[0] == 1) else o for o in outs]
            else:
                lock = getattr(self, '_cv_lock', None)
                if lock is None:
                    lock = threading.Lock()
                    self._cv_lock = lock
                with lock:
                    self.model.setInput(inputBlob)
                    outputBlob = self.model.forward(self.output_names)
            return self._postprocess(outputBlob)

        def _postprocess(self, blob):
            dets = self._decode(blob)
            pts = dets[:, :8].reshape(-1, 4, 2)
            x_min = pts[:, :, 0].min(axis=1)
            y_min = pts[:, :, 1].min(axis=1)
            bw = pts[:, :, 0].max(axis=1) - x_min
            bh = pts[:, :, 1].max(axis=1) - y_min
            bboxes = np.stack([x_min, y_min, bw, bh], axis=1).tolist()
            keepIdx = cv2.dnn.NMSBoxes(
                bboxes=bboxes,
                scores=dets[:, -1].tolist(),
                score_threshold=self.confidence_threshold,
                nms_threshold=self.nms_threshold,
                top_k=self.top_k
            )
            if len(keepIdx) > 0:
                keepIdx = np.array(keepIdx).reshape(-1)
                return dets[keepIdx][:self.keep_top_k]
            return np.empty(shape=(0, 9))
else:
    MultiPlateYuNet = None
LIVE_DB_PATH = os.environ.get('TRACKER_DB', str(ROOT / 'vehicle_tracker.db') if (os.name == 'nt' or not os.path.exists('/data')) else '/data/vehicle_tracker.db')
DEMO_DB_PATH = '/data/vehicle_tracker_demo.db' if os.path.exists('/data') else str(ROOT / 'vehicle_tracker_demo.db')
RECORDINGS_DIR = pathlib.Path('/data/recordings') if os.path.exists('/data/recordings') else (ROOT / 'recordings' if (ROOT / 'recordings').exists() else pathlib.Path(r"d:\Python Projects\recordings"))

def get_playlist(path_or_dir):
    if not path_or_dir:
        return []
    p = str(path_or_dir)
    if os.path.isdir(p):
        files = sorted([
            os.path.join(p, f) for f in os.listdir(p)
            if f.lower().endswith(('.mp4', '.avi', '.mkv', '.mov', '.ts'))
        ])
        if files:
            return files
    if not os.path.exists(p) and os.path.isdir(os.path.dirname(p)):
        parent = os.path.dirname(p)
        prefix = os.path.basename(p)
        matched = sorted([
            os.path.join(parent, f) for f in os.listdir(parent)
            if f.lower().startswith(prefix.lower()) and f.lower().endswith(('.mp4', '.avi', '.mkv', '.mov', '.ts'))
        ])
        if matched:
            return matched
    if os.path.isfile(p):
        return [p]
    return [p]

DEMO_VEHICLE_RECORDINGS = {
    'mgptz': str(RECORDINGS_DIR / "mgptz"),
    'mg_outside': str(RECORDINGS_DIR / "mg_outside"),
    'MgOutside': str(RECORDINGS_DIR / "mg_outside"),
    'exit_gate': str(RECORDINGS_DIR / "exit_gate"),
    'ExitGate': str(RECORDINGS_DIR / "exit_gate"),
    'egtmp': str(RECORDINGS_DIR / "egtmp"),
    'EgToMp': str(RECORDINGS_DIR / "egtmp"),
    'basement': str(RECORDINGS_DIR / "basement"),
    'basement_entry': str(RECORDINGS_DIR / "basement"),
}
DEFAULT_VEHICLE_DEVICES = [
    {'stream': 'mgptz', 'name': 'Main Gate PTZ (Entry)', 'role': 'entry', 'anpr': 1, 'url': ''},
    {'stream': 'mg_outside', 'name': 'Main Gate Outside (Inbound)', 'role': 'entry', 'anpr': 1, 'url': ''},
    {'stream': 'exit_gate', 'name': 'Exit Gate (Outbound)', 'role': 'exit', 'anpr': 1, 'url': ''},
    {'stream': 'egtmp', 'name': 'Exit Gate to Main Porch', 'role': 'checkpoint', 'anpr': 1, 'url': ''},
]
MODE_STATE_FILE = ROOT / "feed_mode.json"
CURRENT_FEED_MODE = 'live'
if os.path.exists(MODE_STATE_FILE):
    try:
        with open(MODE_STATE_FILE, 'r') as fp:
            CURRENT_FEED_MODE = json.load(fp).get('mode', 'live')
    except Exception:
        pass

DB_PATH = DEMO_DB_PATH if CURRENT_FEED_MODE == 'demo' else LIVE_DB_PATH
RTSP_BASE = os.environ.get('RTSP_BASE', 'rtsp://124.123.89.162:31554/live')
OBJECTS_URLS = [u.strip() for u in os.environ.get('OBJECTS_URLS', 'http://172.17.0.1:31012,http://172.17.0.1:31013').split(',') if u.strip()]
EMAIL_DISPATCH_URLS = [
    u.strip() for u in os.environ.get(
        'EMAIL_DISPATCH_URL',
        'http://172.17.0.1:31040/api/email/dispatch,http://127.0.0.1:31040/api/email/dispatch,http://124.123.89.162:31040/api/email/dispatch'
    ).split(',') if u.strip()
]

# IST Timezone helper (+05:30)
IST_OFFSET_SEC = int(5.5 * 3600)
IST_OFFSET_MS = int(5.5 * 3600 * 1000)

def to_ist_strftime(epoch_sec=None, fmt='%Y-%m-%d %H:%M:%S'):
    sec = epoch_sec if epoch_sec is not None else time.time()
    return time.strftime(fmt, time.gmtime(sec + IST_OFFSET_SEC))

def _resolve_win_spec(win_spec):
    """Resolve semantic window specification to live (from_ts, to_ts, has_to) bounds."""
    now_ms = int(time.time() * 1000)
    kind = win_spec[0]
    if kind == 'custom':
        _, f_ts, t_ts = win_spec
        return f_ts, (t_ts if t_ts is not None else now_ms), (t_ts is not None)
    if kind == 'all':
        return 0, now_ms, False
    if kind == 'today':
        now_sec = int(time.time())
        seconds_today_in_ist = (now_sec + IST_OFFSET_SEC) % 86400
        return (now_sec - seconds_today_in_ist) * 1000, now_ms, False
    hours_val = float(win_spec[1])
    return int(now_ms - hours_val * 3600000), now_ms, False

def _parse_window_with_key(query, default_hours='24', allow_all=False):
    now_ms = int(time.time() * 1000)
    from_q = query.get('from_ts', [None])[0]
    to_q = query.get('to_ts', [None])[0]
    hours_q = query.get('hours', [default_hours])[0]
    if from_q is not None:
        from_ts = max(0, int(float(from_q)))
        to_ts = int(float(to_q)) if to_q is not None else now_ms
        has_to = to_q is not None
        to_bucket = to_ts if has_to else (now_ms // 10000 * 10000)
        win_spec = ('custom', from_ts, to_bucket if has_to else None)
        is_heavy_win = (to_ts - from_ts) > 48 * 3600000
    elif allow_all and str(hours_q).lower() in ('all', '0'):
        from_ts = 0
        to_ts = now_ms
        has_to = False
        win_spec = ('all',)
        is_heavy_win = True
    elif str(hours_q).lower() == 'today':
        now_sec = int(time.time())
        seconds_today_in_ist = (now_sec + IST_OFFSET_SEC) % 86400
        from_ts = (now_sec - seconds_today_in_ist) * 1000
        to_ts = now_ms
        has_to = False
        win_spec = ('today',)
        is_heavy_win = False
    else:
        hours_val = min(720.0, max(0.25, float(hours_q)))
        from_ts = int(now_ms - hours_val * 3600000)
        to_ts = now_ms
        has_to = False
        win_spec = ('hours', round(hours_val, 4))
        is_heavy_win = hours_val >= 48.0
    return from_ts, to_ts, has_to, win_spec, is_heavy_win

def _parse_window_bounds(query, default_hours='24', allow_all=False):
    from_ts, to_ts, has_to, _, _ = _parse_window_with_key(query, default_hours=default_hours, allow_all=allow_all)
    return from_ts, to_ts, has_to
STREAM_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_-]{0,40}$')
ROLES = ('entry', 'exit', 'basement_entry', 'basement_exit', 'basement', 'porch', 'emergency', 'checkpoint')
GATE_DIRECTIONS = ('incoming', 'outgoing', 'basement_incoming', 'basement_outgoing')
COUNTABLE_ROLE_DIRECTION = {
    'entry': 'incoming',
    'exit': 'outgoing',
    'basement_entry': 'basement_incoming',
    'basement': 'basement_incoming',
    'basement_exit': 'basement_outgoing',
}
MIME_TYPES = {
    '.html': 'text/html; charset=utf-8',
    '.js': 'application/javascript; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.json': 'application/json',
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.svg': 'image/svg+xml',
    '.ico': 'image/x-icon',
    '.woff': 'font/woff',
    '.woff2': 'font/woff2',
}
ort = None
try:
    import importlib.metadata as _im
    _ort_ver = None
    for _pkg in ('onnxruntime-gpu', 'onnxruntime'):
        try:
            _v_str = _im.version(_pkg)
            _parts = [int(x) for x in _v_str.split('.')[:2] if x.isdigit()]
            if len(_parts) >= 2:
                _ort_ver = tuple(_parts[:2])
                break
        except Exception:
            continue
    if int(np.__version__.split('.')[0]) < 2 or (_ort_ver is not None and _ort_ver >= (1, 19)):
        import onnxruntime as ort
except Exception:
    ort = None
CHARSET = '0123456789abcdefghijklmnopqrstuvwxyz'
STRICT_RE = re.compile(r'^[a-z]{2}\d{1,2}[a-z]{1,3}\d{4}$')
TO_DIGIT = {'o': '0', 'q': '0', 'd': '0', 'i': '1', 'l': '1', 'j': '1', 'z': '2', 'e': '3', 'a': '4', 's': '5', 'g': '6', 't': '7', 'b': '8',
            'O': '0', 'Q': '0', 'D': '0', 'I': '1', 'L': '1', 'J': '1', 'Z': '2', 'E': '3', 'A': '4', 'S': '5', 'G': '6', 'T': '7', 'B': '8'}
TO_LETTER = {'0': 'O', '1': 'I', '2': 'Z', '3': 'E', '4': 'A', '5': 'S', '6': 'G', '7': 'T', '8': 'B'}
INDIAN_STATES = {'HR', 'DL', 'UP', 'MH', 'KA', 'PB', 'CH', 'UK', 'RJ', 'MP', 'GJ', 'WB', 'TN', 'KL', 'AP', 'TS', 'BR', 'JH', 'OD', 'AS', 'GA', 'JK', 'HP', 'TR', 'NL', 'MN', 'MZ', 'SK', 'BH'}
PRIORITY_STATES = ['HR', 'DL', 'UP', 'PB', 'CH', 'RJ', 'UK', 'MH']
COMMON_PREFIX_FIXES = {
    '11R': 'HR', 'IIR': 'HR', 'MR': 'HR', 'NR': 'HR', 'HB': 'HR', '1R': 'HR', 'IR': 'HR',
    '0L': 'DL', 'D1': 'DL', 'DI': 'DL', 'OL': 'DL', 'QL': 'DL', 'CL': 'DL',
    'VP': 'UP', 'OP': 'UP', 'LP': 'UP', '0P': 'UP', 'JP': 'UP',
    'P8': 'PB', 'R1': 'RJ', 'C11': 'CH'
}
GARBAGE_WORDS = [
    'exit', 'gate', 'entry', 'main', 'medanta', 'app', 'hospital',
    'outside', 'ptz', 'egtmp', 'speed', 'slow', 'stop', 'police',
    'traffic', 'parking', 'park', 'camera', 'caution', 'notice',
    'live', 'mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun',
    'kalka', 'gurgaon', 'delhi', 'porch', 'tower', 'block',
    'ambulance', 'emergency', 'helpline', 'contact', 'mobile', 'phone', 'dial'
]
_PHONE_PREFIX_RE = re.compile(r'^(?:PH|MOB|TEL|CALL|HELPLINE|TOLL|0124|1800|91\d{8,})', re.IGNORECASE)
def is_garbage_text(raw):
    if not raw:
        return True
    t = raw.lower()
    return any(bad in t for bad in GARBAGE_WORDS)
def is_watermark_zone(cx, cy, w, h):
    # Top 8% (timestamp bar: e.g. "11-12-2026 Thu 15:23:44")
    if cy < int(h * 0.08):
        return True
    # Very bottom edge strip (5%)
    if cy > int(h * 0.95):
        return True
    # Bottom-right corner label (where "Exit gate", "Main Gate Outside" is stamped)
    if cx > int(w * 0.75) and cy > int(h * 0.88):
        return True
    # Bottom-left corner label
    if cx < int(w * 0.22) and cy > int(h * 0.90):
        return True
    return False
def clean_indian_text(raw):
    if not raw:
        return ""
    t = re.sub(r'[^A-Za-z0-9]', '', raw).upper()
    if t.startswith('IND') and len(t) >= 11:
        t = t[3:]
    elif (t.startswith('I') or t.startswith('1')) and len(t) >= 10 and t[1:3] in INDIAN_STATES:
        t = t[1:]
    for pfx, fixed in COMMON_PREFIX_FIXES.items():
        if t.startswith(pfx):
            t = fixed + t[len(pfx):]
            break
    # Strip single leading edge/IND-hologram noise character (e.g. 'EHR55BF1916' -> 'HR55BF1916')
    if len(t) >= 9 and t[:2] not in INDIAN_STATES and t[1:3] in INDIAN_STATES:
        tail = t[-4:]
        if sum(ch.isdigit() or ch in TO_DIGIT for ch in tail) == 4:
            t = t[1:]
    return t
_STATE_LETTER_CONFUSABLES = {
    'H': set('MNKB'), 'D': set('OQ'), 'L': set('IU'), 'R': set('BPK'),
    'U': set('VO'), 'P': set('RFB'), 'B': set('RPD'), 'M': set('NHW'),
    'N': set('MH'), 'C': set('GO'), 'G': set('C'), 'J': set('I'),
    'K': set('XH'), 'A': set('H'), 'W': set('MV'),
}

def fix_plate(raw_text, ocr_conf=None):
    if is_garbage_text(raw_text):
        return None
    raw_alnum = re.sub(r'[^A-Za-z0-9]', '', str(raw_text or '')).upper()
    # Reject ambulance contact/helpline mobile numbers (e.g. PH9415215793, 9811456789, 7584201234, +91...)
    if not raw_alnum or _PHONE_PREFIX_RE.match(raw_alnum):
        return None
    text = clean_indian_text(raw_text)
    if is_garbage_text(text) or len(text) < 7 or len(text) > 11:
        return None
    # Every valid Indian plate has >=2 real letters and <=7 digits before digit-to-letter coercion;
    # pure 10-digit mobile numbers (even after partial OCR noise) fail this check immediately.
    alpha_cnt = sum(1 for ch in text if ch.isalpha())
    digit_cnt = sum(1 for ch in text if ch.isdigit())
    if alpha_cnt < 2 or digit_cnt > 7:
        return None
    if text[0].isdigit() and text[1].isdigit():
        return None

    fixes = 0
    # First 2 chars must be State letters
    s0 = TO_LETTER.get(text[0], text[0])
    s1 = TO_LETTER.get(text[1], text[1])
    if s0 != text[0]:
        fixes += 1
    if s1 != text[1]:
        fixes += 1
    if not (s0.isalpha() and s1.isalpha()):
        return None
    state = s0 + s1

    # Last 4 characters must be digits
    tail_chars = text[-4:]
    fixed_tail = []
    for ch in tail_chars:
        if ch.isdigit():
            fixed_tail.append(ch)
        elif ch in TO_DIGIT:
            fixed_tail.append(TO_DIGIT[ch])
            fixes += 1
        else:
            return None
    fixed_tail_str = ''.join(fixed_tail)

    if state not in INDIAN_STATES:
        # Strict single-char priority state recovery only on clear full plates
        if len(text) < 9 or (ocr_conf is not None and ocr_conf < 0.65) or fixes > 1:
            return None
        best_state, best_rank = None, -1
        for idx_p, s in enumerate(PRIORITY_STATES):
            match0 = (s[0] == s0)
            match1 = (s[1] == s1)
            if not (match0 or match1):
                continue
            rank = 2 if (
                (match0 and s1 in _STATE_LETTER_CONFUSABLES.get(s[1], ()))
                or (match1 and s0 in _STATE_LETTER_CONFUSABLES.get(s[0], ()))
            ) else 1
            if rank > best_rank:
                best_rank, best_state = rank, s
        if not best_state or (best_rank < 2 and ocr_conf is not None and ocr_conf < 0.75):
            return None
        state = best_state
        fixes += 1

    mid = text[2:-4]
    if not mid:
        return None

    # Determine RTO digits and Series letters
    rto = []
    if state == 'DL':
        if mid[0].isdigit():
            rto.append(mid[0])
        elif mid[0] in TO_DIGIT:
            rto.append(TO_DIGIT[mid[0]])
            fixes += 1
        else:
            return None
        start_idx = 1
        if len(mid) >= 2 and (mid[1].isdigit() or (mid[1] in TO_DIGIT and len(mid) >= 3 and mid[2].isalpha())):
            if mid[1].isdigit():
                rto.append(mid[1])
            else:
                rto.append(TO_DIGIT[mid[1]])
                fixes += 1
            start_idx = 2
    else:
        if mid[0].isdigit():
            rto.append(mid[0])
        elif mid[0] in TO_DIGIT:
            rto.append(TO_DIGIT[mid[0]])
            fixes += 1
        else:
            return None
        start_idx = 1
        if len(mid) >= 2 and (mid[1].isdigit() or (mid[1] in TO_DIGIT and len(mid) >= 3)):
            if mid[1].isdigit():
                rto.append(mid[1])
            else:
                rto.append(TO_DIGIT[mid[1]])
                fixes += 1
            start_idx = 2

    series = []
    for ch in mid[start_idx:]:
        if ch.isalpha():
            series.append(ch)
        elif ch in TO_LETTER:
            series.append(TO_LETTER[ch])
            fixes += 1
        else:
            return None
    if not series or len(series) > 3 or fixes > 4:
        return None

    candidate = state + ''.join(rto) + ''.join(series) + fixed_tail_str
    if 8 <= len(candidate) <= 10 and STRICT_RE.match(candidate.lower()):
        return candidate
    return None
cv2.setNumThreads(4)
VEHICLE_TYPES = ('car', 'bike', 'auto', 'ambulance')
_VC_CONFUSABLE = str.maketrans({'O': '0', 'Q': '0', 'I': '1', 'L': '1', 'Z': '2', 'S': '5', 'G': '6', 'B': '8'})

def normalize_vehicle_type(name):
    """Map model/legacy vehicle class names onto the 4 tracked security categories."""
    t = str(name or 'car').strip().lower()
    if t == 'ambulance':
        return 'ambulance'
    if t in ('auto', 'rickshaw', 'autorickshaw', 'three_wheeler'):
        return 'auto'
    if t in ('bike', 'motorcycle', 'motorbike', 'scooter', 'two_wheeler'):
        return 'bike'
    return 'car'

def normalize_gate_group(group, display=False):
    """Normalize optional gate/location group name so cameras monitoring one physical gate dedup cleanly."""
    clean = re.sub(r'\s+', ' ', str(group or '').strip())[:60]
    return clean if display else clean.lower()

def _rect_to_poly(rect):
    """Convert [x1, y1, x2, y2] rect into a 4-point closed polygon vertex list."""
    x1, y1, x2, y2 = [float(v) for v in rect[:4]]
    return [[round(x1, 4), round(y1, 4)], [round(x2, 4), round(y1, 4)], [round(x2, 4), round(y2, 4)], [round(x1, 4), round(y2, 4)]]

def normalize_zone_rect(raw):
    """Normalize a zone ([x1,y1,x2,y2] rect OR [[x,y],...] 3-20pt polygon) in 0..1 coordinates to JSON or ''."""
    if not raw:
        return ''
    try:
        vals = json.loads(raw) if isinstance(raw, str) else list(raw)
        if not isinstance(vals, (list, tuple)):
            return ''
        if len(vals) == 4 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            x1, y1, x2, y2 = [max(0.0, min(1.0, float(v))) for v in vals]
            x1, x2 = min(x1, x2), max(x1, x2)
            y1, y2 = min(y1, y2), max(y1, y2)
            if (x2 - x1) < 0.02 or (y2 - y1) < 0.02:
                return ''
            return json.dumps([round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)], separators=(',', ':'))
        if len(vals) < 3:
            return ''
        pts = []
        for p in vals[:20]:
            if isinstance(p, dict):
                px, py = p.get('x'), p.get('y')
            elif isinstance(p, (list, tuple)) and len(p) >= 2:
                px, py = p[0], p[1]
            else:
                return ''
            pts.append([round(max(0.0, min(1.0, float(px))), 4), round(max(0.0, min(1.0, float(py))), 4)])
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if (max(xs) - min(xs)) < 0.02 or (max(ys) - min(ys)) < 0.02:
            return ''
        return json.dumps(pts, separators=(',', ':'))
    except Exception:
        return ''

def parse_zone_polygon(raw):
    """Parse stored zone (rect or polygon) as a normalized [[x, y], ...] polygon or return None."""
    norm = normalize_zone_rect(raw)
    if not norm:
        return None
    try:
        vals = json.loads(norm)
        if isinstance(vals, list) and len(vals) == 4 and all(isinstance(v, (int, float)) for v in vals):
            return _rect_to_poly(vals)
        if isinstance(vals, list) and len(vals) >= 3:
            return vals
        return None
    except Exception:
        return None

def parse_zone_rect(raw):
    """Parse stored zone as [x1, y1, x2, y2] bounding rectangle (or rect) or return None."""
    norm = normalize_zone_rect(raw)
    if not norm:
        return None
    try:
        vals = json.loads(norm)
        if isinstance(vals, list) and len(vals) == 4 and all(isinstance(v, (int, float)) for v in vals):
            return vals
        if isinstance(vals, list) and len(vals) >= 3:
            xs = [float(p[0]) for p in vals]
            ys = [float(p[1]) for p in vals]
            return [round(min(xs), 4), round(min(ys), 4), round(max(xs), 4), round(max(ys), 4)]
        return None
    except Exception:
        return None

def normalize_master_zone(raw):
    """Normalize a polygon master zone to a JSON string of [[x, y], ...] in [0, 1] or ''."""
    if raw is None or raw == '':
        return ''
    pts = raw
    if isinstance(pts, str):
        s = pts.strip()
        if not s:
            return ''
        try:
            pts = json.loads(s)
        except Exception:
            return ''
    if not isinstance(pts, (list, tuple)) or len(pts) < 3:
        return ''
    norm_pts = []
    for p in pts[:20]:
        if isinstance(p, dict):
            px, py = p.get('x'), p.get('y')
        elif isinstance(p, (list, tuple)) and len(p) >= 2:
            px, py = p[0], p[1]
        else:
            return ''
        try:
            fx = round(max(0.0, min(1.0, float(px))), 4)
            fy = round(max(0.0, min(1.0, float(py))), 4)
        except Exception:
            return ''
        norm_pts.append([fx, fy])
    return json.dumps(norm_pts) if len(norm_pts) >= 3 else ''

def parse_master_zone(raw):
    """Parse stored normalized [[x, y], ...] master polygon or return None."""
    norm = normalize_master_zone(raw)
    if not norm:
        return None
    try:
        pts = json.loads(norm)
        return pts if isinstance(pts, list) and len(pts) >= 3 else None
    except Exception:
        return None

def _point_in_polygon(px, py, pts):
    """Ray-casting check for whether (px, py) lies inside or on polygon pts."""
    if not pts or len(pts) < 3:
        return True
    inside = False
    x1, y1 = pts[-1]
    for x2, y2 in pts:
        if (y2 > py) != (y1 > py):
            x_intersect = (x1 - x2) * (py - y2) / ((y1 - y2) if abs(y1 - y2) > 1e-12 else 1e-12) + x2
            if px <= x_intersect:
                inside = not inside
        x1, y1 = x2, y2
    return inside

def _point_in_master_zone(px, py, fw, fh, zone_pts):
    """Check if pixel point (px, py) falls inside normalized master polygon zone_pts."""
    if not zone_pts or len(zone_pts) < 3 or fw <= 0 or fh <= 0:
        return True
    return _point_in_polygon(float(px) / float(fw), float(py) / float(fh), zone_pts)

def _bbox_in_master_zone(bbox, fw, fh, zone_pts):
    """Check if vehicle ground-footprint (cx, y2 - 0.12*vh) or lower-bumper (cx, y2 - 0.04*vh) falls inside master zone_pts."""
    if not zone_pts or len(zone_pts) < 3 or fw <= 0 or fh <= 0:
        return True
    vx1, vy1, vx2, vy2 = bbox
    vh = max(1.0, float(vy2) - float(vy1))
    gx = ((float(vx1) + float(vx2)) * 0.5) / float(fw)
    gy = (float(vy2) - 0.12 * vh) / float(fh)
    if _point_in_polygon(gx, gy, zone_pts):
        return True
    gy_low = (float(vy2) - 0.04 * vh) / float(fh)
    return _point_in_polygon(gx, gy_low, zone_pts)

def parse_reserved_zones(raw):
    """Parse normalized list of reserved vehicle-type parking zones [{id,name,points,rect,allowed_types,grace_sec,enabled,email_to}]."""
    if not raw:
        return []
    try:
        items = json.loads(raw) if isinstance(raw, str) else list(raw)
        if not isinstance(items, list):
            return []
    except Exception:
        return []
    out = []
    seen_ids = set()
    for idx, item in enumerate(items[:12]):
        if not isinstance(item, dict):
            continue
        geom_raw = item.get('points') if item.get('points') else item.get('rect')
        points = parse_zone_polygon(geom_raw)
        if points is None:
            continue
        xs = [float(p[0]) for p in points]
        ys = [float(p[1]) for p in points]
        rect = [round(min(xs), 4), round(min(ys), 4), round(max(xs), 4), round(max(ys), 4)]
        raw_allowed = item.get('allowed_types')
        if raw_allowed is None and item.get('allowed_type'):
            raw_allowed = [item.get('allowed_type')]
        allowed = []
        for t in (raw_allowed or []):
            nt = normalize_vehicle_type(t)
            if nt in VEHICLE_TYPES and nt not in allowed:
                allowed.append(nt)
        if not allowed:
            continue
        raw_id = re.sub(r'[^A-Za-z0-9_-]', '', str(item.get('id') or ''))[:24] or f'rz_{idx + 1}'
        zid = raw_id
        suffix = 2
        while zid in seen_ids:
            zid = f'{raw_id[:20]}_{suffix}'
            suffix += 1
        seen_ids.add(zid)
        try:
            grace_sec = max(3, min(600, int(item.get('grace_sec', 15) if item.get('grace_sec') not in (None, '') else 15)))
        except Exception:
            grace_sec = 15
        zname = re.sub(r'\s+', ' ', str(item.get('name') or '').strip())[:48] or f'Zone {len(out) + 1}'
        zemail = str(item.get('email_to') or '').strip()[:240]
        out.append({
            'id': zid,
            'name': zname,
            'points': points,
            'rect': rect,
            'allowed_types': allowed,
            'grace_sec': grace_sec,
            'enabled': bool(item.get('enabled', True)),
            'email_to': zemail,
        })
    return out

def normalize_reserved_zones(raw):
    """Serialize validated reserved vehicle-type parking zones as compact JSON."""
    return json.dumps(parse_reserved_zones(raw), separators=(',', ':'))

DEFAULT_SPEED_CALIB = {
    'points': [[0.22, 0.52], [0.78, 0.52], [0.90, 0.92], [0.10, 0.92]],
    'length_m': 10.0,
    'width_m': 4.0,
}

def normalize_speed_calib(raw):
    """Normalize 4-point road calibration JSON {points:[[x,y]x4], length_m, width_m} or ''."""
    if not raw:
        return ''
    try:
        obj = json.loads(raw) if isinstance(raw, str) else dict(raw)
        if not isinstance(obj, dict):
            return ''
        pts = obj.get('points')
        if not isinstance(pts, (list, tuple)) or len(pts) != 4:
            return ''
        clean_pts = []
        for pt in pts:
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                return ''
            clean_pts.append([round(max(0.0, min(1.0, float(pt[0]))), 4), round(max(0.0, min(1.0, float(pt[1]))), 4)])
        # Reject collapsed polygon
        xs = [p[0] for p in clean_pts]
        ys = [p[1] for p in clean_pts]
        if (max(xs) - min(xs)) < 0.03 or (max(ys) - min(ys)) < 0.03:
            return ''
        length_m = round(max(1.0, min(200.0, float(obj.get('length_m', 10.0) or 10.0))), 2)
        width_m = round(max(1.0, min(100.0, float(obj.get('width_m', 4.0) or 4.0))), 2)
        return json.dumps({'points': clean_pts, 'length_m': length_m, 'width_m': width_m}, separators=(',', ':'))
    except Exception:
        return ''

def parse_speed_calib(raw):
    """Parse stored 4-point speed calibration dictionary or return None."""
    norm = normalize_speed_calib(raw)
    if not norm:
        return None
    try:
        return json.loads(norm)
    except Exception:
        return None

def format_duration_human(ms_val):
    """Format duration in milliseconds cleanly into d/h/m/s text."""
    sec = max(0, int((ms_val or 0) // 1000))
    days, rem = divmod(sec, 86400)
    hours, rem = divmod(rem, 3600)
    mins, secs = divmod(rem, 60)
    if days > 0:
        return f'{days}d {hours}h {mins}m'
    if hours > 0:
        return f'{hours}h {mins}m'
    if mins > 0:
        return f'{mins}m {secs}s'
    return f'{secs}s'

def _levenshtein_le_one(a, b):
    """Return True if Levenshtein edit distance between strings a and b is <= 1."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(1 for x, y in zip(a, b) if x != y) <= 1
    shorter, longer = (a, b) if la < lb else (b, a)
    i = j = skips = 0
    while i < len(shorter) and j < len(longer):
        if shorter[i] == longer[j]:
            i += 1
            j += 1
        else:
            skips += 1
            if skips > 1:
                return False
            j += 1
    return True

_CLEAN_PLATE_RE = re.compile(r'[^A-Z0-9]')

def _fast_confusable_1edit(na, nb):
    """Compare two already normalized confusable-translated plate keys allowing <= 1 edit."""
    if na == nb:
        return True
    la, lb = len(na), len(nb)
    if min(la, lb) < 7:
        return False
    if la == lb:
        return sum(1 for x, y in zip(na, nb) if x != y) <= 1
    if abs(la - lb) == 1 and (na[-3:] == nb[-3:] or na[:4] == nb[:4]):
        return _levenshtein_le_one(na, nb)
    return False

def _matches_plate_filter(visit_plates, chosen_plate, norm_filter, conf_filter):
    """Match full, confusable, or partial substring plate searches cleanly."""
    if not norm_filter:
        return True
    cands = list(visit_plates)
    if chosen_plate and chosen_plate not in visit_plates:
        cands.append(chosen_plate)
    for vp in cands:
        clean_vp = _CLEAN_PLATE_RE.sub('', str(vp or '').upper())
        if not clean_vp:
            continue
        if norm_filter in clean_vp or conf_filter in clean_vp.translate(_VC_CONFUSABLE):
            return True
        if len(norm_filter) >= 7 and are_plates_similar_vc(clean_vp, norm_filter, allow_single_edit=False):
            return True
    return False

def are_plates_similar_vc(p1, p2, allow_single_edit=False):
    """Compare plates tolerating OCR confusables and optional 1-char edit distance."""
    if not p1 or not p2:
        return False
    a = re.sub(r'[^A-Z0-9]', '', str(p1).upper())
    b = re.sub(r'[^A-Z0-9]', '', str(p2).upper())
    if not a or not b:
        return False
    if a == b:
        return True
    na, nb = a.translate(_VC_CONFUSABLE), b.translate(_VC_CONFUSABLE)
    if na == nb:
        return True
    if not allow_single_edit or min(len(na), len(nb)) < 7:
        return False
    if len(na) == len(nb):
        return sum(1 for x, y in zip(na, nb) if x != y) <= 1
    if abs(len(na) - len(nb)) == 1 and (na[-3:] == nb[-3:] or na[:4] == nb[:4]):
        return _levenshtein_le_one(na, nb)
    return False

def _merge_stream_csv(raw_csv, *extra_streams):
    """Build an ordered unique comma-separated camera stream list."""
    ordered = []
    seen = set()
    for token in str(raw_csv or '').split(',') + list(extra_streams):
        s = str(token or '').strip()
        if s and s not in seen:
            seen.add(s)
            ordered.append(s)
    return ','.join(ordered)

class VehicleDetector:
    """YOLO vehicle & license plate detector with dual-engine (ONNXRuntime / OpenCV-DNN)
    and automatic custom model detection (vehicle.onnx vs yolov8n.onnx)."""
    def __init__(self):
        candidate_paths = [
            ROOT / 'vehicle.onnx',
            pathlib.Path('/app/vehicle.onnx'),
            MODELS / 'vehicle.onnx',
            pathlib.Path('/app/yolov8n.onnx'),
            ROOT / 'yolov8n.onnx',
            MODELS / 'yolov8n.onnx',
            pathlib.Path('/app/.vision-models/yolov8n.onnx')
        ]
        model_path = next((p for p in candidate_paths if p.is_file()), None)
        if not model_path:
            raise FileNotFoundError("No vehicle model found (checked vehicle.onnx and yolov8n.onnx)")
        self.model_path = model_path
        self.sess, in_names, out_names, engine_lbl = _make_ort_session(
            model_path, warmup_shapes=[{'images': (1, 3, 640, 640)}, {'x': (1, 3, 640, 640)}]
        )
        self.use_ort = self.sess is not None
        self.net = None
        self.input_name = None
        self.output_name = None
        if self.use_ort:
            self.input_name = in_names[0]
            self.output_name = out_names[0]
            self.sess.run([self.output_name], {self.input_name: np.zeros((1, 3, 640, 640), dtype=np.float32)})
        else:
            self.net = cv2.dnn.readNet(str(model_path))
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)

        # Detect model type:
        # Custom 7-class v2 model: 0: car, 1: no_plate, 2: auto, 3: bike, 4: ambulance, 5: ambulance_siren, 6: ambulance_text
        # Custom 5-class v1 model: 0: car, 1: no_plate, 2: auto, 3: bike, 4: ambulance
        # COCO 80-class fallback: 2: car, 3: motorcycle, 5: bus, 7: truck
        self.is_custom = ('vehicle' in model_path.name.lower() and 'yolov8n' not in model_path.name.lower())
        self.num_classes = 5
        if self.use_ort:
            try:
                _probe = self.sess.run([self.output_name], {self.input_name: np.zeros((1, 3, 640, 640), dtype=np.float32)})[0]
                self.num_classes = int(min(_probe.shape[1], _probe.shape[2]) - 4)
            except Exception:
                self.num_classes = 7 if self.is_custom else 80
        else:
            try:
                _blob = cv2.dnn.blobFromImage(np.zeros((640, 640, 3), dtype=np.uint8), 1.0 / 255.0, (640, 640), swapRB=True, crop=False)
                with VehicleDetector._CV_DNN_LOCK:
                    self.net.setInput(_blob)
                    _probe = self.net.forward()
                self.num_classes = int(min(_probe.shape[1], _probe.shape[2]) - 4)
            except Exception:
                self.num_classes = 7 if self.is_custom else 80

        self.is_custom_7 = bool(self.is_custom and self.num_classes == 7)
        if self.is_custom_7:
            self.cls_names = {
                0: 'car', 1: 'no_plate', 2: 'auto', 3: 'bike',
                4: 'ambulance', 5: 'ambulance_siren', 6: 'ambulance_text'
            }
            self.v_cls = [0, 1, 2, 3, 4, 5, 6]
        elif self.is_custom:
            self.cls_names = {0: 'car', 1: 'no_plate', 2: 'auto', 3: 'bike', 4: 'ambulance'}
            self.v_cls = [0, 1, 2, 3, 4]
        else:
            self.cls_names = {2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}
            self.v_cls = [2, 3, 5, 7]

        cls_tag = f"{self.num_classes}-class" if self.is_custom else "COCO-80"
        print(f"[VehicleDetector] Successfully loaded: {model_path.name} ({cls_tag}, Engine: {engine_lbl})", flush=True)

    @staticmethod
    def _letterbox(frame, new_shape=(640, 640), color=(114, 114, 114)):
        """Resize keeping aspect ratio and pad to square (matches Ultralytics YOLO training preprocessing)."""
        h, w = frame.shape[:2]
        r = min(new_shape[0] / max(1, h), new_shape[1] / max(1, w))
        new_unpad = (max(1, int(round(w * r))), max(1, int(round(h * r))))
        dw = (new_shape[1] - new_unpad[0]) / 2.0
        dh = (new_shape[0] - new_unpad[1]) / 2.0
        img = cv2.resize(frame, new_unpad, interpolation=cv2.INTER_LINEAR) if (w, h) != new_unpad else frame
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        if top > 0 or bottom > 0 or left > 0 or right > 0:
            img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
        return img, r, dw, dh

    _CV_DNN_LOCK = threading.Lock()

    @staticmethod
    def _run_yolo_forward(frame, use_ort, sess, input_name, output_name, net):
        """Run 640x640 letterboxed YOLO forward pass via ONNXRuntime or OpenCV-DNN."""
        lb_img, r, dw, dh = VehicleDetector._letterbox(frame, (640, 640))
        if use_ort:
            rgb = cv2.cvtColor(lb_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            inp = np.transpose(rgb, (2, 0, 1))[None, ...]
            preds = sess.run([output_name], {input_name: inp})[0]
        else:
            blob = cv2.dnn.blobFromImage(lb_img, 1/255.0, (640, 640), swapRB=True, crop=False)
            with VehicleDetector._CV_DNN_LOCK:
                net.setInput(blob)
                preds = net.forward()
        return preds[0].T, r, dw, dh

    @staticmethod
    def _inspect_ambulance_livery(frame, bbox):
        """Return (is_amb_livery, white_frac, red_orange_frac, v75, sat_mean, pure_white_frac) for an ROI."""
        if frame is None or frame.size == 0 or not bbox or len(bbox) < 4:
            return False, 0.0, 0.0, 0.0, 0.0, 0.0
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        if bw <= 10 or bh <= 10:
            return False, 0.0, 0.0, 0.0, 0.0, 0.0
        rx1, rx2 = max(0, x1 + int(bw * 0.12)), min(w, x1 + int(bw * 0.88))
        ry1, ry2 = max(0, y1 + int(bh * 0.10)), min(h, y1 + int(bh * 0.78))
        body = frame[ry1:ry2, rx1:rx2]
        if body.size == 0:
            return False, 0.0, 0.0, 0.0, 0.0, 0.0
        hsv = cv2.cvtColor(body, cv2.COLOR_BGR2HSV)
        hc, sc, vc = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        v75 = float(np.percentile(vc, 75))
        sat_mean = float(np.mean(sc))
        pure_white_frac = float(np.mean((sc < 48) & (vc >= 175)))
        white_frac = float(np.mean((sc < 52) & (vc >= 155)))
        red_orange_frac = float(np.mean(((hc <= 16) | (hc >= 166)) & (sc >= 85) & (vc >= 85)))
        is_amb_livery = (red_orange_frac >= 0.10 and pure_white_frac >= 0.05) or (red_orange_frac >= 0.14 and white_frac >= 0.08)
        return is_amb_livery, white_frac, red_orange_frac, v75, sat_mean, pure_white_frac

    @staticmethod
    def _inspect_body_colors(frame, bbox):
        """Return (blue_green_frac, yellow_frac) on vehicle body ROI to catch blue/green autos vs yellow ambulances."""
        if frame is None or frame.size == 0 or not bbox or len(bbox) < 4:
            return 0.0, 0.0
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        if bw <= 10 or bh <= 10:
            return 0.0, 0.0
        rx1, rx2 = max(0, x1 + int(bw * 0.10)), min(w, x1 + int(bw * 0.90))
        ry1, ry2 = max(0, y1 + int(bh * 0.12)), min(h, y1 + int(bh * 0.85))
        body = frame[ry1:ry2, rx1:rx2]
        if body.size == 0:
            return 0.0, 0.0
        hsv = cv2.cvtColor(body, cv2.COLOR_BGR2HSV)
        hc, sc, vc = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        # Blue TVS e-autos (H: 90-135) and Green CNG autos (H: 40-89)
        blue_green_frac = float(np.mean((hc >= 40) & (hc <= 135) & (sc >= 55) & (vc >= 45)))
        # Bright yellow ambulance body (H: 18-36)
        yellow_frac = float(np.mean((hc >= 18) & (hc <= 36) & (sc >= 75) & (vc >= 110)))
        return blue_green_frac, yellow_frac

    def detect(self, frame, conf_thresh=0.25, ambient_p75=None):
        if frame is None or frame.size == 0:
            return []
        h, w = frame.shape[:2]
        out, r, dw, dh = self._run_yolo_forward(
            frame, self.use_ort, self.sess, self.input_name, self.output_name, self.net
        )

        boxes = out[:, :4]
        scores = out[:, 4:]

        is_custom_7 = (scores.shape[1] == 7)
        is_custom_5 = (scores.shape[1] == 5)
        is_custom_model = is_custom_7 or is_custom_5
        if is_custom_model:
            # Decode vehicle classes separately from 'no_plate' (1), 'ambulance_siren' (5), and 'ambulance_text' (6)
            # so plate/siren/text anchors cannot suppress vehicle bounding boxes in NMS.
            v_cls = [0, 2, 3, 4]
        else:
            v_cls = [2, 3, 5, 7]

        max_scores = np.max(scores[:, v_cls], axis=1)
        mask = max_scores >= conf_thresh

        results = []
        if np.any(mask):
            v_boxes = boxes[mask]
            filtered_scores = scores[mask]

            candidate_boxes = []
            scores_list = []
            v_cls_chosen = []
            cls_scores_list = []
            raw_amb_list = []
            amb_livery_cands = []
            for b, s_row in zip(v_boxes, filtered_scores):
                sub_idx = int(np.argmax(s_row[v_cls]))
                chosen_cid = v_cls[sub_idx]
                chosen_score = float(s_row[chosen_cid])
                v_probs = None
                raw_amb_s = 0.0
                is_livery_cand = False
                if is_custom_7:
                    car_s = float(s_row[0])
                    amb_s = float(s_row[4])
                    auto_s = float(s_row[2])
                    bike_s = float(s_row[3])
                    raw_amb_s = amb_s
                    v_probs = {'car': car_s, 'auto': auto_s, 'bike': bike_s, 'ambulance': amb_s}
                    # v2 YOLOv8s trained on 335 ambulances (95.7% recall, 89.8% prec, 0 auto/amb confusion):
                    # Trust direct ambulance calls cleanly while requiring a modest margin over car/auto.
                    amb_direct_ok = (amb_s >= 0.44 and amb_s >= car_s * 1.10 and amb_s >= auto_s * 1.25)
                    if chosen_cid == 4 and not amb_direct_ok:
                        chosen_cid = 0 if car_s >= auto_s else 2
                        chosen_score = max(float(s_row[chosen_cid]), amb_s * 0.80)
                        if chosen_cid == 0:
                            v_probs['car'] = max(car_s, chosen_score)
                        else:
                            v_probs['auto'] = max(auto_s, chosen_score)
                    elif chosen_cid in (2, 3) and ((chosen_score < 0.30 and car_s >= 0.18) or (car_s >= 0.22 and chosen_score < car_s * 1.15)):
                        spec_key = 'auto' if chosen_cid == 2 else 'bike'
                        chosen_cid = 0
                        chosen_score = max(car_s, chosen_score * 0.85)
                        v_probs['car'] = max(car_s, chosen_score)
                        v_probs[spec_key] = min(v_probs[spec_key], max(0.0, float(v_probs['car']) * 0.70))
                elif is_custom_5:
                    car_s = float(s_row[0])
                    amb_s = float(s_row[4])
                    auto_s = float(s_row[2])
                    bike_s = float(s_row[3])
                    raw_amb_s = amb_s
                    v_probs = {'car': car_s, 'auto': auto_s, 'bike': bike_s, 'ambulance': amb_s}
                    amb_strong = (amb_s >= 0.65 and amb_s >= car_s * 1.45 and amb_s >= auto_s * 1.45)
                    amb_livery_cand = (
                        not amb_strong
                        and chosen_cid == 4
                        and amb_s >= 0.38
                        and amb_s >= car_s * 1.30
                        and amb_s >= auto_s * 1.45
                    )
                    if amb_livery_cand:
                        is_livery_cand = True
                    elif chosen_cid == 4 and not amb_strong:
                        chosen_cid = 0
                        chosen_score = max(car_s, amb_s * 0.80)
                        v_probs['car'] = max(car_s, chosen_score)
                    elif chosen_cid in (2, 3) and ((chosen_score < 0.35 and car_s >= 0.15) or (car_s >= 0.20 and chosen_score < car_s * 1.25)):
                        spec_key = 'auto' if chosen_cid == 2 else 'bike'
                        chosen_cid = 0
                        chosen_score = max(car_s, chosen_score * 0.85)
                        v_probs['car'] = max(car_s, chosen_score)
                        v_probs[spec_key] = min(v_probs[spec_key], max(0.0, float(v_probs['car']) * 0.70))
                    if not amb_strong and not amb_livery_cand:
                        v_probs['ambulance'] = min(amb_s, max(0.0, float(v_probs['car']) * 0.50))
                else:
                    v_name = normalize_vehicle_type(self.cls_names.get(chosen_cid, 'car'))
                    v_probs = {v_name: chosen_score}

                cx, cy, bw, bh = b
                x1 = max(0, int(((cx - bw / 2.0) - dw) / r))
                y1 = max(0, int(((cy - bh / 2.0) - dh) / r))
                x2 = min(w, int(((cx + bw / 2.0) - dw) / r))
                y2 = min(h, int(((cy + bh / 2.0) - dh) / r))
                candidate_boxes.append([x1, y1, max(1, x2 - x1), max(1, y2 - y1)])
                scores_list.append(chosen_score)
                v_cls_chosen.append(chosen_cid)
                cls_scores_list.append(v_probs)
                raw_amb_list.append(raw_amb_s)
                amb_livery_cands.append(is_livery_cand)

            indices = cv2.dnn.NMSBoxes(candidate_boxes, scores_list, conf_thresh, 0.45)
            for i in indices:
                idx = i[0] if isinstance(i, (list, tuple, np.ndarray)) else i
                bx, by, bw, bh = candidate_boxes[idx]
                cid = v_cls_chosen[idx]
                score_val = scores_list[idx]
                cls_scores_val = cls_scores_list[idx]
                raw_amb_val = raw_amb_list[idx]
                livery_cand = amb_livery_cands[idx]
                amb_verified_flag = False
                if cid == 4 and frame is not None and bw > 10 and bh > 10:
                    if is_custom_7:
                        # Defer amb_verified strictly to Detector._rescue_verified_ambulances()
                        # so body-only backside autos/cars cannot bypass cue/color/multi-frame checks.
                        amb_verified_flag = False
                    else:
                        is_amb_livery, _, _, v_p75, sat_mean, pure_white_frac = self._inspect_ambulance_livery(frame, [bx, by, bx + bw, by + bh])
                        body_bright_min = min(130.0, max(58.0, float(ambient_p75) * 0.88)) if (ambient_p75 is not None and ambient_p75 < 125.0) else 130.0
                        is_dark_body = v_p75 < body_bright_min
                        if is_amb_livery and not is_dark_body:
                            amb_verified_flag = True
                            score_val = max(score_val, 0.72)
                            if cls_scores_val is not None:
                                cls_scores_val = dict(cls_scores_val)
                                cls_scores_val['ambulance'] = max(float(cls_scores_val.get('ambulance', 0.0)), float(score_val))
                        else:
                            is_saturated_auto_color = (not is_dark_body and is_custom_5 and v_p75 >= 135.0 and (ambient_p75 is None or ambient_p75 >= 100.0) and pure_white_frac < 0.14 and sat_mean >= 45.0)
                            if livery_cand or is_dark_body or is_saturated_auto_color:
                                demote_to_auto = False
                                if is_saturated_auto_color and cls_scores_val is not None and not livery_cand:
                                    auto_v = float(cls_scores_val.get('auto', 0.0))
                                    car_v = float(cls_scores_val.get('car', 0.0))
                                    demote_to_auto = (auto_v >= car_v and (auto_v >= 0.08 or (bw / max(1.0, float(bh))) < 1.15))
                                cid = 2 if demote_to_auto else 0
                                if livery_cand and cls_scores_val is not None:
                                    score_val = max(float(cls_scores_val.get('car', 0.0)), float(score_val) * 0.80)
                                if cls_scores_val is not None:
                                    cls_scores_val = dict(cls_scores_val)
                                    if demote_to_auto:
                                        cls_scores_val['auto'] = max(float(cls_scores_val.get('auto', 0.0)), float(score_val))
                                    else:
                                        cls_scores_val['car'] = max(float(cls_scores_val.get('car', 0.0)), float(score_val))
                                    cls_scores_val['ambulance'] = 0.0
                item = {
                    "bbox": [bx, by, bx + bw, by + bh],
                    "score": round(score_val, 3),
                    "cls": cid,
                    "name": self.cls_names.get(cid, 'vehicle')
                }
                if raw_amb_val > 0.0:
                    item["raw_amb"] = round(raw_amb_val, 3)
                if amb_verified_flag:
                    item["amb_verified"] = True
                if cls_scores_val is not None:
                    item["cls_scores"] = cls_scores_val
                results.append(item)

        # Preserve direct 'no_plate' predictions unchanged for ANPR Stage 1B
        if is_custom_model:
            p_scores = scores[:, 1]
            p_mask = p_scores >= conf_thresh
            if np.any(p_mask):
                p_cands, p_sc = [], []
                for b, ps in zip(boxes[p_mask], p_scores[p_mask]):
                    cx, cy, bw, bh = b
                    x1 = max(0, int(((cx - bw / 2.0) - dw) / r))
                    y1 = max(0, int(((cy - bh / 2.0) - dh) / r))
                    x2 = min(w, int(((cx + bw / 2.0) - dw) / r))
                    y2 = min(h, int(((cy + bh / 2.0) - dh) / r))
                    p_cands.append([x1, y1, max(1, x2 - x1), max(1, y2 - y1)])
                    p_sc.append(float(ps))
                for pi in cv2.dnn.NMSBoxes(p_cands, p_sc, conf_thresh, 0.45):
                    pidx = pi[0] if isinstance(pi, (list, tuple, np.ndarray)) else pi
                    bx, by, bw, bh = p_cands[pidx]
                    results.append({
                        "bbox": [bx, by, bx + bw, by + bh],
                        "score": round(p_sc[pidx], 3),
                        "cls": 1,
                        "name": "no_plate",
                    })

        # Decode v2 auxiliary ambulance cues (cls 5: ambulance_siren, cls 6: ambulance_text)
        if is_custom_7:
            for aux_cid, aux_name, aux_thresh in ((5, "ambulance_siren", 0.25), (6, "ambulance_text", 0.25)):
                a_scores = scores[:, aux_cid]
                a_mask = a_scores >= aux_thresh
                if np.any(a_mask):
                    a_cands, a_sc = [], []
                    for b, sc_v in zip(boxes[a_mask], a_scores[a_mask]):
                        cx, cy, bw, bh = b
                        x1 = max(0, int(((cx - bw / 2.0) - dw) / r))
                        y1 = max(0, int(((cy - bh / 2.0) - dh) / r))
                        x2 = min(w, int(((cx + bw / 2.0) - dw) / r))
                        y2 = min(h, int(((cy + bh / 2.0) - dh) / r))
                        a_cands.append([x1, y1, max(1, x2 - x1), max(1, y2 - y1)])
                        a_sc.append(float(sc_v))
                    for ai in cv2.dnn.NMSBoxes(a_cands, a_sc, aux_thresh, 0.45):
                        aidx = ai[0] if isinstance(ai, (list, tuple, np.ndarray)) else ai
                        bx, by, bw, bh = a_cands[aidx]
                        results.append({
                            "bbox": [bx, by, bx + bw, by + bh],
                            "score": round(a_sc[aidx], 3),
                            "cls": aux_cid,
                            "name": aux_name,
                        })

        # Suppress weak partial bumper/sub-box false positives wholly contained inside a high-confidence car
        if len(results) > 1:
            strong_cars = [it for it in results if it['cls'] == 0 and it['score'] >= 0.70]
            if strong_cars:
                kept = []
                for it in results:
                    if it['cls'] in (2, 3, 4) and it['score'] < 0.55:
                        sx1, sy1, sx2, sy2 = it['bbox']
                        s_area = max(1, (sx2 - sx1) * (sy2 - sy1))
                        contained = False
                        for c in strong_cars:
                            cx1, cy1, cx2, cy2 = c['bbox']
                            ix1, iy1 = max(sx1, cx1), max(sy1, cy1)
                            ix2, iy2 = min(sx2, cx2), min(sy2, cy2)
                            if ix2 > ix1 and iy2 > iy1 and ((ix2 - ix1) * (iy2 - iy1) / float(s_area)) >= 0.80:
                                contained = True
                                break
                        if contained:
                            continue
                    kept.append(it)
                results = kept
        return results
def _order_quad(pts):
    """Order any 4 polygon corners clockwise as [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    idx_y = np.argsort(pts[:, 1], kind='mergesort')
    top = pts[idx_y[:2]]
    bot = pts[idx_y[2:]]
    top = top[np.argsort(top[:, 0], kind='mergesort')]
    bot = bot[np.argsort(bot[:, 0], kind='mergesort')]
    return np.array([top[0], top[1], bot[1], bot[0]], dtype=np.float32)

class CocoPersonGuard:
    """Auxiliary COCO YOLOv8n pass to filter person-as-car false positives
    and recover distant/wide-angle vehicles missed by custom ANPR weights."""
    _PERSON_CLS = 0
    _VEH_CLS = (2, 3, 5, 7)
    _VEH_NAMES = {2: 'car', 3: 'bike', 5: 'car', 7: 'car'}

    def __init__(self):
        paths = [
            ROOT / 'yolov8n.onnx',
            MODELS / 'yolov8n.onnx',
            pathlib.Path('/app/yolov8n.onnx'),
            pathlib.Path('/app/.vision-models/yolov8n.onnx'),
        ]
        model_path = next((p for p in paths if p.is_file()), None)
        self.enabled = False
        if not model_path:
            return
        self.sess, in_names, out_names, engine_lbl = _make_ort_session(
            model_path, warmup_shapes=[{'images': (1, 3, 640, 640)}, {'x': (1, 3, 640, 640)}]
        )
        self.use_ort = self.sess is not None
        self.net = None
        self.input_name = None
        self.output_name = None
        if self.use_ort:
            self.input_name = in_names[0]
            self.output_name = out_names[0]
        else:
            self.input_name = None
            self.output_name = None
            self.net = cv2.dnn.readNet(str(model_path))
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.enabled = True
        print(f"[CocoPersonGuard] Loaded {model_path.name} ({engine_lbl}) for person/vehicle cross-check", flush=True)

    @staticmethod
    def _box_metrics(a, b):
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0, 0.0, 0.0
        inter = float((ix2 - ix1) * (iy2 - iy1))
        aa = max(1.0, float((a[2] - a[0]) * (a[3] - a[1])))
        ab = max(1.0, float((b[2] - b[0]) * (b[3] - b[1])))
        return inter / max(1.0, aa + ab - inter), inter / aa, inter / min(aa, ab)

    @staticmethod
    def _decode_nms(boxes, scores, cls_ids, conf_thresh, r, dw, dh, w, h, name_map):
        cls_list = list(cls_ids)
        max_s = np.max(scores[:, cls_list], axis=1)
        mask = max_s >= conf_thresh
        if not np.any(mask):
            return []
        cand, sc, chosen = [], [], []
        for b, row in zip(boxes[mask], scores[mask]):
            sub_idx = int(np.argmax(row[cls_list]))
            cid = cls_list[sub_idx]
            cx, cy, bw, bh = b
            x1 = max(0, int(((cx - bw / 2.0) - dw) / r))
            y1 = max(0, int(((cy - bh / 2.0) - dh) / r))
            x2 = min(w, int(((cx + bw / 2.0) - dw) / r))
            y2 = min(h, int(((cy + bh / 2.0) - dh) / r))
            cand.append([x1, y1, max(1, x2 - x1), max(1, y2 - y1)])
            sc.append(float(row[cid]))
            chosen.append(cid)
        idx = cv2.dnn.NMSBoxes(cand, sc, conf_thresh, 0.45)
        out = []
        for i in idx:
            j = i[0] if isinstance(i, (list, tuple, np.ndarray)) else i
            x, y, bw, bh = cand[j]
            cid = chosen[j]
            out.append({
                'bbox': [x, y, x + bw, y + bh],
                'score': round(sc[j], 3),
                'cls': 3 if cid == 3 else 0,
                'coco_cid': cid,
                'name': name_map[cid],
            })
        return out

    def _scan_coco(self, frame):
        h, w = frame.shape[:2]
        out, r, dw, dh = VehicleDetector._run_yolo_forward(
            frame, self.use_ort, self.sess, self.input_name, self.output_name, self.net
        )
        boxes = out[:, :4]
        scores = out[:, 4:]
        if scores.shape[1] < 10:
            return [], [], []
        persons = self._decode_nms(boxes, scores, (self._PERSON_CLS,), 0.25, r, dw, dh, w, h, {0: 'person'})
        coco_v = self._decode_nms(boxes, scores, self._VEH_CLS, 0.25, r, dw, dh, w, h, self._VEH_NAMES)

        p_scores = scores[:, self._PERSON_CLS]
        cv_scores = np.max(scores[:, list(self._VEH_CLS)], axis=1)
        raw_mask = np.maximum(p_scores, cv_scores) >= 0.08
        raw_pairs = []
        for b, ps, cvs in zip(boxes[raw_mask], p_scores[raw_mask], cv_scores[raw_mask]):
            cx, cy, bw, bh = b
            x1 = max(0, int(((cx - bw / 2.0) - dw) / r))
            y1 = max(0, int(((cy - bh / 2.0) - dh) / r))
            x2 = min(w, int(((cx + bw / 2.0) - dw) / r))
            y2 = min(h, int(((cy + bh / 2.0) - dh) / r))
            raw_pairs.append(([x1, y1, x2, y2], float(ps), float(cvs)))
        return persons, coco_v, raw_pairs

    def _is_person_false_positive(self, v, persons, coco_v, raw_pairs):
        vb = v['bbox']
        bw = max(1.0, float(vb[2] - vb[0]))
        bh = max(1.0, float(vb[3] - vb[1]))
        aspect = bw / bh
        v_score = float(v.get('score', 0.0))

        max_cv = 0.0
        for cv_det in coco_v:
            iv, cov_v, _ = self._box_metrics(vb, cv_det['bbox'])
            if iv >= 0.30 or cov_v >= 0.50:
                max_cv = max(max_cv, cv_det['score'])
        if max_cv >= 0.30:
            return False

        max_p_iou, total_p_cov, max_p_score = 0.0, 0.0, 0.0
        for p in persons:
            ip, cov_v, _ = self._box_metrics(vb, p['bbox'])
            if ip > 0 or cov_v > 0:
                total_p_cov = min(1.0, total_p_cov + cov_v)
                max_p_iou = max(max_p_iou, ip)
                if cov_v >= 0.30 or ip >= 0.25:
                    max_p_score = max(max_p_score, p['score'])

        raw_p, raw_cv, raw_p_cov = 0.0, 0.0, 0.0
        for rb, ps, cvs in raw_pairs:
            iv, cov_v, _ = self._box_metrics(vb, rb)
            if iv >= 0.25 or cov_v >= 0.40:
                raw_p = max(raw_p, ps)
                raw_cv = max(raw_cv, cvs)
                if ps >= 0.08 and cvs < 0.08:
                    raw_p_cov = max(raw_p_cov, cov_v)

        if v.get('name') == 'bike':
            if max_cv >= 0.18 or raw_cv >= 0.12 or (v_score >= 0.68 and aspect >= 0.68 and total_p_cov < 0.75):
                return False
            if max_p_score >= 0.28 and (max_p_iou >= 0.30 or total_p_cov >= 0.45):
                return True
            if raw_cv < 0.08 and ((raw_p >= 0.10 and raw_p >= raw_cv * 2.0) or (total_p_cov + raw_p_cov) >= 0.45):
                return True
            return False

        if aspect >= 1.15 and v_score >= 0.25:
            # Wide vehicle boxes overlapped at one edge by a guard or post (cov ~0.30) must stay intact
            if total_p_cov >= 0.48 or (max_p_score >= 0.42 and (max_p_iou >= 0.36 or total_p_cov >= 0.42)):
                return True
            if v_score < 0.55 and raw_p >= 0.18 and raw_cv < 0.06 and (total_p_cov >= 0.42 or raw_p_cov >= 0.45):
                return True
            return False

        if max_p_score >= 0.28 and (max_p_iou >= 0.30 or total_p_cov >= 0.45):
            return True
        if v_score < 0.70 and raw_p >= 0.10 and raw_cv < 0.10 and raw_p >= raw_cv * 2.0:
            return True
        return False

    def filter_and_merge(self, vehicles, frame, include_coco_vehicles=False):
        if not self.enabled or frame is None or frame.size == 0:
            return vehicles
        if not vehicles and not include_coco_vehicles:
            return vehicles
        fh, fw = frame.shape[:2]
        frame_area = max(1.0, float(fw * fh))
        persons, coco_v, raw_pairs = self._scan_coco(frame)
        kept = [v for v in vehicles if not self._is_person_false_positive(v, persons, coco_v, raw_pairs)]
        for kv in kept:
            if kv.get('name') != 'car' or 'coco_cid' in kv:
                continue
            for cv_det in coco_v:
                m = self._box_metrics(kv['bbox'], cv_det['bbox'])
                if m[0] >= 0.45 or m[1] >= 0.65:
                    kv['coco_cid'] = cv_det.get('coco_cid')
                    break
        if not include_coco_vehicles:
            return kept
        for cv_det in coco_v:
            cb = cv_det['bbox']
            cw, ch = cb[2] - cb[0], cb[3] - cb[1]
            c_area = max(1, cw * ch)
            min_coco_s = 0.26 if cv_det.get('name') == 'bike' else 0.27
            if cv_det['score'] < min_coco_s or cw < 22 or ch < 20 or c_area < 550:
                continue
            if is_watermark_zone(int((cb[0] + cb[2]) * 0.5), int((cb[1] + cb[3]) * 0.5), fw, fh):
                continue
            # Reject top-edge ceiling/pillar hallucinations at moderate COCO confidence
            if cb[1] <= 4 and (c_area / frame_area) >= 0.045 and cv_det['score'] < 0.55:
                continue
            if self._is_person_false_positive(cv_det, persons, coco_v, raw_pairs):
                continue
            if any((lambda m: m[0] >= 0.30 or m[2] >= 0.60)(self._box_metrics(cb, kv['bbox'])) for kv in kept):
                continue
            recovered = dict(cv_det)
            recovered['cls_scores'] = {cv_det['name']: cv_det['score']}
            kept.append(recovered)
        return kept


class AmbulanceClassifier:
    """Secondary 2-class YOLOv8n-cls verifier (ambulance vs not_ambulance) running only on car/ambulance crops."""

    def __init__(self):
        candidate_paths = [
            ROOT / 'ambulance_cls.onnx',
            pathlib.Path('/app/ambulance_cls.onnx'),
            MODELS / 'ambulance_cls.onnx',
            pathlib.Path('/app/.vision-models/ambulance_cls.onnx'),
        ]
        model_path = next((p for p in candidate_paths if p.is_file()), None)
        self.model_path = model_path
        self.enabled = False
        self.sess = None
        self.net = None
        self.input_name = None
        self.output_name = None
        self.engine_lbl = 'None'
        if not model_path:
            print("[AmbulanceClassifier] ambulance_cls.onnx not found; using legacy HSV+OCR verifier", flush=True)
            return
        sess, in_names, out_names, engine_lbl = _make_ort_session(
            model_path, warmup_shapes=[{'images': (1, 3, 224, 224)}]
        )
        if sess is not None and in_names and out_names:
            self.sess = sess
            self.input_name = in_names[0]
            self.output_name = out_names[0]
            self.enabled = True
            self.engine_lbl = engine_lbl
        else:
            try:
                self.net = cv2.dnn.readNetFromONNX(str(model_path))
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                self.enabled = True
                self.engine_lbl = 'OpenCV-DNN'
            except Exception as exc:
                print(f"[AmbulanceClassifier] Load warning ({model_path.name}): {exc}", flush=True)
                return
        print(f"[AmbulanceClassifier] Successfully loaded: {model_path.name} (Engine: {self.engine_lbl})", flush=True)

    def _infer_224(self, bgr_224):
        if self.sess is not None:
            rgb = cv2.cvtColor(bgr_224, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
            inp = np.transpose(rgb, (2, 0, 1))[None, ...]
            out = self.sess.run([self.output_name], {self.input_name: inp})[0][0]
        else:
            blob = cv2.dnn.blobFromImage(bgr_224, 1.0 / 255.0, (224, 224), swapRB=True, crop=False)
            with VehicleDetector._CV_DNN_LOCK:
                self.net.setInput(blob)
                out = self.net.forward()[0]
        p0, p1 = float(out[0]), float(out[1])
        if p0 < 0.0 or p1 < 0.0 or abs(p0 + p1 - 1.0) > 0.05:
            mx = max(p0, p1)
            e0, e1 = math.exp(p0 - mx), math.exp(p1 - mx)
            denom = e0 + e1
            p0 = e0 / denom if denom > 0.0 else 0.0
        return float(np.clip(p0, 0.0, 1.0))

    def predict(self, frame, bbox):
        """Return P(ambulance) in [0, 1] using padded crop matching YOLOv8n-cls training preprocessing."""
        if not self.enabled or frame is None or frame.size == 0 or not bbox or len(bbox) < 4:
            return 0.0
        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        pad_t = max(15, min(28, int(round(bh * 0.06))))
        crop = frame[max(0, y1 - pad_t):min(fh, y2 + 15), max(0, x1 - 15):min(fw, x2 + 15)]
        if crop is None or crop.size == 0:
            return 0.0
        ch, cw = crop.shape[:2]
        if ch < 24 or cw < 24:
            return 0.0
        m = min(ch, cw)
        y0, x0 = (ch - m) // 2, (cw - m) // 2
        cc_224 = cv2.resize(crop[y0:y0 + m, x0:x0 + m], (224, 224), interpolation=cv2.INTER_LINEAR)
        p_cc = self._infer_224(cc_224)
        aspect_max = max(cw, ch) / max(1.0, float(min(cw, ch)))
        if p_cc < 0.35 and aspect_max < 1.65:
            return p_cc
        rz_224 = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR)
        p_rz = self._infer_224(rz_224)
        if (cw / max(1.0, float(ch))) >= 1.65 and p_rz >= 0.85 and p_cc >= 0.25:
            return 0.35 * p_cc + 0.65 * p_rz
        return 0.55 * p_cc + 0.45 * p_rz


class Detector:
    """Multi-stage Hybrid ANPR Pipeline:
       Stage 1: YOLOv8 detects vehicles and direct plates across the full frame.
       Stage 1B: Direct plates from custom YOLO vehicle model (class 'no_plate').
       Stage 2A: Dedicated YuNet License Plate Detector (LPD) across all unmatched vehicles.
       Stage 2B: DBNet text region fallback on foreground vehicles if YuNet misses.
       Stage 3: High-resolution PP-OCRv4 recognition with corner ordering & 2-line support."""
    def __init__(self):
        self.vehicle_detector = VehicleDetector()
        self.coco_guard = CocoPersonGuard() if self.vehicle_detector.is_custom else None
        # Unified 7-class vehicle.onnx v2 replaces standalone ambulance_cls.onnx
        self.ambulance_classifier = None
        self.db_input_size = 480

        # 1. DBNet text detector (fallback) — GPU ONNXRuntime with OpenCV-DNN fallback
        db_path = MODELS / 'text_detection_en_ppocrv3_2023may.onnx'
        self.db_mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        self.db_scale = (1.0 / 255.0 / np.array([0.229, 0.224, 0.225], dtype=np.float32)).astype(np.float32)
        self.db_ort_sess, db_in, db_out, db_eng = _make_ort_session(
            db_path, warmup_shapes=[{'x': (1, 3, self.db_input_size, self.db_input_size)}]
        )
        self.db_ort_in = db_in[0] if db_in else None
        self.db_ort_out = db_out[0] if db_out else None
        self.detector = None
        if self.db_ort_sess is None:
            self.detector = cv2.dnn_TextDetectionModel_DB(cv2.dnn.readNet(str(db_path)))
            self.detector.setBinaryThreshold(0.25)
            self.detector.setPolygonThreshold(0.40)
            self.detector.setUnclipRatio(1.8)
            self.detector.setMaxCandidates(200)
            self.detector.setInputSize((self.db_input_size, self.db_input_size))
            self.detector.setInputMean((123.675, 116.28, 103.53))
            self.detector.setInputScale(1.0 / 255.0 / np.array([0.229, 0.224, 0.225]))

        # 2. Dedicated YuNet License Plate Detector (GPU ONNXRuntime when available)
        yunet_path = MODELS / 'license_plate_detection_lpd_yunet_2023mar.onnx'
        self.plate_detector = None
        yunet_cls = MultiPlateYuNet or LPD_YuNet
        yn_eng = 'None'
        if yunet_cls is not None and yunet_path.is_file():
            try:
                self.plate_detector = yunet_cls(modelPath=str(yunet_path), inputSize=[320, 240], confThreshold=0.22)
                yn_eng = getattr(self.plate_detector, 'engine_lbl', 'OpenCV-DNN')
                print(f"[Detector] Successfully loaded YuNet License Plate Detector (Engine: {yn_eng})", flush=True)
            except Exception as e:
                print(f"[Detector] YuNet init notice: {e}")

        # 3. High-Accuracy PP-OCRv4 Character Recognizer (GPU ONNXRuntime when available)
        ppocr_path = MODELS / 'en_PP-OCRv4_rec.onnx'
        dict_path = MODELS / 'en_dict.txt'
        self.use_ppocrv4 = False
        self.recognizer_v4_ort = None
        self.recognizer_v4 = None
        ocr_eng = 'None'
        if ppocr_path.is_file() and dict_path.is_file():
            try:
                with open(dict_path, 'r', encoding='utf-8') as f:
                    lines = [line.strip('\r\n') for line in f.readlines()]
                self.ppocr_chars = ['blank'] + lines + [' ']
                self.recognizer_v4_ort, o_in, o_out, ocr_eng = _make_ort_session(
                    ppocr_path, warmup_shapes=[{'x': (1, 3, 48, 320)}]
                )
                if self.recognizer_v4_ort is not None:
                    self.recognizer_v4_in = o_in[0]
                    self.recognizer_v4_out = o_out[0]
                else:
                    self.recognizer_v4 = cv2.dnn.readNet(str(ppocr_path))
                self.use_ppocrv4 = True
                print(f"[Detector] Successfully loaded PP-OCRv4 recognition engine (Engine: {ocr_eng})", flush=True)
            except Exception as e:
                print(f"[Detector] PP-OCRv4 load error: {e}")

        # 3B. Specialist Indian License Plate Recognizer (Awiros PP-OCRv5 SVTR_HGNet, 558k Indian 1-row & 2-row plates)
        self.awiros_ort = None
        self.awiros_in = None
        self.awiros_out = None
        self.awiros_chars = []
        self._awiros_lock = threading.Lock()
        aw_eng = 'None'
        aw_onnx = next(
            (p for p in (
                MODELS / 'awiros_anpr_ocr_slim.onnx',
                MODELS / 'awiros_anpr_ocr.onnx',
                ROOT / 'awiros_anpr_ocr_slim.onnx',
                ROOT / 'awiros_anpr_ocr.onnx',
            ) if p.is_file()),
            None,
        )
        aw_dict = next(
            (p for p in (
                MODELS / 'awiros_en_dict.txt',
                ROOT / 'awiros_en_dict.txt',
            ) if p.is_file()),
            None,
        )
        if ort is not None and aw_onnx is not None and aw_dict is not None:
            try:
                with open(aw_dict, 'r', encoding='utf-8') as f:
                    aw_lines = [line.strip('\r\n') for line in f.readlines() if line.strip('\r\n')]
                self.awiros_chars = ['blank'] + aw_lines + [' ']
                aw_opts = ort.SessionOptions()
                aw_opts.log_severity_level = 3
                aw_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                avail_p = ort.get_available_providers()
                aw_provs = []
                if 'CUDAExecutionProvider' in avail_p:
                    # Use cudnn_conv_algo_search='DEFAULT' for exact Blackwell/Ampere numerical parity
                    aw_provs.append(('CUDAExecutionProvider', {'cudnn_conv_algo_search': 'DEFAULT'}))
                aw_provs.append('CPUExecutionProvider')
                aw_sess = ort.InferenceSession(str(aw_onnx), aw_opts, providers=aw_provs)
                self.awiros_in = aw_sess.get_inputs()[0].name
                self.awiros_out = aw_sess.get_outputs()[0].name
                aw_sess.run([self.awiros_out], {self.awiros_in: np.zeros((1, 3, 48, 320), dtype=np.float32)})
                self.awiros_ort = aw_sess
                aw_eng = f"ONNXRuntime ({aw_sess.get_providers()[0]})"
                print(f"[Detector] Successfully loaded Awiros Indian ANPR-OCR engine ({aw_onnx.name}, Engine: {aw_eng})", flush=True)
            except Exception as e:
                print(f"[Detector] Awiros Indian ANPR-OCR load error: {e}", flush=True)

        # Fallback CRNN recognizer
        crnn_path = MODELS / 'text_recognition_CRNN_EN_2023feb_fp16.onnx'
        self.recognizer_crnn = cv2.dnn.readNet(str(crnn_path)) if crnn_path.is_file() else None
        veh_mode = f"{self.vehicle_detector.num_classes}-class" if self.vehicle_detector.is_custom else "COCO"
        print(f"[Detector] Engines Summary -> Veh: {veh_mode} | DBNet: {db_eng} | YuNet: {yn_eng} | PP-OCRv4: {ocr_eng} | Awiros-IN: {aw_eng}", flush=True)

        # Precomputed night/glare recovery lookup tables & CLAHE (zero per-frame alloc cost)
        self._lut_dark = np.array([min(255, int(((i / 255.0) ** 1.75) * 255.0)) for i in range(256)], dtype=np.uint8)
        self._lut_lift = np.array([min(255, int(((i / 255.0) ** 0.62) * 255.0)) for i in range(256)], dtype=np.uint8)
        self._clahe_tile = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        self._clahe_frame = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._tls = threading.local()
        self._cv_lock = threading.Lock()
        self.last_scan_night = False

    def _get_clahe_tile(self):
        c = getattr(self._tls, 'clahe_tile', None)
        if c is None:
            c = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            self._tls.clahe_tile = c
        return c

    def _get_clahe_frame(self):
        c = getattr(self._tls, 'clahe_frame', None)
        if c is None:
            c = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            self._tls.clahe_frame = c
        return c

    @staticmethod
    def _scene_lighting_stats(frame):
        """Inspect downsampled luminance to detect evening/night darkness or bright headlight glare."""
        if frame is None or frame.size == 0:
            return False, 128.0, 128.0, 0.0
        small = frame[::8, ::8] if (frame.shape[0] >= 64 and frame.shape[1] >= 64) else frame
        v_ch = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 2]
        max_v = int(np.max(v_ch))
        if max_v < 8:
            return False, 0.0, 0.0, 0.0
        mean_v = float(np.mean(v_ch))
        p75_v = float(np.percentile(v_ch, 75))
        glare_pct = float(np.mean(v_ch >= 242) * 100.0)
        is_night_glare = (mean_v < 94.0) or (p75_v < 118.0) or (glare_pct >= 2.2 and mean_v < 145.0)
        return is_night_glare, mean_v, p75_v, glare_pct

    def _enhance_night_glare(self, img, suppress_glare=True):
        """Suppress headlight/taillight saturation and lift shadowed vehicle & plate features."""
        if img is None or img.size == 0:
            return img
        work = img
        if suppress_glare:
            # Soft highlight shoulder compression above 215 so glowing halos don't wash nearby edges
            work_f = work.astype(np.float32)
            over = np.maximum(0.0, work_f - 215.0)
            work = np.clip(work_f - over * 0.45, 0, 255).astype(np.uint8)
        lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_enh = self._get_clahe_frame().apply(l_ch)
        return cv2.cvtColor(cv2.merge([l_enh, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    @staticmethod
    def _merge_vehicle_boxes(primary, secondary):
        """Append secondary detections whose boxes don't overlap primary boxes (IoU < 0.45)."""
        merged = list(primary)
        for cand in secondary:
            cx1, cy1, cx2, cy2 = cand['bbox']
            c_area = max(1, (cx2 - cx1) * (cy2 - cy1))
            dup = False
            for ex in merged:
                ex1, ey1, ex2, ey2 = ex['bbox']
                ix1, iy1 = max(cx1, ex1), max(cy1, ey1)
                ix2, iy2 = min(cx2, ex2), min(cy2, ey2)
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    e_area = max(1, (ex2 - ex1) * (ey2 - ey1))
                    if inter / float(c_area + e_area - inter) >= 0.45:
                        dup = True
                        break
            if not dup:
                merged.append(cand)
        return merged

    @staticmethod
    def _headlight_glare_rois(frame, existing_vehicles, mask):
        """Find pairs of intense headlight blobs not covered by any vehicle box for plate fallback."""
        if frame is None or frame.size == 0:
            return []
        fh, fw = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if mask is not None and mask.shape[:2] == gray.shape:
            gray = cv2.bitwise_and(gray, mask)
        _, bright = cv2.threshold(gray, 244, 255, cv2.THRESH_BINARY)
        kernel = np.ones((5, 9), dtype=np.uint8)
        bright = cv2.dilate(bright, kernel, iterations=1)
        num_lbl, _, stats, centroids = cv2.connectedComponentsWithStats(bright, connectivity=8)
        blobs = []
        for idx in range(1, num_lbl):
            x, y, bw, bh, area = [int(v) for v in stats[idx]]
            cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
            if cy < fh * 0.12 or area < 90 or bw > fw * 0.35 or bh > fh * 0.35:
                continue
            blobs.append((cx, cy, x, y, bw, bh))
        if len(blobs) < 2 or len(blobs) > 18:
            return []
        rois = []
        blobs.sort(key=lambda b: b[0])
        for i in range(len(blobs)):
            cx1, cy1, x1, y1, bw1, bh1 = blobs[i]
            for j in range(i + 1, len(blobs)):
                cx2, cy2, x2, y2, bw2, bh2 = blobs[j]
                dx = cx2 - cx1
                dy = abs(cy2 - cy1)
                if dx < max(55.0, fw * 0.04) or dx > min(480.0, fw * 0.45):
                    continue
                if dy > max(42.0, dx * 0.25):
                    continue
                mid_x, mid_y = (cx1 + cx2) * 0.5, (cy1 + cy2) * 0.5
                # Skip pairs already enclosed inside a detected vehicle box
                covered = False
                for v in existing_vehicles:
                    vx1, vy1, vx2, vy2 = v['bbox']
                    if vx1 <= mid_x <= vx2 and vy1 <= mid_y <= vy2:
                        covered = True
                        break
                if covered:
                    continue
                rx0 = max(0, int(min(x1, cx1) - dx * 0.15))
                rx1 = min(fw, int(max(x2 + bw2, cx2) + dx * 0.15))
                ry0 = max(0, int(min(y1, y2) - dx * 0.35))
                ry1 = min(fh, int(max(y1 + bh1, y2 + bh2) + dx * 0.55))
                if (rx1 - rx0) >= 80 and (ry1 - ry0) >= 50:
                    rois.append([rx0, ry0, rx1, ry1])
                    if len(rois) >= 3:
                        return rois
        return rois

    @staticmethod
    def timestamp_mask(frame):
        mask = np.zeros(frame.shape[:2], dtype=np.uint8) + 255
        mask[:int(frame.shape[0] * 0.08), :] = 0
        return mask

    def _decode_ppocr(self, out):
        preds = out[0]
        text, confs = [], []
        last_idx = 0
        for t in range(preds.shape[0]):
            idx = int(np.argmax(preds[t]))
            score = float(preds[t, idx])
            if idx != 0 and idx != last_idx:
                text.append(self.ppocr_chars[idx])
                confs.append(score)
            last_idx = idx
        avg_conf = float(np.mean(confs)) if confs else 0.0
        return ''.join(text).upper().replace(' ', ''), avg_conf

    def _detect_db_text(self, db_img):
        """Run DBNet text detection on resized square image via GPU ONNXRuntime or OpenCV fallback."""
        if self.db_ort_sess is not None and self.db_ort_in is not None:
            arr = db_img.astype(np.float32)
            inp = np.transpose((arr - self.db_mean) * self.db_scale, (2, 0, 1))[None, ...].astype(np.float32)
            pmap = self.db_ort_sess.run([self.db_ort_out], {self.db_ort_in: inp})[0].squeeze()
            bitmap = (pmap > 0.25).astype(np.uint8)
            contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            boxes, scores = [], []
            for cnt in contours[:200]:
                if len(cnt) < 3:
                    continue
                area = cv2.contourArea(cnt)
                perim = max(1e-6, cv2.arcLength(cnt, True))
                if area <= 1.0:
                    continue
                mask_c = np.zeros(pmap.shape, dtype=np.uint8)
                cv2.fillPoly(mask_c, [cnt], 1)
                poly_score = float(cv2.mean(pmap, mask=mask_c)[0])
                if poly_score < 0.40:
                    continue
                rect = cv2.minAreaRect(cnt)
                (rcx, rcy), (rw, rh), r_ang = rect
                dist = area * 1.8 / perim
                unclipped = cv2.boxPoints(((rcx, rcy), (rw + 2.0 * dist, rh + 2.0 * dist), r_ang))
                boxes.append(np.round(unclipped).astype(np.int32))
                scores.append(poly_score)
            return boxes, scores
        if self.detector is not None:
            lock = getattr(self, '_cv_lock', None)
            if lock is not None:
                with lock:
                    return self.detector.detect(db_img)
            return self.detector.detect(db_img)
        return [], []

    def _infer_ppocr_line(self, img):
        if img is None or img.size == 0:
            return "", 0.0
        ih, iw = img.shape[:2]
        interp = cv2.INTER_CUBIC if (iw < 160 or ih < 32) else cv2.INTER_LINEAR
        resized = cv2.resize(img, (320, 48), interpolation=interp)
        blob = cv2.dnn.blobFromImage(resized, 1.0 / 127.5, (320, 48), (127.5, 127.5, 127.5), swapRB=True)
        if self.recognizer_v4_ort is not None:
            out = self.recognizer_v4_ort.run([self.recognizer_v4_out], {self.recognizer_v4_in: blob})[0]
        else:
            lock = getattr(self, '_cv_lock', None)
            if lock is not None:
                with lock:
                    self.recognizer_v4.setInput(blob)
                    out = self.recognizer_v4.forward()
            else:
                self.recognizer_v4.setInput(blob)
                out = self.recognizer_v4.forward()
        return self._decode_ppocr(out)

    @staticmethod
    def _find_two_line_split(crop):
        """Find minimum horizontal gradient energy row near mid-height to split stacked plates cleanly."""
        ph = crop.shape[0]
        lo = max(2, int(ph * 0.36))
        hi = min(ph - 2, int(ph * 0.66))
        if hi <= lo:
            return int(ph * 0.52)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        gx = np.abs(np.diff(gray.astype(np.int16), axis=1))
        row_energy = gx[lo:hi, :].sum(axis=1)
        return lo + int(np.argmin(row_energy))

    def _warp_plate_crop(self, image, quad):
        ordered = _order_quad(quad)
        w1 = np.linalg.norm(ordered[1] - ordered[0])
        w2 = np.linalg.norm(ordered[2] - ordered[3])
        h1 = np.linalg.norm(ordered[3] - ordered[0])
        h2 = np.linalg.norm(ordered[2] - ordered[1])
        pw = int(max(w1, w2))
        ph = int(max(h1, h2))
        if pw < 12 or ph < 6:
            return None
        dst = np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(ordered, dst)
        crop = cv2.warpPerspective(image, matrix, (pw, ph))
        return crop if (crop is not None and crop.size > 0) else None

    def _ocr_crop_detail(self, crop):
        if crop is None or crop.size == 0:
            return "", 0.0
        ph, pw = crop.shape[:2]
        if self.use_ppocrv4:
            aspect = pw / max(ph, 1)
            # 2-line stacked plate handling (auto, bike, or square car plates)
            if aspect <= 1.75 and ph >= 18:
                mid_y = self._find_two_line_split(crop)
                t_txt, t_c = self._infer_ppocr_line(crop[:mid_y, :])
                b_txt, b_c = self._infer_ppocr_line(crop[mid_y:, :])
                return t_txt + b_txt, float((t_c + b_c) / 2.0) if (t_txt or b_txt) else 0.0
            text, conf = self._infer_ppocr_line(crop)
            if aspect <= 2.45 and ph >= 18 and not fix_plate(text, ocr_conf=conf):
                mid_y = self._find_two_line_split(crop)
                t_txt, t_c = self._infer_ppocr_line(crop[:mid_y, :])
                b_txt, b_c = self._infer_ppocr_line(crop[mid_y:, :])
                stacked = t_txt + b_txt
                s_conf = float((t_c + b_c) / 2.0) if (t_txt or b_txt) else 0.0
                if fix_plate(stacked, ocr_conf=s_conf):
                    return stacked, s_conf
            return text, conf
        elif self.recognizer_crnn is not None:
            gray = cv2.cvtColor(cv2.resize(crop, (100, 32)), cv2.COLOR_BGR2GRAY)
            blob = cv2.dnn.blobFromImage(gray, size=(100, 32), mean=127.5, scalefactor=1 / 127.5)
            with VehicleDetector._CV_DNN_LOCK:
                self.recognizer_crnn.setInput(blob)
                out = self.recognizer_crnn.forward()
            text = ''
            for index in range(out.shape[0]):
                best = int(np.argmax(out[index][0]))
                text += '-' if best == 0 else CHARSET[best - 1]
            cleaned = ''.join(char for i, char in enumerate(text) if char != '-' and (i == 0 or char != text[i - 1]))
            return cleaned, (0.75 if cleaned else 0.0)
        return "", 0.0

    def _ocr_detail(self, image, quad):
        crop = self._warp_plate_crop(image, quad)
        return self._ocr_crop_detail(crop)

    @staticmethod
    def _deskew_plate_crop(bgr):
        """Straighten perspective-tilted plate crops (1.5-28 deg) and trim dark bumper borders."""
        if bgr is None or bgr.size == 0:
            return bgr, 0.0
        h, w = bgr.shape[:2]
        if h < 14 or w < 32:
            return bgr, 0.0
        try:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
            eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
            _, th = cv2.threshold(eq, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                return bgr, 0.0
            c = max(cnts, key=cv2.contourArea)
            if cv2.contourArea(c) < 0.18 * w * h:
                return bgr, 0.0
            (cx, cy), (rw, rh), angle = cv2.minAreaRect(c)
            if rw < rh:
                rw, rh = rh, rw
                angle += 90.0
            if angle > 45.0:
                angle -= 90.0
            if angle < -45.0:
                angle += 90.0
            if abs(angle) < 1.5 or abs(angle) > 28.0:
                return bgr, 0.0
            M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
            rot = cv2.warpAffine(bgr, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            x1 = max(0, int(cx - rw * 0.52))
            y1 = max(0, int(cy - rh * 0.55))
            x2 = min(w, int(cx + rw * 0.52))
            y2 = min(h, int(cy + rh * 0.55))
            crop = rot[y1:y2, x1:x2]
            if crop.size > 0 and crop.shape[0] >= 10 and crop.shape[1] >= 24:
                return crop, float(angle)
        except Exception:
            pass
        return bgr, 0.0

    def _infer_awiros_plate(self, bgr):
        """Run Awiros Indian ANPR-OCR (native 1-row & 2-row) with zero-post-norm gray padding."""
        if self.awiros_ort is None or bgr is None or bgr.size == 0:
            return '', 0.0
        ih, iw = bgr.shape[:2]
        if ih < 6 or iw < 12:
            return '', 0.0
        h, w = 48, 320
        nw = max(1, min(int(iw * (h / float(ih))), w))
        rsz = cv2.resize(bgr, (nw, h))
        x = (rsz.astype(np.float32) / 255.0 - 0.5) / 0.5
        if nw < w:
            pad = np.zeros((h, w, 3), dtype=np.float32)
            pad[:, :nw, :] = x
            x = pad
        blob = np.ascontiguousarray(x.transpose(2, 0, 1)[None, ...])
        with self._awiros_lock:
            out = self.awiros_ort.run([self.awiros_out], {self.awiros_in: blob})[0]
        preds = out[0]
        idxs = preds.argmax(axis=-1)
        probs = preds.max(axis=-1)
        chars_l = self.awiros_chars
        res, confs = [], []
        for i, idx in enumerate(idxs):
            if idx > 0 and (i == 0 or idx != idxs[i - 1]) and idx < len(chars_l):
                ch = chars_l[idx]
                if ch.strip():
                    res.append(ch)
                    confs.append(float(probs[i]))
        if not res:
            return '', 0.0
        return ''.join(res).upper(), float(np.mean(confs))

    def verify_indian_plate(self, plate_img_or_jpeg, fallback_plate, fallback_conf=0.0):
        """Refine a detected plate using Awiros Indian ANPR-OCR + auto-deskew (runs off camera thread)."""
        fb_plate = str(fallback_plate or '').upper()
        fb_conf = float(fallback_conf or 0.0)
        if self.awiros_ort is None or plate_img_or_jpeg is None:
            return fb_plate, fb_conf
        try:
            if isinstance(plate_img_or_jpeg, (bytes, bytearray)):
                bgr = cv2.imdecode(np.frombuffer(plate_img_or_jpeg, np.uint8), cv2.IMREAD_COLOR)
            else:
                bgr = plate_img_or_jpeg
            if bgr is None or bgr.size == 0:
                return fb_plate, fb_conf

            ds_crop, ang = self._deskew_plate_crop(bgr)
            best_norm, best_conf = None, 0.0
            candidates = [ds_crop] if abs(ang) >= 1.5 else [bgr]
            if abs(ang) >= 1.5:
                candidates.append(bgr)

            for ci, c_img in enumerate(candidates):
                raw_t, raw_c = self._infer_awiros_plate(c_img)
                if not raw_t or len(raw_t) < 4 or is_garbage_text(raw_t) or raw_c < 0.60:
                    continue
                norm_t = fix_plate(raw_t, ocr_conf=raw_c)
                if norm_t:
                    norm_up = norm_t.upper()
                    is_strict = bool(STRICT_RE.match(norm_up.lower()))
                    rank = raw_c + (0.06 if is_strict else 0.0)
                    best_rank = best_conf + (0.06 if (best_norm and STRICT_RE.match(best_norm.lower())) else 0.0)
                    if best_norm is None or rank > best_rank:
                        best_norm, best_conf = norm_up, raw_c
                    if ci == 0 and is_strict and raw_c >= 0.96:
                        break

            if not best_norm:
                return fb_plate, fb_conf

            fb_strict = bool(fb_plate and STRICT_RE.match(fb_plate.lower()))
            aw_strict = bool(STRICT_RE.match(best_norm.lower()))
            if best_norm == fb_plate:
                return fb_plate, round(max(fb_conf, best_conf), 3)
            # Accept Awiros correction when confident Indian format OR clearly stronger than PP-OCRv4
            if (aw_strict and best_conf >= 0.85) or (aw_strict and not fb_strict and best_conf >= 0.72) or (best_conf >= fb_conf + 0.06 and best_conf >= 0.80):
                return best_norm, round(max(best_conf, fb_conf), 3)
        except Exception:
            pass
        return fb_plate, fb_conf

    def _ocr_multi_exposure_variants(self, crop):
        """Yield enhanced plate crop variants targeting headlight white-out, red taillight bloom, and shadows."""
        # 1. Darken overexposed white HSRP plates near headlights / plate LEDs
        yield cv2.LUT(crop, self._lut_dark)
        # 2. CLAHE on LAB L-channel for contrast recovery under glare veil or haze
        clahe_t = self._get_clahe_tile()
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        yield cv2.cvtColor(cv2.merge([clahe_t.apply(l_ch), a_ch, b_ch]), cv2.COLOR_LAB2BGR)
        # 3. Red-tailgate bloom filter: suppress saturated red brake glow using green/blue + CLAHE
        b_ch, g_ch, r_ch = cv2.split(crop)
        if float(np.mean(r_ch)) > float(np.mean(g_ch)) + 18.0:
            de_red = clahe_t.apply(cv2.min(g_ch, np.maximum(b_ch, (g_ch.astype(np.uint16) * 3 // 4).astype(np.uint8))))
            yield cv2.cvtColor(de_red, cv2.COLOR_GRAY2BGR)
        # 4. Lift dim/underexposed shadow crops
        yield cv2.LUT(crop, self._lut_lift)

    def ocr(self, image, quad):
        return self._ocr_detail(image, quad)[0]

    @staticmethod
    def _match_vehicle(cx, cy, vehicles):
        """Return (index, vehicle_dict) whose bumper/interior best aligns with plate center (cx, cy)."""
        best_idx, best_v, best_rank = None, None, -1e9
        for margin in (0, 6):
            for idx, v in enumerate(vehicles):
                vx1, vy1, vx2, vy2 = v['bbox']
                if (vx1 - margin) <= cx <= (vx2 + margin) and (vy1 - margin) <= cy <= (vy2 + margin):
                    vw = max(1.0, vx2 - vx1)
                    vh = max(1.0, vy2 - vy1)
                    area = vw * vh
                    rel_x = abs(cx - (vx1 + vx2) / 2.0) / (vw * 0.5)
                    rel_y = (cy - vy1) / vh
                    bumper_score = (1.0 - min(1.5, rel_x)) * 1.2 + (0.6 if 0.35 <= rel_y <= 0.98 else 0.0)
                    conf_score = float(v.get('score', 0.5)) * 0.6
                    area_tie = -min(1.0, area / 500000.0) * 0.15
                    rank = bumper_score + conf_score + area_tie - margin * 0.05
                    if rank > best_rank:
                        best_idx, best_v, best_rank = idx, v, rank
            if best_v is not None:
                break
        return best_idx, best_v

    def _try_record_plate(self, frame, quad, det_score, fallback_vehicle, vehicles, seen_quads, detections, night_mode=False):
        h, w = frame.shape[:2]
        ordered = _order_quad(quad).astype(np.float64)
        center = ordered.mean(axis=0)
        cx, cy = int(center[0]), int(center[1])
        if is_watermark_zone(cx, cy, w, h):
            return False, None
        if any(np.hypot(center[0] - sc[0], center[1] - sc[1]) < 25 for sc in seen_quads):
            return False, None

        crop = self._warp_plate_crop(frame, ordered)
        if crop is None:
            return False, None

        raw_text, ocr_conf = self._ocr_crop_detail(crop)
        normalized = fix_plate(raw_text, ocr_conf=ocr_conf) if (raw_text and len(raw_text) >= 4 and not is_garbage_text(raw_text)) else None
        best_norm = normalized if (normalized and ocr_conf >= 0.45) else None
        best_conf = ocr_conf if best_norm else 0.0

        # Fast deskew retry on slanted/medium-confidence PP-OCRv4 reads (< 0.82)
        if best_norm is None or best_conf < 0.82:
            ds_crop, ds_ang = self._deskew_plate_crop(crop)
            if abs(ds_ang) >= 1.5:
                d_txt, d_conf = self._ocr_crop_detail(ds_crop)
                if d_txt and len(d_txt) >= 4 and not is_garbage_text(d_txt) and d_conf >= 0.45:
                    d_norm = fix_plate(d_txt, ocr_conf=d_conf)
                    if d_norm and (best_norm is None or d_conf > best_conf):
                        best_norm, best_conf = d_norm, d_conf

        # Multi-exposure recovery only on weak/failed crops during night, glare, or extreme contrast
        if best_norm is None or best_conf < 0.55:
            need_retry = night_mode
            if not need_retry:
                gray_c = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
                mean_c = float(np.mean(gray_c))
                clip_hi = float(np.mean(gray_c >= 242) * 100.0)
                need_retry = (clip_hi >= 4.0) or (mean_c < 90.0) or (mean_c > 205.0)
            if need_retry:
                max_variants = 4 if night_mode else 2
                for v_idx_retry, variant in enumerate(self._ocr_multi_exposure_variants(crop)):
                    if v_idx_retry >= max_variants:
                        break
                    v_txt, v_conf = self._ocr_crop_detail(variant)
                    if not v_txt or len(v_txt) < 4 or is_garbage_text(v_txt) or v_conf < 0.45:
                        continue
                    v_norm = fix_plate(v_txt, ocr_conf=v_conf)
                    if v_norm and (best_norm is None or v_conf > best_conf):
                        best_norm, best_conf = v_norm, v_conf
                        if best_conf >= 0.72:
                            break

        if not best_norm:
            return False, None
        normalized, ocr_conf = best_norm, best_conf

        m_idx, matched_v = self._match_vehicle(cx, cy, vehicles)
        v_used = matched_v
        if v_used is None and fallback_vehicle is not None:
            fx1, fy1, fx2, fy2 = fallback_vehicle['bbox']
            if (fx1 - 8) <= cx <= (fx2 + 8) and (fy1 - 8) <= cy <= (fy2 + 8):
                v_used = fallback_vehicle
        x_b, y_b, w_b, h_b = cv2.boundingRect(ordered.astype(np.int32))
        area_factor = min(1.0, (w_b * h_b) / 3000.0)
        quality = float((ocr_conf ** 2) * (0.35 + 0.65 * area_factor) * (0.6 + 0.4 * min(1.0, float(det_score))))
        seen_quads.append(center)
        detections.append({
            'plate': normalized.upper(),
            'quad': ordered,
            'bbox': [x_b, y_b, w_b, h_b],
            'score': round(float(det_score), 3),
            'ocr_conf': round(float(ocr_conf), 3),
            'quality': round(quality, 4),
            'vehicle_bbox': v_used['bbox'] if v_used else [x_b, y_b, x_b + w_b, y_b + h_b],
            'vehicle_name': v_used['name'] if v_used else 'vehicle',
            'amb_verified': bool(v_used.get('amb_verified')) if v_used else False,
            'amb_has_text': bool(v_used.get('amb_has_text')) if v_used else False,
            'matched_v': (v_used is not None)
        })
        return True, m_idx

    @staticmethod
    def _box_is_locked(bbox, skip_bboxes):
        if not skip_bboxes:
            return False
        ax1, ay1, ax2, ay2 = bbox
        area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
        for bx1, by1, bx2, by2 in skip_bboxes:
            ix1, iy1 = max(ax1, bx1), max(ay1, by1)
            ix2, iy2 = min(ax2, bx2), min(ay2, by2)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                area_b = max(1, (bx2 - bx1) * (by2 - by1))
                if inter / float(area_a + area_b - inter) >= 0.60:
                    return True
        return False

    def _run_yunet_on_roi(self, tile, x0, y0, crop_w, crop_h, raw_frame, fallback_v, vehicles, seen_quads, detections, matched_v_indices, target_v_idx=None, night_mode=False):
        """Run YuNet plate localization on an arbitrary crop ROI and record any readable plates."""
        if self.plate_detector is None or tile is None or tile.size == 0 or crop_w < 32 or crop_h < 24:
            return False
        found_for_target = False
        try:
            self.plate_detector.setInputSize([320, 240])
            res_yunet = self.plate_detector.infer(cv2.resize(tile, (320, 240)))
            for yr in res_yunet:
                pts_tile = yr[:8].reshape(4, 2).copy()
                pts_tile[:, 0] = pts_tile[:, 0] * (crop_w / 320.0) + x0
                pts_tile[:, 1] = pts_tile[:, 1] * (crop_h / 240.0) + y0
                ok_rec, m_idx = self._try_record_plate(raw_frame, pts_tile, float(yr[8]), fallback_v, vehicles, seen_quads, detections, night_mode=night_mode)
                if ok_rec:
                    if target_v_idx is None or m_idx is None or m_idx == target_v_idx:
                        found_for_target = True
                    if m_idx is not None:
                        matched_v_indices.add(m_idx)
        except Exception:
            pass
        return found_for_target

    _AMB_TEXT_RE = re.compile(r'(AMBUL|MBULAN|ECNALUB|INTENSIV|EMERGENC|CRITICAL|TRAUMA|MEDANTA)')
    _POLICE_TEXT_RE = re.compile(r'(POLICE|PCR|PATROL|TRAFFIC\s*POL|HARYANA\s*POL|DELHI\s*POL)')

    def _inspect_vehicle_ocr_keywords(self, frame, bbox):
        """Check normal + horizontally flipped text inside a vehicle ROI for ambulance vs police markings."""
        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = [max(0, int(v)) for v in bbox]
        x2, y2 = min(fw, x2), min(fh, y2)
        cw, ch = x2 - x1, y2 - y1
        if cw < 80 or ch < 60:
            return False, False
        crop = frame[y1:y2, x1:x2]
        try:
            boxes, scores = self._detect_db_text(cv2.resize(crop, (self.db_input_size, self.db_input_size)))
        except Exception:
            return False, False
        if boxes is None or len(boxes) == 0:
            return False, False
        sx = cw / float(self.db_input_size)
        sy = ch / float(self.db_input_size)
        has_amb = False
        has_police = False
        for box in boxes[:15]:
            quad = np.array(box, dtype=np.float64).reshape(-1, 2)
            quad[:, 0] *= sx
            quad[:, 1] *= sy
            _, _, qbw, qbh = cv2.boundingRect(quad.astype(np.int32))
            if qbw < 18 or qbh < 6 or (qbw / max(qbh, 1)) < 1.1:
                continue
            sub = self._warp_plate_crop(crop, quad)
            if sub is None:
                continue
            txt, conf = self._ocr_crop_detail(sub)
            for cand_txt, cand_conf in ((txt, conf), self._ocr_crop_detail(cv2.flip(sub, 1))):
                if not cand_txt or cand_conf < 0.45:
                    continue
                up = cand_txt.upper()
                if self._AMB_TEXT_RE.search(up):
                    has_amb = True
                if self._POLICE_TEXT_RE.search(up):
                    has_police = True
            if has_amb:
                break
        return has_amb, has_police

    def _has_ambulance_ocr_keyword(self, frame, bbox):
        """Run lightweight DBNet + OCR check strictly inside a single candidate ambulance ROI."""
        has_amb, _ = self._inspect_vehicle_ocr_keywords(frame, bbox)
        return has_amb

    @staticmethod
    def _match_cues_to_vehicle(v_bbox, amb_cues):
        """Return (best_text_score, best_siren_score) for 7-class v2 cues belonging to this vehicle."""
        if not amb_cues or not v_bbox or len(v_bbox) < 4:
            return 0.0, 0.0
        vx1, vy1, vx2, vy2 = v_bbox
        vw = max(1.0, float(vx2 - vx1))
        vh = max(1.0, float(vy2 - vy1))
        best_text = 0.0
        best_siren = 0.0
        for cue in amb_cues:
            cname = cue.get('name')
            if cname not in ('ambulance_text', 'ambulance_siren'):
                continue
            cb = cue.get('bbox')
            if not cb or len(cb) < 4:
                continue
            cx = 0.5 * (cb[0] + cb[2])
            cy = 0.5 * (cb[1] + cb[3])
            cscore = float(cue.get('score', 0.0))
            if cname == 'ambulance_text':
                # Text sits on the windshield, hood, doors, or rear of the vehicle
                if (vx1 - 0.04 * vw) <= cx <= (vx2 + 0.04 * vw) and (vy1 - 0.04 * vh) <= cy <= (vy2 + 0.04 * vh):
                    if cscore > best_text:
                        best_text = cscore
            else:
                # Roof siren sits on the top roof/lightbar band ONLY (top 22% of vehicle, centered away from side mirrors/tail-lights)
                # Prevents rear SUV tail lights & mid-body brake lights from matching as ambulance_siren.
                if (vx1 + 0.08 * vw) <= cx <= (vx2 - 0.08 * vw) and (vy1 - 0.14 * vh) <= cy <= (vy1 + 0.22 * vh):
                    if cscore > best_siren:
                        best_siren = cscore
        return best_text, best_siren

    def _rescue_verified_ambulances(self, frame, vehicles, amb_cues=None):
        """Unified 7-class v2 ambulance cue fusion (ambulance + ambulance_text + ambulance_siren)
        with modified Omni/Eeco/Trax promotion, police-siren filtering, and auto/bike protection."""
        is_v2_7cls = bool(getattr(self.vehicle_detector, 'is_custom_7', False))
        if is_v2_7cls:
            for v in vehicles:
                vname = v.get('name')
                # Hard guard: never let ambulance cues promote an auto or bike into an ambulance
                if vname not in ('car', 'ambulance'):
                    continue
                bx1, by1, bx2, by2 = v['bbox']
                bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
                cs = dict(v.get('cls_scores') or {})
                raw_amb = float(v.get('raw_amb') or cs.get('ambulance', 0.0))
                text_sc, siren_sc = self._match_cues_to_vehicle(v['bbox'], amb_cues)
                has_text = text_sc >= 0.30
                has_siren = siren_sc >= 0.32

                if has_text:
                    v['amb_text_score'] = round(text_sc, 3)
                if has_siren:
                    v['amb_siren_score'] = round(siren_sc, 3)

                if vname == 'ambulance':
                    is_liv, _, _, _, _, pure_white_f = VehicleDetector._inspect_ambulance_livery(frame, v['bbox'])
                    blue_green_f, _ = VehicleDetector._inspect_body_colors(frame, v['bbox'])
                    aspect = bw / max(1.0, float(bh))
                    # Protect wide white-roof mint-green Force Traveller ambulances (aspect >= 1.30 or pure_white >= 0.18)
                    is_blue_green_auto = (blue_green_f >= 0.16 and pure_white_f < 0.18 and aspect < 1.30)

                    def _demote_false_amb(prefer_auto=False):
                        auto_prev = float(cs.get('auto', 0.0))
                        car_prev = float(cs.get('car', 0.0))
                        to_auto = bool(prefer_auto or (auto_prev >= car_prev and auto_prev >= 0.20 and aspect < 1.25))
                        new_cid = 2 if to_auto else 0
                        new_name = 'auto' if to_auto else 'car'
                        base_sc = auto_prev if to_auto else car_prev
                        new_sc = round(max(0.35, base_sc, float(v.get('score', 0.40)) * 0.80), 3)
                        v['cls'] = new_cid
                        v['name'] = new_name
                        v['amb_verified'] = False
                        v['amb_has_text'] = False
                        v['score'] = new_sc
                        cs[new_name] = max(base_sc, new_sc)
                        cs['ambulance'] = 0.0
                        v['cls_scores'] = cs

                    # Strict Compulsory AMBULANCE Text Rule:
                    # Must have either 7-class `ambulance_text` cue OR readable OCR ambulance keyword.
                    # Siren-only (red cones, brake lights, basement reflections, police cars) is NEVER accepted without text!
                    if has_text:
                        promo = max(float(v.get('score', 0.0)), raw_amb, 0.78)
                        v['cls'] = 4
                        v['name'] = 'ambulance'
                        v['score'] = round(promo, 3)
                        v['amb_verified'] = True
                        v['amb_has_text'] = True
                        cs['ambulance'] = max(float(cs.get('ambulance', 0.0)), promo)
                        v['cls_scores'] = cs
                    else:
                        has_ocr_amb, has_ocr_pol = self._inspect_vehicle_ocr_keywords(frame, v['bbox'])
                        if has_ocr_amb and not has_ocr_pol:
                            promo = max(float(v.get('score', 0.0)), raw_amb, 0.80)
                            v['cls'] = 4
                            v['name'] = 'ambulance'
                            v['score'] = round(promo, 3)
                            v['amb_verified'] = True
                            v['amb_has_text'] = True
                            cs['ambulance'] = max(float(cs.get('ambulance', 0.0)), promo)
                            v['cls_scores'] = cs
                        else:
                            _demote_false_amb(prefer_auto=(is_blue_green_auto or (aspect < 1.12 and not is_liv)))
                    continue

                # vname == 'car' — modified Omni / Eeco / Trax ambulance promotion (AMBULANCE text compulsory!)
                # 1. Explicit ambulance_text cue -> promote immediately (police & regular cars never have AMBULANCE text)
                if text_sc >= 0.34 or (text_sc >= 0.26 and siren_sc >= 0.30):
                    promo = max(float(v.get('score', 0.0)), 0.82 if (text_sc >= 0.34 and has_siren) else 0.76)
                    v['cls'] = 4
                    v['name'] = 'ambulance'
                    v['score'] = round(promo, 3)
                    v['amb_verified'] = True
                    v['amb_has_text'] = True
                    cs['ambulance'] = max(float(cs.get('ambulance', 0.0)), promo)
                    cs['car'] = min(float(cs.get('car', 0.0)), max(0.0, 1.0 - promo))
                    v['cls_scores'] = cs
                    continue

                # 2. Fallback OCR text check for siren/livery-bearing modified vans (still requires readable AMBULANCE text!)
                if siren_sc >= 0.45 or (bw >= 95 and bh >= 75 and raw_amb >= 0.30 and VehicleDetector._inspect_ambulance_livery(frame, v['bbox'])[0]):
                    has_ocr_amb, has_ocr_pol = self._inspect_vehicle_ocr_keywords(frame, v['bbox'])
                    if has_ocr_amb and not has_ocr_pol:
                        promo = max(float(v.get('score', 0.0)), 0.80)
                        v['cls'] = 4
                        v['name'] = 'ambulance'
                        v['score'] = round(promo, 3)
                        v['amb_verified'] = True
                        v['amb_has_text'] = True
                        cs['ambulance'] = max(float(cs.get('ambulance', 0.0)), promo)
                        cs['car'] = min(float(cs.get('car', 0.0)), max(0.0, 1.0 - promo))
                        v['cls_scores'] = cs
                    else:
                        cs['ambulance'] = 0.0
                        v['cls_scores'] = cs
            return

        # Legacy 5-class fallback path
        for v in vehicles:
            if v.get('name') not in ('car', 'ambulance'):
                continue
            bx1, by1, bx2, by2 = v['bbox']
            bw, bh = bx2 - bx1, by2 - by1
            if bw < 95 or bh < 75:
                continue
            raw_amb = float(v.get('raw_amb') or (v.get('cls_scores') or {}).get('ambulance', 0.0))
            if v.get('name') == 'ambulance':
                if raw_amb >= 0.65:
                    v['amb_verified'] = True
                continue
            is_livery, white_f, _, v75, _, _ = VehicleDetector._inspect_ambulance_livery(frame, v['bbox'])
            should_ocr = is_livery or (raw_amb >= 0.35 and white_f >= 0.22 and v75 >= 175.0)
            if not should_ocr:
                continue
            has_ocr_amb, has_ocr_pol = self._inspect_vehicle_ocr_keywords(frame, v['bbox'])
            if has_ocr_pol and not has_ocr_amb:
                continue
            coco_van = v.get('coco_cid') in (5, 7)
            raw_car = float((v.get('cls_scores') or {}).get('car', 0.0))
            white_van_match = (
                coco_van and raw_amb >= 0.61 and raw_amb >= raw_car * 1.15
                and white_f >= 0.32 and v75 >= 225.0
            )
            if has_ocr_amb or white_van_match or (is_livery and (raw_amb >= 0.32 or (coco_van and (bw * bh) >= 45000))):
                promo_score = 0.84 if has_ocr_amb else 0.72
                v['cls'] = 4
                v['name'] = 'ambulance'
                v['score'] = round(max(float(v.get('score', 0.0)), promo_score), 3)
                v['amb_verified'] = True
                cs = dict(v.get('cls_scores') or {})
                cs['ambulance'] = max(float(cs.get('ambulance', 0.0)), promo_score)
                v['cls_scores'] = cs

    def scan(self, frame, skip_bboxes=None, run_anpr=True, include_coco_vehicles=False, master_zone_pts=None):
        h, w = frame.shape[:2]
        is_night_glare, mean_v, p75_v, glare_pct = self._scene_lighting_stats(frame)
        self.last_scan_night = is_night_glare
        tls = getattr(self, '_tls', None)
        if tls is not None:
            tls.last_scan_night = is_night_glare

        # ── STAGE 1: Detect All Vehicles & Direct Plates ───────────────────
        raw_detections = self.vehicle_detector.detect(frame, conf_thresh=0.18, ambient_p75=p75_v)
        night_frame = None
        if is_night_glare:
            night_frame = self._enhance_night_glare(frame, suppress_glare=(glare_pct >= 1.5))
            enh_detections = self.vehicle_detector.detect(night_frame, conf_thresh=0.16, ambient_p75=p75_v)
            if enh_detections:
                raw_detections = self._merge_vehicle_boxes(raw_detections, enh_detections)

        vehicles = [d for d in raw_detections if d['name'] not in ('no_plate', 'ambulance_siren', 'ambulance_text')]
        amb_cues = [d for d in raw_detections if d['name'] in ('ambulance_siren', 'ambulance_text')]
        if self.coco_guard is not None:
            vehicles = self.coco_guard.filter_and_merge(vehicles, frame, include_coco_vehicles=include_coco_vehicles)
        if master_zone_pts:
            vehicles = [v for v in vehicles if _bbox_in_master_zone(v['bbox'], w, h, master_zone_pts)]
        self._rescue_verified_ambulances(frame, vehicles, amb_cues=amb_cues)
        if not run_anpr:
            return [], vehicles
        direct_plates = [d for d in raw_detections if d['name'] == 'no_plate']
        if master_zone_pts:
            direct_plates = [
                p for p in direct_plates
                if _point_in_master_zone((p['bbox'][0] + p['bbox'][2]) * 0.5, (p['bbox'][1] + p['bbox'][3]) * 0.5, w, h, master_zone_pts)
            ]
        mask = self.timestamp_mask(frame)
        detections = []
        seen_quads = []
        matched_v_indices = set()

        if not vehicles and not direct_plates:
            # Even when YOLO misses dark glare-blinded cars, check headlight pairs for plates
            if is_night_glare and glare_pct >= 1.5 and self.plate_detector is not None and night_frame is not None:
                glare_rois = self._headlight_glare_rois(frame, vehicles, mask)
                for rx0, ry0, rx1, ry1 in glare_rois:
                    if master_zone_pts and not _bbox_in_master_zone([rx0, ry0, rx1, ry1], w, h, master_zone_pts):
                        continue
                    roi_enh = night_frame[ry0:ry1, rx0:rx1].copy()
                    roi_mask = mask[ry0:ry1, rx0:rx1]
                    roi_enh[roi_mask == 0] = 128
                    synth_v = {'bbox': [rx0, ry0, rx1, ry1], 'score': 0.35, 'cls': 0, 'name': 'car'}
                    if self._run_yunet_on_roi(roi_enh, rx0, ry0, rx1 - rx0, ry1 - ry0, frame, synth_v, vehicles, seen_quads, detections, matched_v_indices, night_mode=True):
                        vehicles.append(synth_v)
            return detections, vehicles

        # Skip OCR for vehicles whose plate is already locked cleanly
        if skip_bboxes:
            for idx, v in enumerate(vehicles):
                if self._box_is_locked(v['bbox'], skip_bboxes):
                    matched_v_indices.add(idx)

        # ── STAGE 1B: Direct License Plate Extraction (from vehicle.onnx) ──
        for p in direct_plates:
            px1, py1, px2, py2 = p['bbox']
            bw, bh = px2 - px1, py2 - py1
            if bw < 18 or bh < 8 or bw > 600 or bh > 200:
                continue
            pcx, pcy = (px1 + px2) / 2.0, (py1 + py2) / 2.0
            m_pre, _ = self._match_vehicle(pcx, pcy, vehicles)
            if m_pre is not None and m_pre in matched_v_indices and skip_bboxes:
                # Only skip if it fell inside a locked track's vehicle box
                if self._box_is_locked(vehicles[m_pre]['bbox'], skip_bboxes):
                    continue
            quad = np.array([[px1, py1], [px2, py1], [px2, py2], [px1, py2]], dtype=np.float64)
            ok_rec, m_idx = self._try_record_plate(frame, quad, p['score'], None, vehicles, seen_quads, detections, night_mode=is_night_glare)
            if not ok_rec:
                # Tight YOLO box fallback retry with slight padding for outer characters
                qx1, qy1 = max(0, px1 - 3), max(0, py1 - 2)
                qx2, qy2 = min(w, px2 + 3), min(h, py2 + 2)
                quad_pad = np.array([[qx1, qy1], [qx2, qy1], [qx2, qy2], [qx1, qy2]], dtype=np.float64)
                ok_rec, m_idx = self._try_record_plate(frame, quad_pad, p['score'], None, vehicles, seen_quads, detections, night_mode=is_night_glare)
            if ok_rec and m_idx is not None:
                matched_v_indices.add(m_idx)

        # ── STAGE 2: Multi-Vehicle Crop ANPR (YuNet LPD + DBNet Fallback) ──
        def vehicle_area(item):
            _, v = item
            vx1, vy1, vx2, vy2 = v['bbox']
            return (vx2 - vx1) * (vy2 - vy1)

        unmatched = [(i, v) for i, v in enumerate(vehicles) if i not in matched_v_indices]
        sorted_vehicles = sorted(unmatched, key=vehicle_area, reverse=True)[:8]
        dbnet_runs = 0
        dbnet_limit = 4 if is_night_glare else 2
        stage2_t0 = time.monotonic()

        for v_idx, v in sorted_vehicles:
            vx1, vy1, vx2, vy2 = v['bbox']
            vw, vh = vx2 - vx1, vy2 - vy1
            if vw < 40 or vh < 36:
                continue

            pad_x = int(vw * 0.10)
            pad_y = int(vh * 0.12)
            x0 = max(0, vx1 - pad_x)
            y0 = max(0, vy1 - pad_y)
            x1 = min(w, vx2 + pad_x)
            y1 = min(h, vy2 + pad_y)

            crop_w = x1 - x0
            crop_h = y1 - y0
            if crop_w < 40 or crop_h < 40:
                continue

            tile = frame[y0:y1, x0:x1].copy()
            tile_mask = mask[y0:y1, x0:x1]
            tile[tile_mask == 0] = 128

            # Step 2A: Dedicated YuNet License Plate Detector (full vehicle + daytime/night bumper zoom)
            vehicle_plate_found = self._run_yunet_on_roi(
                tile, x0, y0, crop_w, crop_h, frame, v, vehicles, seen_quads, detections, matched_v_indices,
                target_v_idx=v_idx, night_mode=is_night_glare
            )
            # Daytime/night lower-68% bumper band pass on taller vehicles (gives YuNet higher plate pixel resolution)
            if not vehicle_plate_found and crop_h >= 120 and (not is_night_glare):
                b_off = int(crop_h * 0.32)
                vehicle_plate_found = self._run_yunet_on_roi(
                    tile[b_off:, :], x0, y0 + b_off, crop_w, crop_h - b_off, frame, v, vehicles, seen_quads,
                    detections, matched_v_indices, target_v_idx=v_idx, night_mode=False
                )

            enh_tile = None
            if not vehicle_plate_found and is_night_glare:
                if night_frame is not None:
                    enh_tile = night_frame[y0:y1, x0:x1].copy()
                    enh_tile[tile_mask == 0] = 128
                else:
                    enh_tile = self._enhance_night_glare(tile, suppress_glare=True)
                # Focus lower 72% bumper band on tall vehicles to give YuNet sharper plate resolution
                if crop_h >= 120:
                    b_off = int(crop_h * 0.28)
                    vehicle_plate_found = self._run_yunet_on_roi(
                        enh_tile[b_off:, :], x0, y0 + b_off, crop_w, crop_h - b_off, frame, v, vehicles, seen_quads,
                        detections, matched_v_indices, target_v_idx=v_idx, night_mode=True
                    )
                if not vehicle_plate_found:
                    vehicle_plate_found = self._run_yunet_on_roi(
                        enh_tile, x0, y0, crop_w, crop_h, frame, v, vehicles, seen_quads, detections,
                        matched_v_indices, target_v_idx=v_idx, night_mode=True
                    )

            # Step 2A-Amb: Dedicated lower-44% rear-bumper zoom pass for ambulances whose plate was missed
            # (Force Traveller / Omni / Eeco rear yellow plates sit low on the bumper at ~50x20px on exit cams)
            if not vehicle_plate_found and v.get('name') == 'ambulance' and crop_h >= 90:
                b_amb = int(crop_h * 0.56)
                bumper_tile = tile[b_amb:, :]
                bumper_h = crop_h - b_amb
                if bumper_h >= 28:
                    vehicle_plate_found = self._run_yunet_on_roi(
                        bumper_tile, x0, y0 + b_amb, crop_w, bumper_h, frame, v, vehicles, seen_quads,
                        detections, matched_v_indices, target_v_idx=v_idx, night_mode=is_night_glare
                    )
                    if not vehicle_plate_found and is_night_glare and enh_tile is not None:
                        vehicle_plate_found = self._run_yunet_on_roi(
                            enh_tile[b_amb:, :], x0, y0 + b_amb, crop_w, bumper_h, frame, v, vehicles, seen_quads,
                            detections, matched_v_indices, target_v_idx=v_idx, night_mode=True
                        )
                    if not vehicle_plate_found:
                        db_bumper = enh_tile[b_amb:, :] if (is_night_glare and enh_tile is not None) else bumper_tile
                        try:
                            b_boxes, b_scores = self._detect_db_text(cv2.resize(db_bumper, (self.db_input_size, self.db_input_size)))
                        except Exception:
                            b_boxes, b_scores = None, None
                        if b_boxes is not None:
                            bsx = crop_w / float(self.db_input_size)
                            bsy = bumper_h / float(self.db_input_size)
                            for b_box, b_score in zip(b_boxes, b_scores):
                                b_quad = np.array(b_box, dtype=np.float64).reshape(-1, 2)
                                b_quad[:, 0] = b_quad[:, 0] * bsx + x0
                                b_quad[:, 1] = b_quad[:, 1] * bsy + (y0 + b_amb)
                                bx_r, by_r, bbw_r, bbh_r = cv2.boundingRect(b_quad.astype(np.int32))
                                if bbw_r < 18 or bbh_r < 7 or bbw_r > 520 or bbh_r > 150:
                                    continue
                                br = bbw_r / max(bbh_r, 1.0)
                                if br < 1.3 or br > 8.5:
                                    continue
                                ok_b, m_b = self._try_record_plate(
                                    frame, b_quad, float(b_score), v, vehicles, seen_quads, detections, night_mode=is_night_glare
                                )
                                if ok_b:
                                    vehicle_plate_found = True
                                    if m_b is not None:
                                        matched_v_indices.add(m_b)
                                    break

            # Step 2B: Fallback to DBNet only if YuNet didn't read this vehicle's plate and scan budget remains
            if not vehicle_plate_found and dbnet_runs < dbnet_limit and vw >= 90 and vh >= 70 and (time.monotonic() - stage2_t0) < 0.22:
                dbnet_runs += 1
                db_src = enh_tile if (is_night_glare and enh_tile is not None) else tile
                try:
                    boxes, scores = self._detect_db_text(cv2.resize(db_src, (self.db_input_size, self.db_input_size)))
                except Exception:
                    continue
                if boxes is None:
                    continue

                sx = crop_w / float(self.db_input_size)
                sy = crop_h / float(self.db_input_size)
                for box, score in zip(boxes, scores):
                    quad = np.array(box, dtype=np.float64).reshape(-1, 2)
                    quad[:, 0] = quad[:, 0] * sx + x0
                    quad[:, 1] = quad[:, 1] * sy + y0
                    x, y, bw, bh = cv2.boundingRect(quad.astype(np.int32))
                    if bw < 22 or bh < 8 or bw > 600 or bh > 180 or bw / max(bh, 1) < 1.2 or bw / max(bh, 1) > 9:
                        continue
                    cx, cy = int(x + bw / 2), int(y + bh / 2)
                    pad_w_chk = vw * 0.15
                    pad_h_chk = vh * 0.15
                    if not ((vx1 - pad_w_chk) <= cx <= (vx2 + pad_w_chk) and (vy1 - pad_h_chk) <= cy <= (vy2 + pad_h_chk)):
                        continue
                    if cy < mask.shape[0] and cx < mask.shape[1] and mask[cy, cx] == 0:
                        continue
                    self._try_record_plate(frame, quad, float(score), v, vehicles, seen_quads, detections, night_mode=is_night_glare)

        # Stage 2C: Check any unpaired glaring headlight clusters missed by Stage 1
        if is_night_glare and glare_pct >= 1.5 and self.plate_detector is not None and night_frame is not None:
            for rx0, ry0, rx1, ry1 in self._headlight_glare_rois(frame, vehicles, mask):
                if master_zone_pts and not _bbox_in_master_zone([rx0, ry0, rx1, ry1], w, h, master_zone_pts):
                    continue
                roi_enh = night_frame[ry0:ry1, rx0:rx1].copy()
                roi_mask = mask[ry0:ry1, rx0:rx1]
                roi_enh[roi_mask == 0] = 128
                synth_v = {'bbox': [rx0, ry0, rx1, ry1], 'score': 0.35, 'cls': 0, 'name': 'car'}
                if self._run_yunet_on_roi(roi_enh, rx0, ry0, rx1 - rx0, ry1 - ry0, frame, synth_v, vehicles, seen_quads, detections, matched_v_indices, night_mode=True):
                    vehicles.append(synth_v)

        return detections, vehicles
def _normalize_conf_key(plate):
    """Normalize a license plate to alphanumeric uppercase with OCR confusables mapped."""
    return _CLEAN_PLATE_RE.sub('', str(plate or '').upper()).translate(_VC_CONFUSABLE)


def _can_match_visit_candidate(v, ts, stream, role, gap_ms, grace_ms, allow_1edit=False):
    """Evaluate whether a sighting can attach to visit dict v under timed or exit-only rules."""
    if v.get('auto_closed'):
        return False, False
    if v.get('exit_confirmed'):
        if role == 'exit' and 0 <= (ts - v['last_ts']) <= 60000:
            return True, False
        return False, False
    dt = ts - v['last_ts']
    if gap_ms > 0:
        if dt < 0 or dt > gap_ms:
            return False, False
        if not allow_1edit:
            return True, False
        win_cross = grace_ms if grace_ms > 0 else gap_ms
        same_stream_jitter = (stream == v['last_stream'] and dt <= 25000)
        cross_cam_visit = (stream != v['last_stream'] and dt <= win_cross)
        return (same_stream_jitter or cross_cam_visit), False
    # Exit-Gate-Only mode (gap_ms == 0): auto-close stale un-exited visits on main Entry Gate re-entry (>= 6h)
    if role == 'entry' and (ts - v['entry_ts']) >= 6 * 3600000 and dt >= 6 * 3600000:
        return False, True
    if dt < 0:
        return False, False
    return True, False


def _apply_sighting_to_visit_dict(v, sid, stream, role, plate, conf_key, conf, ts, has_ph, has_pl, vtype, devices, gap_ms, is_new=False):
    """Merge a sighting into an in-memory visit summary dictionary consistently."""
    norm_vt = normalize_vehicle_type(vtype)
    conf_f = round(float(conf if conf is not None else 0.70), 3)
    v['reads_meta'].append([plate, conf_f, norm_vt])
    v['reads_count'] += 1
    v['all_plates_set'].add(plate)
    v['all_conf_set'].add(conf_key)

    slot = None
    for cam in v['cameras']:
        if cam['stream'] == stream:
            slot = cam
            break
    if slot is None:
        slot = {
            'id': None, 'photo_id': None, 'plate_id': None, 'stream': stream,
            'reads': 0, 'first': ts, 'last': ts, 'confidence': 0.0
        }
        v['cameras'].append(slot)
    slot['reads'] += 1
    if ts < slot['first']:
        slot['first'] = ts
    if ts > slot['last']:
        slot['last'] = ts
    slot['confidence'] = max(float(slot.get('confidence') or 0.0), float(conf or 0.0))
    if has_ph:
        slot['photo_id'] = sid
        slot['id'] = sid
        if has_pl:
            slot['plate_id'] = sid
    else:
        if has_pl and not slot.get('plate_id'):
            slot['plate_id'] = sid
        if slot.get('id') is None:
            slot['id'] = sid

    if is_new:
        v['exit_confirmed'] = 1 if role == 'exit' else 0
    elif role == 'exit' and (gap_ms > 0 or (ts - v['entry_ts']) >= 45000):
        v['exit_confirmed'] = 1

    v['last_id'] = sid
    v['last_stream'] = stream
    v['last_role'] = role
    v['last_ts'] = ts
    v['last_has_photo'] = 1 if has_ph else 0
    v['last_has_plate'] = 1 if has_pl else 0
    v['last_conf'] = float(conf or 0.0)

    pseudo_reads = [{'plate': rm[0], 'confidence': rm[1], 'vehicle_type': rm[2]} for rm in v['reads_meta']]
    v['plate'] = _pick_journey_plate(pseudo_reads)
    v['conf_key'] = _normalize_conf_key(v['plate']) or conf_key
    v['p3'] = v['conf_key'][:3] if len(v['conf_key']) >= 7 else ''
    v['s3'] = v['conf_key'][-3:] if len(v['conf_key']) >= 7 else ''
    v['vehicle_type'] = _pick_journey_vtype(pseudo_reads)

    streams_ord = [c['stream'] for c in v['cameras']]
    roles_ord = []
    has_cp = 0
    cam_names = []
    for st in streams_ord:
        d_info = devices.get(st, {})
        r_st = str(d_info.get('role') or 'unassigned').lower()
        if r_st not in roles_ord:
            roles_ord.append(r_st)
        if r_st == 'checkpoint' or (r_st not in ('entry', 'exit')):
            has_cp = 1
        c_nm = str(d_info.get('name') or st).strip().upper()
        if c_nm:
            cam_names.append(c_nm)
    v['has_checkpoint_cam'] = has_cp
    v['camera_streams_csv'] = ',' + ','.join(streams_ord) + ','
    v['camera_roles_csv'] = ',' + ','.join(roles_ord) + ','
    raw_clean_set = {_CLEAN_PLATE_RE.sub('', p) for p in v['all_plates_set']}
    blob_tokens = sorted(
        {t for t in (v['all_plates_set'] | raw_clean_set | v['all_conf_set'] | {s.upper() for s in streams_ord} | set(cam_names)) if t}
    )
    v['search_blob'] = ' '.join(blob_tokens)


class Store:
    def __init__(self, path):
        pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db_path = str(path)
        self._is_memory = (self.db_path == ':memory:' or 'mode=memory' in self.db_path)
        if self._is_memory:
            self.config_db_path = ':memory:'
            self.photos_db_path = ':memory:'
        else:
            p_obj = pathlib.Path(self.db_path)
            suf = p_obj.suffix or '.db'
            self.config_db_path = str(p_obj.with_name(f"{p_obj.stem}_config{suf}"))
            self.photos_db_path = str(p_obj.with_name(f"{p_obj.stem}_photos{suf}"))

        def _configure_sqlite(conn, cache_kb=-32768, mmap_bytes=268435456):
            conn.execute('PRAGMA journal_mode=WAL')
            for _pragma in (
                'PRAGMA synchronous=NORMAL',
                'PRAGMA temp_store=MEMORY',
                f'PRAGMA cache_size={cache_kb}',
                f'PRAGMA mmap_size={mmap_bytes}',
                'PRAGMA busy_timeout=30000',
            ):
                try:
                    conn.execute(_pragma)
                except Exception:
                    pass

        # 1. Records DB (lightweight metadata: sightings_meta, visits, vehicle_counts, alerts, overcrowding)
        self.db = sqlite3.connect(path, check_same_thread=False)
        _configure_sqlite(self.db, cache_kb=-32768, mmap_bytes=268435456)
        self.lock = threading.RLock()

        # 2. Config DB (tiny ~50KB dedicated DB: devices & settings/rules — zero lock contention with records!)
        self.config_db = sqlite3.connect(self.config_db_path, check_same_thread=False)
        _configure_sqlite(self.config_db, cache_kb=-4096, mmap_bytes=16777216)
        self.config_lock = threading.RLock()

        # 3. Photos DB (dedicated async JPEG BLOB store + RAM hot cache — never blocks records or config!)
        self.photos_db = sqlite3.connect(self.photos_db_path, check_same_thread=False)
        _configure_sqlite(self.photos_db, cache_kb=-16384, mmap_bytes=134217728)
        self.photos_lock = threading.RLock()
        self.photos_ro_lock = threading.RLock()
        self.photos_ro_db = None
        if not self._is_memory:
            try:
                p_uri = pathlib.Path(self.photos_db_path).resolve().as_uri() + '?mode=ro'
                self.photos_ro_db = sqlite3.connect(p_uri, uri=True, check_same_thread=False)
                for _pragma in ('PRAGMA temp_store=MEMORY', 'PRAGMA cache_size=-8192', 'PRAGMA busy_timeout=15000'):
                    try:
                        self.photos_ro_db.execute(_pragma)
                    except Exception:
                        pass
            except Exception:
                self.photos_ro_db = None

        self._photo_queue = queue.Queue(maxsize=512)
        self._plate_vtype_mem = {}
        self._plate_vtype_lock = threading.Lock()
        self._photo_mem = collections.OrderedDict()
        self._photo_mem_lock = threading.Lock()
        self._photo_mem_max = 96

        self._ro_pool_max = 8
        self._ro_conns = []
        self._ro_rr = 0
        self._ro_list_lock = threading.Lock()
        self._closed = False
        self._last_prune_mono = 0.0
        self._has_visits_fts = False
        self._max_visit_last_ts = 0
        self._cache_lock = threading.Lock()
        self._versions = {'meta': 0, 'devices': 0, 'rules': 0, 'sightings': 0, 'vc': 0, 'amb': 0, 'alerts': 0, 'crowd': 0, 'watchlist': 0}
        self._cache = {}
        self._inflight = {}
        self._devices_cache = None
        self._rules_cache = None
        self._watchlist_cache = None
        self._sightings_cols = None
        self._devices_cols = None

        # Initialize Photos DB schema + start dedicated async photo-writer thread
        with self.photos_lock:
            self.photos_db.executescript('''
                CREATE TABLE IF NOT EXISTS sighting_photos(id TEXT PRIMARY KEY, photo BLOB, plate_photo BLOB, ts INTEGER NOT NULL);
                CREATE INDEX IF NOT EXISTS sp_ts ON sighting_photos(ts);
                CREATE TABLE IF NOT EXISTS vc_photos(id TEXT PRIMARY KEY, photo BLOB, plate_photo BLOB, ts INTEGER NOT NULL);
                CREATE INDEX IF NOT EXISTS vcp2_ts ON vc_photos(ts);
                CREATE TABLE IF NOT EXISTS alert_photos(id TEXT PRIMARY KEY, photo BLOB, plate_photo BLOB, ts INTEGER NOT NULL);
                CREATE INDEX IF NOT EXISTS ap_ts ON alert_photos(ts);
                CREATE TABLE IF NOT EXISTS crowd_photos(id TEXT PRIMARY KEY, snapshot BLOB, ts INTEGER NOT NULL);
                CREATE INDEX IF NOT EXISTS cp_ts ON crowd_photos(ts);
            ''')
            self.photos_db.commit()
        self._photo_thread = threading.Thread(target=self._photo_writer_loop, daemon=True)
        self._photo_thread.start()

        # Initialize Config DB schema (devices + settings)
        with self.config_lock:
            self.config_db.executescript('''
                CREATE TABLE IF NOT EXISTS devices(stream TEXT PRIMARY KEY, name TEXT NOT NULL, role TEXT NOT NULL, anpr INTEGER NOT NULL DEFAULT 1, created_at INTEGER NOT NULL, url TEXT DEFAULT '', masks TEXT DEFAULT '[]', enabled INTEGER NOT NULL DEFAULT 1, gate_group TEXT DEFAULT '', count_enabled INTEGER NOT NULL DEFAULT 1, crowd_detection INTEGER NOT NULL DEFAULT 0, crowd_email_to TEXT DEFAULT '', long_stay_enabled INTEGER NOT NULL DEFAULT 0, long_stay_limit_min INTEGER DEFAULT NULL, standing_enabled INTEGER NOT NULL DEFAULT 0, standing_limit_min INTEGER DEFAULT NULL, standing_zone TEXT DEFAULT '', standing_email_to TEXT DEFAULT '', speed_enabled INTEGER NOT NULL DEFAULT 0, speed_limit_kmh REAL DEFAULT NULL, speed_calib TEXT DEFAULT '', speed_email_to TEXT DEFAULT '', reserved_zones TEXT DEFAULT '[]', master_zone_enabled INTEGER NOT NULL DEFAULT 0, master_zone TEXT DEFAULT '');
                CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS watchlist_vehicles(
                    id TEXT PRIMARY KEY,
                    plate TEXT NOT NULL,
                    conf_key TEXT NOT NULL,
                    list_type TEXT NOT NULL DEFAULT 'notify',
                    person_name TEXT DEFAULT '',
                    reason TEXT DEFAULT '',
                    camera_scope TEXT NOT NULL DEFAULT 'all',
                    email_to TEXT DEFAULT '',
                    enabled INTEGER NOT NULL DEFAULT 1,
                    hits_count INTEGER NOT NULL DEFAULT 0,
                    last_seen_at INTEGER DEFAULT NULL,
                    last_seen_camera TEXT DEFAULT '',
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS wl_conf_key ON watchlist_vehicles(conf_key);
                CREATE INDEX IF NOT EXISTS wl_type_ts ON watchlist_vehicles(list_type, created_at DESC);
            ''')
            for col, col_def in [
                ("url", "TEXT DEFAULT ''"),
                ("masks", "TEXT DEFAULT '[]'"),
                ("enabled", "INTEGER NOT NULL DEFAULT 1"),
                ("gate_group", "TEXT DEFAULT ''"),
                ("count_enabled", "INTEGER NOT NULL DEFAULT 1"),
                ("crowd_detection", "INTEGER NOT NULL DEFAULT 0"),
                ("crowd_email_to", "TEXT DEFAULT ''"),
                ("long_stay_enabled", "INTEGER NOT NULL DEFAULT 0"),
                ("long_stay_limit_min", "INTEGER DEFAULT NULL"),
                ("standing_enabled", "INTEGER NOT NULL DEFAULT 0"),
                ("standing_limit_min", "INTEGER DEFAULT NULL"),
                ("standing_zone", "TEXT DEFAULT ''"),
                ("standing_email_to", "TEXT DEFAULT ''"),
                ("speed_enabled", "INTEGER NOT NULL DEFAULT 0"),
                ("speed_limit_kmh", "REAL DEFAULT NULL"),
                ("speed_calib", "TEXT DEFAULT ''"),
                ("speed_email_to", "TEXT DEFAULT ''"),
                ("reserved_zones", "TEXT DEFAULT '[]'"),
                ("master_zone_enabled", "INTEGER NOT NULL DEFAULT 0"),
                ("master_zone", "TEXT DEFAULT ''"),
            ]:
                try:
                    self.config_db.execute(f"ALTER TABLE devices ADD COLUMN {col} {col_def}")
                except Exception:
                    pass
            self.config_db.commit()
            self._devices_cols = [r[1] for r in self.config_db.execute('PRAGMA table_info(devices)').fetchall()]
        with self.lock:
            self.db.executescript('''
                CREATE TABLE IF NOT EXISTS devices(stream TEXT PRIMARY KEY, name TEXT NOT NULL, role TEXT NOT NULL, anpr INTEGER NOT NULL DEFAULT 1, created_at INTEGER NOT NULL, url TEXT DEFAULT '', masks TEXT DEFAULT '[]', enabled INTEGER NOT NULL DEFAULT 1, gate_group TEXT DEFAULT '', count_enabled INTEGER NOT NULL DEFAULT 1, crowd_detection INTEGER NOT NULL DEFAULT 0, crowd_email_to TEXT DEFAULT '', long_stay_enabled INTEGER NOT NULL DEFAULT 0, long_stay_limit_min INTEGER DEFAULT NULL, standing_enabled INTEGER NOT NULL DEFAULT 0, standing_limit_min INTEGER DEFAULT NULL, standing_zone TEXT DEFAULT '', standing_email_to TEXT DEFAULT '', speed_enabled INTEGER NOT NULL DEFAULT 0, speed_limit_kmh REAL DEFAULT NULL, speed_calib TEXT DEFAULT '', speed_email_to TEXT DEFAULT '', reserved_zones TEXT DEFAULT '[]', master_zone_enabled INTEGER NOT NULL DEFAULT 0, master_zone TEXT DEFAULT '');
                CREATE TABLE IF NOT EXISTS sightings(id TEXT PRIMARY KEY, stream TEXT NOT NULL, plate TEXT NOT NULL, confidence REAL, ts INTEGER NOT NULL, photo BLOB, plate_photo BLOB);
                CREATE INDEX IF NOT EXISTS sight_plate ON sightings(plate, ts);
                CREATE INDEX IF NOT EXISTS sight_ts ON sightings(ts);
                CREATE TABLE IF NOT EXISTS sightings_meta(id TEXT PRIMARY KEY, stream TEXT NOT NULL, plate TEXT NOT NULL, conf_key TEXT NOT NULL, confidence REAL, ts INTEGER NOT NULL, has_photo INTEGER NOT NULL DEFAULT 0, has_plate_photo INTEGER NOT NULL DEFAULT 0, vehicle_type TEXT NOT NULL DEFAULT 'car');
                CREATE INDEX IF NOT EXISTS sm_ts ON sightings_meta(ts);
                CREATE INDEX IF NOT EXISTS sm_conf_ts ON sightings_meta(conf_key, ts DESC);
                CREATE INDEX IF NOT EXISTS sm_plate_ts ON sightings_meta(plate, ts DESC);
                CREATE TABLE IF NOT EXISTS visits(
                    visit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plate TEXT NOT NULL,
                    conf_key TEXT NOT NULL,
                    all_plates TEXT NOT NULL,
                    all_conf_plates TEXT NOT NULL,
                    p3 TEXT NOT NULL DEFAULT '',
                    s3 TEXT NOT NULL DEFAULT '',
                    vehicle_type TEXT NOT NULL DEFAULT 'car',
                    entry_id TEXT,
                    entry_stream TEXT NOT NULL,
                    entry_ts INTEGER NOT NULL,
                    entry_has_photo INTEGER NOT NULL DEFAULT 0,
                    entry_has_plate INTEGER NOT NULL DEFAULT 0,
                    entry_conf REAL DEFAULT 0,
                    last_id TEXT,
                    last_stream TEXT NOT NULL,
                    last_role TEXT NOT NULL DEFAULT 'checkpoint',
                    last_ts INTEGER NOT NULL,
                    last_has_photo INTEGER NOT NULL DEFAULT 0,
                    last_has_plate INTEGER NOT NULL DEFAULT 0,
                    last_conf REAL DEFAULT 0,
                    exit_confirmed INTEGER NOT NULL DEFAULT 0,
                    auto_closed INTEGER NOT NULL DEFAULT 0,
                    has_checkpoint_cam INTEGER NOT NULL DEFAULT 0,
                    reads_count INTEGER NOT NULL DEFAULT 1,
                    camera_streams_csv TEXT NOT NULL DEFAULT '',
                    camera_roles_csv TEXT NOT NULL DEFAULT '',
                    search_blob TEXT NOT NULL DEFAULT '',
                    cameras_json TEXT NOT NULL DEFAULT '[]',
                    reads_meta_json TEXT NOT NULL DEFAULT '[]'
                );
                CREATE INDEX IF NOT EXISTS idx_visits_entry_ts ON visits(entry_ts DESC);
                CREATE INDEX IF NOT EXISTS idx_visits_last_ts ON visits(last_ts DESC);
                CREATE INDEX IF NOT EXISTS idx_visits_conf_last ON visits(conf_key, last_ts DESC);
                CREATE INDEX IF NOT EXISTS idx_visits_vtype_entry ON visits(vehicle_type, entry_ts DESC);
                CREATE INDEX IF NOT EXISTS idx_visits_open_p3 ON visits(p3, last_ts DESC) WHERE exit_confirmed = 0 AND auto_closed = 0;
                CREATE INDEX IF NOT EXISTS idx_visits_open_s3 ON visits(s3, last_ts DESC) WHERE exit_confirmed = 0 AND auto_closed = 0;
                CREATE TABLE IF NOT EXISTS passages(id INTEGER PRIMARY KEY AUTOINCREMENT, stream TEXT NOT NULL, count INTEGER, ts INTEGER NOT NULL);
                CREATE INDEX IF NOT EXISTS passage_ts ON passages(ts);
                CREATE TABLE IF NOT EXISTS vehicle_counts(id TEXT PRIMARY KEY, stream TEXT NOT NULL, direction TEXT NOT NULL, vehicle_type TEXT NOT NULL, plate TEXT, track_id INTEGER, confidence REAL, ts INTEGER NOT NULL, gate_group TEXT DEFAULT '', merged_streams TEXT DEFAULT '', has_photo INTEGER NOT NULL DEFAULT 0, has_plate_photo INTEGER NOT NULL DEFAULT 0);
                CREATE INDEX IF NOT EXISTS vc_dir_ts ON vehicle_counts(direction, ts);
                CREATE INDEX IF NOT EXISTS vc_stream_ts ON vehicle_counts(stream, ts);
                CREATE INDEX IF NOT EXISTS vc_plate_dir ON vehicle_counts(plate, direction, ts);
                CREATE INDEX IF NOT EXISTS vc_ts ON vehicle_counts(ts);
                CREATE TABLE IF NOT EXISTS vehicle_count_photos(id TEXT PRIMARY KEY, photo BLOB, plate_photo BLOB, ts INTEGER NOT NULL);
                CREATE INDEX IF NOT EXISTS vcp_ts ON vehicle_count_photos(ts);
                CREATE TABLE IF NOT EXISTS ambulance_dispatches(id TEXT PRIMARY KEY, ref_id TEXT, plate TEXT, recipients TEXT NOT NULL, subject TEXT NOT NULL, note TEXT DEFAULT '', message_id TEXT DEFAULT '', ts INTEGER NOT NULL);
                CREATE INDEX IF NOT EXISTS amb_disp_ts ON ambulance_dispatches(ts);
                CREATE INDEX IF NOT EXISTS amb_disp_ref ON ambulance_dispatches(ref_id, ts);
                CREATE TABLE IF NOT EXISTS crowd_dispatches(id TEXT PRIMARY KEY, ref_id TEXT, stream TEXT, recipients TEXT NOT NULL, subject TEXT NOT NULL, note TEXT DEFAULT '', message_id TEXT DEFAULT '', ts INTEGER NOT NULL);
                CREATE INDEX IF NOT EXISTS crowd_disp_ts ON crowd_dispatches(ts);
                CREATE INDEX IF NOT EXISTS crowd_disp_ref ON crowd_dispatches(ref_id, ts);
                CREATE TABLE IF NOT EXISTS overcrowding_events(
                    id TEXT PRIMARY KEY,
                    stream TEXT NOT NULL,
                    camera_name TEXT NOT NULL,
                    vehicle_count INTEGER NOT NULL,
                    peak_count INTEGER NOT NULL,
                    threshold INTEGER NOT NULL,
                    duration_sec REAL NOT NULL DEFAULT 0,
                    breakdown TEXT DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'active',
                    ts INTEGER NOT NULL,
                    resolved_ts INTEGER,
                    snapshot BLOB
                );
                CREATE INDEX IF NOT EXISTS crowd_ev_ts ON overcrowding_events(ts);
                CREATE INDEX IF NOT EXISTS crowd_ev_stream_ts ON overcrowding_events(stream, ts);
                CREATE TABLE IF NOT EXISTS vehicle_alerts(id TEXT PRIMARY KEY, alert_type TEXT NOT NULL, stream TEXT NOT NULL, camera_name TEXT DEFAULT '', plate TEXT DEFAULT '', vehicle_type TEXT DEFAULT 'car', track_key TEXT DEFAULT '', status TEXT NOT NULL DEFAULT 'active', measured_val REAL DEFAULT 0, limit_val REAL DEFAULT 0, peak_val REAL DEFAULT 0, started_at INTEGER NOT NULL, triggered_at INTEGER NOT NULL, updated_at INTEGER NOT NULL, ended_at INTEGER DEFAULT NULL, details TEXT DEFAULT '', photo BLOB, plate_photo BLOB);
                CREATE INDEX IF NOT EXISTS valerts_type_ts ON vehicle_alerts(alert_type, triggered_at DESC);
                CREATE INDEX IF NOT EXISTS valerts_type_status_ts ON vehicle_alerts(alert_type, status, triggered_at DESC);
                CREATE INDEX IF NOT EXISTS valerts_status ON vehicle_alerts(status, alert_type, updated_at DESC);
                CREATE INDEX IF NOT EXISTS valerts_key ON vehicle_alerts(track_key, status);
                CREATE INDEX IF NOT EXISTS valerts_trig_ts ON vehicle_alerts(triggered_at DESC);
                CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS watchlist_vehicles(
                    id TEXT PRIMARY KEY,
                    plate TEXT NOT NULL,
                    conf_key TEXT NOT NULL,
                    list_type TEXT NOT NULL DEFAULT 'notify',
                    person_name TEXT DEFAULT '',
                    reason TEXT DEFAULT '',
                    camera_scope TEXT NOT NULL DEFAULT 'all',
                    email_to TEXT DEFAULT '',
                    enabled INTEGER NOT NULL DEFAULT 1,
                    hits_count INTEGER NOT NULL DEFAULT 0,
                    last_seen_at INTEGER DEFAULT NULL,
                    last_seen_camera TEXT DEFAULT '',
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS wl_conf_key ON watchlist_vehicles(conf_key);
                CREATE INDEX IF NOT EXISTS wl_type_ts ON watchlist_vehicles(list_type, created_at DESC);
            ''')
            try:
                self.db.executescript('''
                    CREATE VIRTUAL TABLE IF NOT EXISTS visits_fts USING fts5(
                        search_blob,
                        content='visits',
                        content_rowid='visit_id',
                        tokenize='trigram'
                    );
                    CREATE TRIGGER IF NOT EXISTS visits_ai AFTER INSERT ON visits BEGIN
                        INSERT INTO visits_fts(rowid, search_blob) VALUES (new.visit_id, new.search_blob);
                    END;
                    CREATE TRIGGER IF NOT EXISTS visits_ad AFTER DELETE ON visits BEGIN
                        INSERT INTO visits_fts(visits_fts, rowid, search_blob) VALUES ('delete', old.visit_id, old.search_blob);
                    END;
                    CREATE TRIGGER IF NOT EXISTS visits_au AFTER UPDATE OF search_blob ON visits BEGIN
                        INSERT INTO visits_fts(visits_fts, rowid, search_blob) VALUES ('delete', old.visit_id, old.search_blob);
                        INSERT INTO visits_fts(rowid, search_blob) VALUES (new.visit_id, new.search_blob);
                    END;
                ''')
                self._has_visits_fts = True
            except Exception as fts_err:
                self._has_visits_fts = False
                print("FTS5 trigram unavailable (using indexed fallback):", fts_err)
            for tbl, col, col_def in [
                ("devices", "url", "TEXT DEFAULT ''"),
                ("devices", "masks", "TEXT DEFAULT '[]'"),
                ("devices", "enabled", "INTEGER NOT NULL DEFAULT 1"),
                ("devices", "gate_group", "TEXT DEFAULT ''"),
                ("devices", "count_enabled", "INTEGER NOT NULL DEFAULT 1"),
                ("devices", "crowd_detection", "INTEGER NOT NULL DEFAULT 0"),
                ("devices", "crowd_email_to", "TEXT DEFAULT ''"),
                ("devices", "long_stay_enabled", "INTEGER NOT NULL DEFAULT 0"),
                ("devices", "long_stay_limit_min", "INTEGER DEFAULT NULL"),
                ("devices", "standing_enabled", "INTEGER NOT NULL DEFAULT 0"),
                ("devices", "standing_limit_min", "INTEGER DEFAULT NULL"),
                ("devices", "standing_zone", "TEXT DEFAULT ''"),
                ("devices", "standing_email_to", "TEXT DEFAULT ''"),
                ("devices", "speed_enabled", "INTEGER NOT NULL DEFAULT 0"),
                ("devices", "speed_limit_kmh", "REAL DEFAULT NULL"),
                ("devices", "speed_calib", "TEXT DEFAULT ''"),
                ("devices", "speed_email_to", "TEXT DEFAULT ''"),
                ("devices", "reserved_zones", "TEXT DEFAULT '[]'"),
                ("devices", "master_zone_enabled", "INTEGER NOT NULL DEFAULT 0"),
                ("devices", "master_zone", "TEXT DEFAULT ''"),
                ("sightings", "vehicle_type", "TEXT DEFAULT 'car'"),
                ("vehicle_counts", "gate_group", "TEXT DEFAULT ''"),
                ("vehicle_counts", "merged_streams", "TEXT DEFAULT ''"),
                ("vehicle_counts", "has_photo", "INTEGER NOT NULL DEFAULT 0"),
                ("vehicle_counts", "has_plate_photo", "INTEGER NOT NULL DEFAULT 0"),
                ("vehicle_alerts", "has_photo", "INTEGER NOT NULL DEFAULT 0"),
                ("vehicle_alerts", "has_plate_photo", "INTEGER NOT NULL DEFAULT 0"),
                ("overcrowding_events", "has_snapshot", "INTEGER NOT NULL DEFAULT 0"),
            ]:
                try:
                    self.db.execute(f"ALTER TABLE {tbl} ADD COLUMN {col} {col_def}")
                except Exception:
                    pass
            try:
                self.db.execute("CREATE INDEX IF NOT EXISTS vc_dir_grp_ts ON vehicle_counts(direction, gate_group, ts)")
            except Exception:
                pass
            try:
                self.db.execute(
                    "CREATE INDEX IF NOT EXISTS sight_ts_meta ON sightings(ts, stream, plate, confidence, vehicle_type, (photo IS NOT NULL), (plate_photo IS NOT NULL))"
                )
            except Exception:
                pass
            self._sightings_cols = [r[1] for r in self.db.execute('PRAGMA table_info(sightings)').fetchall()]
            # Clear any transient standing or overcrowding rows left over from an earlier process run
            try:
                self.db.execute("DELETE FROM vehicle_alerts WHERE alert_type='standing'")
                self.db.execute("DELETE FROM overcrowding_events")
            except Exception:
                pass
            self.db.commit()
            try:
                states_sql = "','".join(s.upper() for s in INDIAN_STATES)
                self.db.execute("DELETE FROM sightings WHERE plate LIKE 'EX1T%' OR plate LIKE 'NO4L%' OR plate LIKE 'MEDAN%' OR plate LIKE 'GATE%' OR length(plate) < 8")
                self.db.execute(f"DELETE FROM sightings WHERE substr(plate, 1, 2) NOT IN ('{states_sql}')")
                self.db.commit()
            except Exception:
                pass
            # Auto-migrate existing devices & settings from legacy single DB into dedicated config.db (<5ms)
            try:
                with self.config_lock:
                    cfg_dev_cnt = self.config_db.execute("SELECT COUNT(*) FROM devices").fetchone()[0]
                    if cfg_dev_cnt == 0:
                        leg_cols = [r[1] for r in self.db.execute('PRAGMA table_info(devices)').fetchall()]
                        common_cols = [c for c in leg_cols if c in self._devices_cols]
                        if common_cols:
                            leg_rows = self.db.execute(f"SELECT {','.join(common_cols)} FROM devices").fetchall()
                            if leg_rows:
                                ph_d = ','.join(['?'] * len(common_cols))
                                self.config_db.executemany(
                                    f"INSERT OR IGNORE INTO devices({','.join(common_cols)}) VALUES({ph_d})",
                                    leg_rows
                                )
                    cfg_set_cnt = self.config_db.execute("SELECT COUNT(*) FROM settings").fetchone()[0]
                    if cfg_set_cnt == 0:
                        leg_settings = self.db.execute("SELECT key, value FROM settings").fetchall()
                        if leg_settings:
                            self.config_db.executemany(
                                "INSERT OR IGNORE INTO settings(key, value) VALUES(?, ?)",
                                leg_settings
                            )
                    self.config_db.commit()
                    final_dev_cnt = self.config_db.execute("SELECT COUNT(*) FROM devices").fetchone()[0]
                if final_dev_cnt == 0:
                    for d in DEFAULT_VEHICLE_DEVICES:
                        self.add_device(d['stream'], d['name'], d['role'], d['anpr'], d['url'])
            except Exception as e:
                print("Config DB migration/seed note:", e)
            self._sync_sightings_meta()
            sm_cnt = self.db.execute("SELECT COUNT(*) FROM sightings_meta").fetchone()[0]
            vis_cnt = self.db.execute("SELECT COUNT(*) FROM visits").fetchone()[0]
            schema_ver = self.setting('visits_schema_v', None)
            if schema_ver != '1' or (sm_cnt > 0 and vis_cnt == 0):
                self.rebuild_visits()
                self.set_setting('visits_schema_v', '1')
            self._max_visit_last_ts = int(self.db.execute("SELECT COALESCE(MAX(last_ts), 0) FROM visits").fetchone()[0] or 0)
        if not self._is_memory:
            print(f"[Store] 3-DB ready -> config={pathlib.Path(self.config_db_path).name} | records={pathlib.Path(self.db_path).name} | photos={pathlib.Path(self.photos_db_path).name} (async)", flush=True)
    def _read_conn(self):
        """Return a pooled read-only WAL connection and its per-connection RLock (bounded pool to prevent FD/RAM leaks under ThreadingHTTPServer)."""
        if self._is_memory or self._closed:
            return self.db, self.lock
        with self._ro_list_lock:
            if self._closed:
                return self.db, self.lock
            pool_len = len(self._ro_conns)
            if pool_len >= self._ro_pool_max:
                slot = self._ro_conns[self._ro_rr % pool_len]
                self._ro_rr = (self._ro_rr + 1) % pool_len
                return slot
        try:
            uri = pathlib.Path(self.db_path).resolve().as_uri() + '?mode=ro'
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            for _pragma in (
                'PRAGMA temp_store=MEMORY',
                'PRAGMA cache_size=-8192',
                'PRAGMA mmap_size=67108864',
                'PRAGMA busy_timeout=15000',
                'PRAGMA query_only=ON',
            ):
                try:
                    conn.execute(_pragma)
                except Exception:
                    pass
            slot = (conn, threading.RLock())
            extra_conn = None
            with self._ro_list_lock:
                if self._closed:
                    extra_conn = conn
                    slot = (self.db, self.lock)
                elif len(self._ro_conns) < self._ro_pool_max:
                    self._ro_conns.append(slot)
                else:
                    extra_conn = conn
                    pool_len = len(self._ro_conns)
                    slot = self._ro_conns[self._ro_rr % pool_len]
                    self._ro_rr = (self._ro_rr + 1) % pool_len
            if extra_conn is not None:
                try:
                    extra_conn.close()
                except Exception:
                    pass
            return slot
        except Exception:
            return self.db, self.lock
    def _photo_writer_loop(self):
        """Dedicated background writer for photos.db (batched commits so JPEG BLOBs never stall records.db or config.db)."""
        while True:
            try:
                first = self._photo_queue.get()
            except Exception:
                return
            if first is None:
                self._photo_queue.task_done()
                return
            batch = [first]
            while len(batch) < 16:
                try:
                    nxt = self._photo_queue.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    self._photo_queue.task_done()
                    # Commit accumulated batch then exit cleanly
                    try:
                        self._apply_photo_batch(batch)
                    except Exception:
                        pass
                    for _ in batch:
                        self._photo_queue.task_done()
                    return
                batch.append(nxt)
            try:
                self._apply_photo_batch(batch)
            except Exception as exc:
                print(f"[Store] async photo writer notice: {exc}", flush=True)
            finally:
                for _ in batch:
                    self._photo_queue.task_done()

    def _apply_photo_batch(self, batch):
        with self.photos_lock:
            if self._closed:
                return
            for op in batch:
                action = op[0]
                if action == 'sighting':
                    _, sid, ts_val, photo, plate_photo = op
                    ex = self.photos_db.execute('SELECT photo, plate_photo FROM sighting_photos WHERE id=?', (sid,)).fetchone()
                    ph = photo if photo is not None else (ex[0] if ex else None)
                    pl = plate_photo if plate_photo is not None else (ex[1] if ex else None)
                    self.photos_db.execute(
                        'INSERT OR REPLACE INTO sighting_photos(id, photo, plate_photo, ts) VALUES(?,?,?,?)',
                        (sid, ph, pl, int(ts_val))
                    )
                elif action == 'vc':
                    _, row_id, ts_val, photo, plate_photo, merge_larger = op
                    ex = self.photos_db.execute('SELECT LENGTH(photo), photo, plate_photo FROM vc_photos WHERE id=?', (row_id,)).fetchone()
                    ex_len = int(ex[0] or 0) if ex else 0
                    ex_ph = ex[1] if ex else None
                    ex_pl = ex[2] if ex else None
                    if merge_larger:
                        best_ph = photo if (photo and (ex_ph is None or len(photo) >= int(ex_len * 0.85))) else ex_ph
                    else:
                        best_ph = photo if photo is not None else ex_ph
                    best_pl = plate_photo if plate_photo is not None else ex_pl
                    if best_ph or best_pl:
                        self.photos_db.execute(
                            'INSERT OR REPLACE INTO vc_photos(id, photo, plate_photo, ts) VALUES(?,?,?,?)',
                            (row_id, best_ph, best_pl, int(ts_val))
                        )
                elif action == 'vc_del':
                    _, row_id = op
                    self.photos_db.execute('DELETE FROM vc_photos WHERE id=?', (row_id,))
                elif action == 'alert':
                    _, aid, ts_val, photo, plate_photo = op
                    ex = self.photos_db.execute('SELECT photo, plate_photo FROM alert_photos WHERE id=?', (aid,)).fetchone()
                    ph = photo if photo is not None else (ex[0] if ex else None)
                    pl = plate_photo if plate_photo is not None else (ex[1] if ex else None)
                    if ph or pl:
                        self.photos_db.execute(
                            'INSERT OR REPLACE INTO alert_photos(id, photo, plate_photo, ts) VALUES(?,?,?,?)',
                            (aid, ph, pl, int(ts_val))
                        )
                elif action == 'crowd':
                    _, eid, ts_val, snapshot = op
                    if snapshot is not None:
                        self.photos_db.execute(
                            'INSERT OR REPLACE INTO crowd_photos(id, snapshot, ts) VALUES(?,?,?)',
                            (eid, snapshot, int(ts_val))
                        )
                elif action == 'crowd_clear':
                    self.photos_db.execute('DELETE FROM crowd_photos')
                elif action == 'prune':
                    _, cutoff_30, cutoff_90 = op
                    self.photos_db.execute('DELETE FROM sighting_photos WHERE ts<?', (cutoff_30,))
                    self.photos_db.execute('DELETE FROM vc_photos WHERE ts<?', (cutoff_30,))
                    self.photos_db.execute('DELETE FROM crowd_photos WHERE ts<?', (cutoff_30,))
                    self.photos_db.execute('DELETE FROM alert_photos WHERE ts<?', (cutoff_90,))
            self.photos_db.commit()

    def _enqueue_photo(self, kind, row_id, ts_val, photo=None, plate_photo=None, merge_larger=False):
        if not row_id or (photo is None and plate_photo is None):
            return
        mem_key = (kind, str(row_id))
        with self._photo_mem_lock:
            prev = self._photo_mem.get(mem_key) or (None, None)
            if merge_larger and prev[0] is not None and photo is not None:
                m_ph = photo if len(photo) >= int(len(prev[0]) * 0.85) else prev[0]
            else:
                m_ph = photo if photo is not None else prev[0]
            m_pl = plate_photo if plate_photo is not None else prev[1]
            self._photo_mem[mem_key] = (m_ph, m_pl)
            self._photo_mem.move_to_end(mem_key)
            while len(self._photo_mem) > self._photo_mem_max:
                self._photo_mem.popitem(last=False)
        if kind == 'sighting':
            op = ('sighting', str(row_id), int(ts_val), photo, plate_photo)
        elif kind == 'vc':
            op = ('vc', str(row_id), int(ts_val), photo, plate_photo, bool(merge_larger))
        elif kind == 'alert':
            op = ('alert', str(row_id), int(ts_val), photo, plate_photo)
        elif kind == 'crowd':
            op = ('crowd', str(row_id), int(ts_val), photo)
        else:
            return
        try:
            self._photo_queue.put_nowait(op)
        except queue.Full:
            try:
                self._apply_photo_batch([op])
            except Exception:
                pass

    def _read_photo(self, kind, row_id, col='photo'):
        if not row_id:
            return None
        rid = str(row_id)
        with self._photo_mem_lock:
            cached = self._photo_mem.get((kind, rid))
            if cached is not None:
                val = cached[1] if col == 'plate_photo' else cached[0]
                if val is not None:
                    return bytes(val)
        tbl_map = {
            'sighting': ('sighting_photos', 'plate_photo' if col == 'plate_photo' else 'photo'),
            'vc': ('vc_photos', 'plate_photo' if col == 'plate_photo' else 'photo'),
            'alert': ('alert_photos', 'plate_photo' if col == 'plate_photo' else 'photo'),
            'crowd': ('crowd_photos', 'snapshot'),
        }
        if kind in tbl_map:
            ptbl, pcol = tbl_map[kind]
            pconn = self.photos_ro_db if (self.photos_ro_db is not None and not self._closed) else self.photos_db
            plock = self.photos_ro_lock if (self.photos_ro_db is not None and not self._closed) else self.photos_lock
            try:
                with plock:
                    prow = pconn.execute(f'SELECT {pcol} FROM {ptbl} WHERE id=?', (rid,)).fetchone()
                if prow and prow[0]:
                    return bytes(prow[0])
            except Exception:
                pass
        return None

    def flush_photos(self, timeout=5.0):
        """Wait until all queued async photo writes have committed to photos.db."""
        q = getattr(self, '_photo_queue', None)
        if q is None:
            return True
        deadline = time.monotonic() + max(0.05, float(timeout))
        with q.all_tasks_done:
            while q.unfinished_tasks > 0:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                q.all_tasks_done.wait(timeout=min(0.1, rem))
        return True

    def close(self):
        """Flush async photos and close all 3 SQLite DB connections safely."""
        try:
            self.flush_photos(timeout=3.0)
        except Exception:
            pass
        try:
            self._photo_queue.put_nowait(None)
        except Exception:
            pass
        if getattr(self, '_photo_thread', None) is not None:
            try:
                self._photo_thread.join(timeout=2.0)
            except Exception:
                pass
        self._closed = True
        with self._ro_list_lock:
            ro_list = list(self._ro_conns)
            self._ro_conns.clear()
        for entry in ro_list:
            c = entry[0] if isinstance(entry, tuple) else entry
            slock = entry[1] if isinstance(entry, tuple) else contextlib.nullcontext()
            with slock:
                try:
                    c.close()
                except Exception:
                    pass
        if getattr(self, 'photos_ro_db', None) is not None:
            with self.photos_ro_lock:
                try:
                    self.photos_ro_db.close()
                except Exception:
                    pass
        with self.photos_lock:
            try:
                self.photos_db.close()
            except Exception:
                pass
        with self.config_lock:
            try:
                self.config_db.close()
            except Exception:
                pass
        with self.lock:
            try:
                self.db.close()
            except Exception:
                pass
    def _sync_sightings_meta(self):
        """Ensure BLOB-free sightings_meta table stays in sync with sightings."""
        with self.lock:
            states_sql = "','".join(s.upper() for s in INDIAN_STATES)
            try:
                self.db.execute("DELETE FROM sightings_meta WHERE plate LIKE 'EX1T%' OR plate LIKE 'NO4L%' OR plate LIKE 'MEDAN%' OR plate LIKE 'GATE%' OR length(plate) < 8")
                self.db.execute(f"DELETE FROM sightings_meta WHERE substr(plate, 1, 2) NOT IN ('{states_sql}')")
            except Exception:
                pass
            s_cnt = self.db.execute('SELECT COUNT(*) FROM sightings').fetchone()[0]
            m_cnt = self.db.execute('SELECT COUNT(*) FROM sightings_meta').fetchone()[0]
            if s_cnt == m_cnt:
                return
            self.db.execute('DELETE FROM sightings_meta WHERE id NOT IN (SELECT id FROM sightings)')
            cols = self._sightings_cols or [r[1] for r in self.db.execute('PRAGMA table_info(sightings)').fetchall()]
            self._sightings_cols = cols
            v_expr = "COALESCE(vehicle_type,'car')" if 'vehicle_type' in cols else "'car'"
            cur = self.db.execute(
                f"SELECT id, stream, plate, confidence, ts, (photo IS NOT NULL), (plate_photo IS NOT NULL), {v_expr} "
                "FROM sightings WHERE id NOT IN (SELECT id FROM sightings_meta) ORDER BY ts"
            )
            batch = []
            for r in cur:
                p_up = str(r[2] or '').upper()
                batch.append((
                    r[0], r[1], p_up, _normalize_conf_key(p_up),
                    r[3], int(r[4]), int(bool(r[5])), int(bool(r[6])), normalize_vehicle_type(r[7])
                ))
                if len(batch) >= 5000:
                    self.db.executemany(
                        'INSERT OR REPLACE INTO sightings_meta(id,stream,plate,conf_key,confidence,ts,has_photo,has_plate_photo,vehicle_type) VALUES(?,?,?,?,?,?,?,?,?)',
                        batch
                    )
                    batch.clear()
            if batch:
                self.db.executemany(
                    'INSERT OR REPLACE INTO sightings_meta(id,stream,plate,conf_key,confidence,ts,has_photo,has_plate_photo,vehicle_type) VALUES(?,?,?,?,?,?,?,?,?)',
                    batch
                )
            self.db.commit()
    def maybe_prune_retention(self, now_ms=None):
        """Run 30-day retention cleanup at most once every 600s instead of per-insert."""
        now_mono = time.monotonic()
        if (now_mono - self._last_prune_mono) < 600.0:
            return False
        self._last_prune_mono = now_mono
        cutoff = int((now_ms if now_ms is not None else time.time() * 1000) - 30 * 86400000)
        cutoff_90 = int((now_ms if now_ms is not None else time.time() * 1000) - 90 * 86400000)
        with self.lock:
            c1 = self.db.execute('DELETE FROM sightings WHERE ts<?', (cutoff,)).rowcount
            self.db.execute('DELETE FROM sightings_meta WHERE ts<?', (cutoff,))
            c2 = self.db.execute('DELETE FROM visits WHERE last_ts<?', (cutoff,)).rowcount
            self.db.execute('DELETE FROM passages WHERE ts<?', (cutoff,))
            self.db.execute('DELETE FROM vehicle_count_photos WHERE ts<?', (cutoff,))
            self.db.commit()
        try:
            self._photo_queue.put_nowait(('prune', cutoff, cutoff_90))
        except Exception:
            pass
        if c1 or c2:
            self._bump_version('sightings')
        return True
    @staticmethod
    def _row_to_visit_state(row):
        all_p = [p for p in str(row[3] or '').split(',') if p]
        all_c = [c for c in str(row[4] or '').split(',') if c]
        try:
            cams = json.loads(row[28]) if row[28] else []
        except Exception:
            cams = []
        try:
            rmeta = json.loads(row[29]) if row[29] else []
        except Exception:
            rmeta = []
        return {
            'visit_id': row[0],
            'plate': row[1],
            'conf_key': row[2],
            'all_plates_set': set(all_p),
            'all_conf_set': set(all_c),
            'p3': row[5] or '',
            's3': row[6] or '',
            'vehicle_type': row[7] or 'car',
            'entry_id': row[8],
            'entry_stream': row[9],
            'entry_ts': int(row[10]),
            'entry_has_photo': int(row[11] or 0),
            'entry_has_plate': int(row[12] or 0),
            'entry_conf': float(row[13] or 0.0),
            'last_id': row[14],
            'last_stream': row[15],
            'last_role': row[16] or 'checkpoint',
            'last_ts': int(row[17]),
            'last_has_photo': int(row[18] or 0),
            'last_has_plate': int(row[19] or 0),
            'last_conf': float(row[20] or 0.0),
            'exit_confirmed': int(row[21] or 0),
            'auto_closed': int(row[22] or 0),
            'has_checkpoint_cam': int(row[23] or 0),
            'reads_count': int(row[24] or 1),
            'camera_streams_csv': row[25] or '',
            'camera_roles_csv': row[26] or '',
            'search_blob': row[27] or '',
            'cameras': cams,
            'reads_meta': rmeta,
        }
    @staticmethod
    def _visit_insert_params(v):
        return (
            v['plate'], v['conf_key'], ','.join(sorted(v['all_plates_set'])), ','.join(sorted(v['all_conf_set'])),
            v['p3'], v['s3'], v['vehicle_type'], v['entry_id'], v['entry_stream'], v['entry_ts'],
            v['entry_has_photo'], v['entry_has_plate'], v['entry_conf'], v['last_id'], v['last_stream'],
            v['last_role'], v['last_ts'], v['last_has_photo'], v['last_has_plate'], v['last_conf'],
            v['exit_confirmed'], v['auto_closed'], v['has_checkpoint_cam'], v['reads_count'],
            v['camera_streams_csv'], v['camera_roles_csv'], v['search_blob'],
            json.dumps(v['cameras'], separators=(',', ':')), json.dumps(v['reads_meta'], separators=(',', ':'))
        )
    def rebuild_visits(self, since_ts=None):
        """Materialize visits (and FTS5 trigram index) from sightings_meta under current journey rules."""
        rules = self.rules()
        devices = {d['stream']: d for d in self.devices()}
        gap_ms = rules['visit_gap_min'] * 60000
        grace_ms = rules['exit_grace_min'] * 60000
        with self.lock:
            rebuild_from_ts = None
            if since_ts is not None and gap_ms > 0:
                cut = int(since_ts) - max(gap_ms, grace_ms, 3600000) * 2
                if cut > 0:
                    for _ in range(8):
                        row_min = self.db.execute('SELECT MIN(entry_ts) FROM visits WHERE last_ts >= ?', (cut,)).fetchone()
                        min_e = int(row_min[0]) if (row_min and row_min[0] is not None) else cut
                        if min_e >= cut:
                            rebuild_from_ts = cut
                            break
                        if min_e <= 0:
                            break
                        cut = min_e

            if rebuild_from_ts is not None:
                self.db.execute('DELETE FROM visits WHERE entry_ts >= ?', (rebuild_from_ts,))
                rows = self.db.execute(
                    'SELECT id, stream, plate, conf_key, confidence, ts, has_photo, has_plate_photo, vehicle_type '
                    'FROM sightings_meta WHERE ts >= ? ORDER BY ts, rowid',
                    (rebuild_from_ts,)
                ).fetchall()
            else:
                self.db.execute('DELETE FROM visits')
                rows = self.db.execute(
                    'SELECT id, stream, plate, conf_key, confidence, ts, has_photo, has_plate_photo, vehicle_type '
                    'FROM sightings_meta ORDER BY ts, rowid'
                ).fetchall()

            built = []
            exact_buckets = collections.defaultdict(list)
            p3_buckets = collections.defaultdict(list)
            s3_buckets = collections.defaultdict(list)

            for r in rows:
                sid, stream, plate_raw, conf_raw, conf_score, ts_val, has_ph, has_pl, vtype = r
                plate = str(plate_raw or '').upper()
                conf_key = conf_raw or _normalize_conf_key(plate)
                if not plate or not conf_key:
                    continue
                ts = int(ts_val)
                role = str(devices.get(stream, {}).get('role') or 'checkpoint').lower()
                matched = None
                to_auto_close = None

                for v in reversed(exact_buckets.get(conf_key, ())):
                    ok, should_close = _can_match_visit_candidate(v, ts, stream, role, gap_ms, grace_ms, allow_1edit=False)
                    if should_close:
                        to_auto_close = v
                        break
                    if ok:
                        matched = v
                        break

                if matched is None and to_auto_close is None and len(conf_key) >= 7:
                    pk, sk = conf_key[:3], conf_key[-3:]
                    p3_list = p3_buckets.get(pk)
                    s3_list = s3_buckets.get(sk)
                    if gap_ms > 0:
                        if p3_list and len(p3_list) > 24:
                            p3_list = [v for v in p3_list if ts - v['last_ts'] <= gap_ms and not v['exit_confirmed'] and not v['auto_closed']]
                            p3_buckets[pk] = p3_list
                        if s3_list and len(s3_list) > 24:
                            s3_list = [v for v in s3_list if ts - v['last_ts'] <= gap_ms and not v['exit_confirmed'] and not v['auto_closed']]
                            s3_buckets[sk] = s3_list
                    cands = {}
                    for bucket in (p3_list, s3_list):
                        if not bucket:
                            continue
                        for v in bucket:
                            if v['exit_confirmed'] or v['auto_closed']:
                                continue
                            if gap_ms > 0 and (ts - v['last_ts']) > gap_ms:
                                continue
                            cands[v['_idx']] = v
                    for _, v in sorted(cands.items(), key=lambda kv: kv[0], reverse=True):
                        ok, should_close = _can_match_visit_candidate(v, ts, stream, role, gap_ms, grace_ms, allow_1edit=True)
                        if should_close:
                            if any(_fast_confusable_1edit(ck, conf_key) for ck in v['all_conf_set']):
                                to_auto_close = v
                                break
                            continue
                        if ok and any(_fast_confusable_1edit(ck, conf_key) for ck in v['all_conf_set']):
                            matched = v
                            break

                if to_auto_close is not None:
                    to_auto_close['auto_closed'] = 1
                    matched = None

                is_new = False
                if matched is None:
                    is_new = True
                    matched = {
                        '_idx': len(built),
                        'plate': plate,
                        'conf_key': conf_key,
                        'all_plates_set': set(),
                        'all_conf_set': set(),
                        'p3': '',
                        's3': '',
                        'vehicle_type': normalize_vehicle_type(vtype),
                        'entry_id': sid,
                        'entry_stream': stream,
                        'entry_ts': ts,
                        'entry_has_photo': int(bool(has_ph)),
                        'entry_has_plate': int(bool(has_pl)),
                        'entry_conf': float(conf_score or 0.0),
                        'last_id': sid,
                        'last_stream': stream,
                        'last_role': role,
                        'last_ts': ts,
                        'last_has_photo': int(bool(has_ph)),
                        'last_has_plate': int(bool(has_pl)),
                        'last_conf': float(conf_score or 0.0),
                        'exit_confirmed': 0,
                        'auto_closed': 0,
                        'has_checkpoint_cam': 0,
                        'reads_count': 0,
                        'camera_streams_csv': '',
                        'camera_roles_csv': '',
                        'search_blob': '',
                        'cameras': [],
                        'reads_meta': [],
                        '_b_keys': set(),
                        '_p3_keys': set(),
                        '_s3_keys': set(),
                    }
                    built.append(matched)

                _apply_sighting_to_visit_dict(
                    matched, sid, stream, role, plate, conf_key, conf_score, ts,
                    bool(has_ph), bool(has_pl), vtype, devices, gap_ms, is_new=is_new
                )
                for ck_item in (conf_key, matched['conf_key']):
                    if ck_item and ck_item not in matched['_b_keys']:
                        matched['_b_keys'].add(ck_item)
                        exact_buckets[ck_item].append(matched)
                    if len(ck_item) >= 7:
                        pk_i, sk_i = ck_item[:3], ck_item[-3:]
                        if pk_i not in matched['_p3_keys']:
                            matched['_p3_keys'].add(pk_i)
                            p3_buckets[pk_i].append(matched)
                        if sk_i not in matched['_s3_keys']:
                            matched['_s3_keys'].add(sk_i)
                            s3_buckets[sk_i].append(matched)

            insert_sql = '''
                INSERT INTO visits(
                    plate, conf_key, all_plates, all_conf_plates, p3, s3, vehicle_type,
                    entry_id, entry_stream, entry_ts, entry_has_photo, entry_has_plate, entry_conf,
                    last_id, last_stream, last_role, last_ts, last_has_photo, last_has_plate, last_conf,
                    exit_confirmed, auto_closed, has_checkpoint_cam, reads_count,
                    camera_streams_csv, camera_roles_csv, search_blob, cameras_json, reads_meta_json
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            '''
            if built:
                self.db.executemany(insert_sql, [self._visit_insert_params(v) for v in built])
            self.db.commit()
            self._max_visit_last_ts = int(self.db.execute('SELECT COALESCE(MAX(last_ts), 0) FROM visits').fetchone()[0] or 0)
        self._bump_version('sightings')
    def _append_sighting_to_visits_locked(self, sid, stream, plate, conf_key, conf_score, ts, has_ph, has_pl, vtype):
        """Incrementally attach a newly saved chronological sighting into visits (caller holds self.lock)."""
        rules = self.rules()
        gap_ms = rules['visit_gap_min'] * 60000
        grace_ms = rules['exit_grace_min'] * 60000
        if ts < self._max_visit_last_ts:
            self.rebuild_visits(since_ts=ts if gap_ms > 0 else None)
            return
        devices = {d['stream']: d for d in self.devices()}
        role = str(devices.get(stream, {}).get('role') or 'checkpoint').lower()
        visit_cols = (
            'visit_id, plate, conf_key, all_plates, all_conf_plates, p3, s3, vehicle_type, '
            'entry_id, entry_stream, entry_ts, entry_has_photo, entry_has_plate, entry_conf, '
            'last_id, last_stream, last_role, last_ts, last_has_photo, last_has_plate, last_conf, '
            'exit_confirmed, auto_closed, has_checkpoint_cam, reads_count, '
            'camera_streams_csv, camera_roles_csv, search_blob, cameras_json, reads_meta_json'
        )
        matched = None
        to_auto_close = None
        min_last = (ts - gap_ms) if gap_ms > 0 else 0
        exact_rows = self.db.execute(
            f'SELECT {visit_cols} FROM visits WHERE conf_key=? AND auto_closed=0 AND last_ts>=? ORDER BY last_ts DESC, visit_id DESC LIMIT 6',
            (conf_key, min_last)
        ).fetchall()
        for er in exact_rows:
            v_cand = self._row_to_visit_state(er)
            ok, should_close = _can_match_visit_candidate(v_cand, ts, stream, role, gap_ms, grace_ms, allow_1edit=False)
            if should_close:
                to_auto_close = v_cand
                break
            if ok:
                matched = v_cand
                break

        if matched is None and to_auto_close is None and len(conf_key) >= 7:
            pk, sk = conf_key[:3], conf_key[-3:]
            fuzzy_rows = self.db.execute(
                f'SELECT {visit_cols} FROM visits WHERE exit_confirmed=0 AND auto_closed=0 AND last_ts>=? AND (p3=? OR s3=?) '
                'ORDER BY last_ts DESC, visit_id DESC LIMIT 24',
                (min_last, pk, sk)
            ).fetchall()
            for fr in fuzzy_rows:
                v_cand = self._row_to_visit_state(fr)
                ok, should_close = _can_match_visit_candidate(v_cand, ts, stream, role, gap_ms, grace_ms, allow_1edit=True)
                if should_close:
                    if any(_fast_confusable_1edit(ck, conf_key) for ck in v_cand['all_conf_set']):
                        to_auto_close = v_cand
                        break
                    continue
                if ok and any(_fast_confusable_1edit(ck, conf_key) for ck in v_cand['all_conf_set']):
                    matched = v_cand
                    break

        if to_auto_close is not None:
            self.db.execute('UPDATE visits SET auto_closed=1 WHERE visit_id=?', (to_auto_close['visit_id'],))
            matched = None

        if matched is not None:
            _apply_sighting_to_visit_dict(
                matched, sid, stream, role, plate, conf_key, conf_score, ts,
                has_ph, has_pl, vtype, devices, gap_ms, is_new=False
            )
            self.db.execute('''
                UPDATE visits SET
                    plate=?, conf_key=?, all_plates=?, all_conf_plates=?, p3=?, s3=?, vehicle_type=?,
                    last_id=?, last_stream=?, last_role=?, last_ts=?, last_has_photo=?, last_has_plate=?, last_conf=?,
                    exit_confirmed=?, has_checkpoint_cam=?, reads_count=?,
                    camera_streams_csv=?, camera_roles_csv=?, search_blob=?, cameras_json=?, reads_meta_json=?
                WHERE visit_id=?
            ''', (
                matched['plate'], matched['conf_key'], ','.join(sorted(matched['all_plates_set'])), ','.join(sorted(matched['all_conf_set'])),
                matched['p3'], matched['s3'], matched['vehicle_type'], matched['last_id'], matched['last_stream'],
                matched['last_role'], matched['last_ts'], matched['last_has_photo'], matched['last_has_plate'], matched['last_conf'],
                matched['exit_confirmed'], matched['has_checkpoint_cam'], matched['reads_count'],
                matched['camera_streams_csv'], matched['camera_roles_csv'], matched['search_blob'],
                json.dumps(matched['cameras'], separators=(',', ':')), json.dumps(matched['reads_meta'], separators=(',', ':')),
                matched['visit_id']
            ))
        else:
            new_v = {
                'plate': plate,
                'conf_key': conf_key,
                'all_plates_set': set(),
                'all_conf_set': set(),
                'p3': '',
                's3': '',
                'vehicle_type': normalize_vehicle_type(vtype),
                'entry_id': sid,
                'entry_stream': stream,
                'entry_ts': ts,
                'entry_has_photo': int(bool(has_ph)),
                'entry_has_plate': int(bool(has_pl)),
                'entry_conf': float(conf_score or 0.0),
                'last_id': sid,
                'last_stream': stream,
                'last_role': role,
                'last_ts': ts,
                'last_has_photo': int(bool(has_ph)),
                'last_has_plate': int(bool(has_pl)),
                'last_conf': float(conf_score or 0.0),
                'exit_confirmed': 0,
                'auto_closed': 0,
                'has_checkpoint_cam': 0,
                'reads_count': 0,
                'camera_streams_csv': '',
                'camera_roles_csv': '',
                'search_blob': '',
                'cameras': [],
                'reads_meta': [],
            }
            _apply_sighting_to_visit_dict(
                new_v, sid, stream, role, plate, conf_key, conf_score, ts,
                has_ph, has_pl, vtype, devices, gap_ms, is_new=True
            )
            self.db.execute('''
                INSERT INTO visits(
                    plate, conf_key, all_plates, all_conf_plates, p3, s3, vehicle_type,
                    entry_id, entry_stream, entry_ts, entry_has_photo, entry_has_plate, entry_conf,
                    last_id, last_stream, last_role, last_ts, last_has_photo, last_has_plate, last_conf,
                    exit_confirmed, auto_closed, has_checkpoint_cam, reads_count,
                    camera_streams_csv, camera_roles_csv, search_blob, cameras_json, reads_meta_json
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ''', self._visit_insert_params(new_v))
        if ts > self._max_visit_last_ts:
            self._max_visit_last_ts = ts
    def _bump_version(self, *keys):
        with self._cache_lock:
            for k in keys:
                self._versions[k] = self._versions.get(k, 0) + 1
            if 'meta' in keys or 'devices' in keys:
                self._devices_cache = None
            if 'meta' in keys or 'rules' in keys:
                self._rules_cache = None
    def _schedule_rebuild_visits(self):
        """Run rebuild_visits() asynchronously on a debounced background thread so config saves never block."""
        with self._cache_lock:
            if getattr(self, '_rebuild_running', False):
                self._rebuild_pending = True
                return
            self._rebuild_running = True
            self._rebuild_pending = False
        def _bg():
            while True:
                try:
                    self.rebuild_visits()
                except Exception as exc:
                    print(f"[Store] background rebuild_visits error: {exc}", flush=True)
                with self._cache_lock:
                    if getattr(self, '_rebuild_pending', False):
                        self._rebuild_pending = False
                        continue
                    self._rebuild_running = False
                    return
        threading.Thread(target=_bg, daemon=True).start()
    def _ver_snapshot(self, *keys):
        with self._cache_lock:
            return tuple(self._versions.get(k, 0) for k in keys)
    def _cached_fetch(self, cache_key, ver_keys, compute_fn, max_age_on_clean=6.0, min_fresh_on_dirty=0.0, swr_max_age=0.0, force_refresh=False):
        """Thread-safe RAM cache with singleflight coalescing and optional stale-while-revalidate."""
        now_mono = time.monotonic()
        cur_ver = self._ver_snapshot(*ver_keys)
        if not force_refresh:
            with self._cache_lock:
                entry = self._cache.get(cache_key)
                if entry is not None:
                    age = now_mono - entry['ts']
                    meta_ok = (entry['ver'][0] == cur_ver[0]) if cur_ver else True
                    if entry['ver'] == cur_ver and age <= max_age_on_clean:
                        return entry['val']
                    if meta_ok and entry.get('heavy'):
                        if min_fresh_on_dirty > 0 and age <= min_fresh_on_dirty:
                            return entry['val']
                        if swr_max_age > 0 and age <= swr_max_age:
                            if not entry.get('refreshing'):
                                entry['refreshing'] = True
                                def _bg_refresh():
                                    try:
                                        val = compute_fn()
                                        v_now = self._ver_snapshot(*ver_keys)
                                        with self._cache_lock:
                                            self._cache[cache_key] = {
                                                'ver': v_now,
                                                'ts': time.monotonic(),
                                                'val': val,
                                                'heavy': entry.get('heavy', True),
                                                'refreshing': False,
                                            }
                                    except Exception:
                                        with self._cache_lock:
                                            cur_e = self._cache.get(cache_key)
                                            if cur_e:
                                                cur_e['refreshing'] = False
                                threading.Thread(target=_bg_refresh, daemon=True).start()
                            return entry['val']

        leader = False
        wait_ev = None
        with self._cache_lock:
            inflight = self._inflight.get(cache_key)
            if inflight is None:
                wait_ev = threading.Event()
                self._inflight[cache_key] = wait_ev
                leader = True
            else:
                wait_ev = inflight

        if not leader:
            wait_ev.wait(timeout=45.0)
            with self._cache_lock:
                entry = self._cache.get(cache_key)
                if entry is not None:
                    return entry['val']
            return compute_fn()

        try:
            v_start = self._ver_snapshot(*ver_keys)
            val = compute_fn()
            v_end = self._ver_snapshot(*ver_keys)
            heavy = False
            if isinstance(val, dict):
                if val.get('_heavy') or val.get('count', 0) >= 500:
                    heavy = True
            elif isinstance(val, list) and len(val) >= 500:
                heavy = True
            with self._cache_lock:
                if len(self._cache) >= 64:
                    oldest_key = min(self._cache.items(), key=lambda kv: kv[1]['ts'])[0]
                    self._cache.pop(oldest_key, None)
                self._cache[cache_key] = {
                    'ver': v_end if v_end == v_start else v_start,
                    'ts': time.monotonic(),
                    'val': val,
                    'heavy': heavy,
                    'refreshing': False,
                }
            return val
        finally:
            with self._cache_lock:
                self._inflight.pop(cache_key, None)
                wait_ev.set()
    def setting(self, key, fallback=None):
        with self.config_lock:
            row = self.config_db.execute('SELECT value FROM settings WHERE key=?', (key,)).fetchone()
        return row[0] if row else fallback
    def set_setting(self, key, value):
        with self.config_lock:
            self.config_db.execute('INSERT INTO settings VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value', (key, str(value)))
            self.config_db.commit()
        self._bump_version('rules')
    def rules(self):
        with self._cache_lock:
            if self._rules_cache is not None:
                return dict(self._rules_cache)
        try:
            rules = json.loads(self.setting('rules', '{}'))
        except Exception:
            rules = {}
        try:
            speed_def = float(rules.get('speed_limit_kmh', 20.0))
        except Exception:
            speed_def = 20.0
        try:
            speed_buf = float(rules.get('speed_buffer_kmh', 2.0))
        except Exception:
            speed_buf = 2.0
        raw_gap = rules.get('visit_gap_min')
        raw_grace = rules.get('exit_grace_min')
        parsed = {'visit_gap_min': min(1440, max(0, int(30 if raw_gap is None or raw_gap == '' else raw_gap))),
                'exit_grace_min': min(1440, max(0, int(45 if raw_grace is None or raw_grace == '' else raw_grace))),
                'correlate_passages': bool(rules.get('correlate_passages', True)),
                'correlate_window_s': min(3600, max(30, int(rules.get('correlate_window_s', 300)))),
                'gate_dedup_s': min(120, max(0, int(rules.get('gate_dedup_s', 15)))),
                'standing_limit_min': min(43200, max(1, int(rules.get('standing_limit_min', 10)))),
                'long_stay_campus_min': min(43200, max(5, int(rules.get('long_stay_campus_min', 2880)))),
                'speed_limit_kmh': round(min(200.0, max(5.0, speed_def)), 1),
                'speed_buffer_kmh': round(min(30.0, max(0.0, speed_buf)), 1),
                'alert_email_enabled': bool(rules.get('alert_email_enabled', False)),
                'alert_email_to': str(rules.get('alert_email_to', '') or '').strip()[:320],
                'alert_email_cooldown_min': min(1440, max(1, int(rules.get('alert_email_cooldown_min', 30)))),
                'crowd_max_vehicles': min(100, max(1, int(rules.get('crowd_max_vehicles', 5)))),
                'crowd_min_seconds': min(3600, max(0, int(rules.get('crowd_min_seconds', 0))))}
        with self._cache_lock:
            self._rules_cache = dict(parsed)
        return dict(parsed)
    def save_rules(self, body):
        prev_rules = self.rules()
        rules = dict(prev_rules)
        limits = {
            'visit_gap_min': (0, 1440),
            'exit_grace_min': (0, 1440),
            'correlate_window_s': (30, 3600),
            'gate_dedup_s': (0, 120),
            'standing_limit_min': (1, 43200),
            'long_stay_campus_min': (5, 43200),
            'alert_email_cooldown_min': (1, 1440),
            'crowd_max_vehicles': (1, 100),
            'crowd_min_seconds': (0, 3600),
        }
        for key, (lo, hi) in limits.items():
            if key in body and body[key] is not None and body[key] != '':
                value = int(body[key])
                if not (lo <= value <= hi):
                    raise ValueError(f'{key} out of range')
                rules[key] = value
        float_limits = {
            'speed_limit_kmh': (5.0, 200.0),
            'speed_buffer_kmh': (0.0, 30.0),
        }
        for key, (lo, hi) in float_limits.items():
            if key in body and body[key] is not None and body[key] != '':
                value = float(body[key])
                if not (lo <= value <= hi):
                    raise ValueError(f'{key} out of range')
                rules[key] = round(value, 1)
        if 'correlate_passages' in body:
            rules['correlate_passages'] = bool(body['correlate_passages'])
        if 'alert_email_enabled' in body:
            rules['alert_email_enabled'] = bool(body['alert_email_enabled'])
        if 'alert_email_to' in body:
            rules['alert_email_to'] = str(body.get('alert_email_to') or '').strip()[:320]
        self.set_setting('rules', json.dumps(rules))
        new_rules = self.rules()
        if (new_rules.get('visit_gap_min') != prev_rules.get('visit_gap_min')
                or new_rules.get('exit_grace_min') != prev_rules.get('exit_grace_min')):
            self._bump_version('meta')
            self._schedule_rebuild_visits()
        return new_rules
    def devices(self):
        with self._cache_lock:
            if self._devices_cache is not None:
                return [dict(d) for d in self._devices_cache]
        with self.config_lock:
            cols = self._devices_cols or [r[1] for r in self.config_db.execute('PRAGMA table_info(devices)').fetchall()]
            self._devices_cols = cols
            rows = self.config_db.execute(f"SELECT {','.join(cols)} FROM devices ORDER BY created_at").fetchall()
        result = []
        for r in rows:
            d = dict(zip(cols, r))
            d['anpr'] = bool(d.get('anpr', 1))
            if 'masks' in d:
                try:
                    d['masks'] = json.loads(d['masks']) if isinstance(d['masks'], str) else (d['masks'] or [])
                except Exception:
                    d['masks'] = []
            if 'enabled' in d:
                d['enabled'] = bool(d['enabled'])
            if 'url' not in d:
                d['url'] = ''
            d['gate_group'] = normalize_gate_group(d.get('gate_group', ''), display=True)
            d['count_enabled'] = bool(d.get('count_enabled', 1))
            d['crowd_detection'] = bool(d.get('crowd_detection', 0))
            d['crowd_email_to'] = str(d.get('crowd_email_to') or '')
            d['long_stay_enabled'] = bool(d.get('long_stay_enabled', 0))
            d['long_stay_limit_min'] = int(d['long_stay_limit_min']) if d.get('long_stay_limit_min') is not None else None
            d['standing_enabled'] = bool(d.get('standing_enabled', 0))
            d['standing_limit_min'] = int(d['standing_limit_min']) if d.get('standing_limit_min') is not None else None
            d['standing_zone'] = str(d.get('standing_zone') or '')
            d['standing_email_to'] = str(d.get('standing_email_to') or '')
            d['speed_enabled'] = bool(d.get('speed_enabled', 0))
            d['speed_limit_kmh'] = float(d['speed_limit_kmh']) if d.get('speed_limit_kmh') is not None else None
            d['speed_calib'] = str(d.get('speed_calib') or '')
            d['speed_email_to'] = str(d.get('speed_email_to') or '')
            d['reserved_zones'] = parse_reserved_zones(d.get('reserved_zones'))
            d['master_zone_enabled'] = bool(d.get('master_zone_enabled', 0))
            d['master_zone'] = str(d.get('master_zone') or '')
            result.append(d)
        with self._cache_lock:
            self._devices_cache = [dict(d) for d in result]
        return result
    def add_device(self, stream, name, role, anpr=True, url='', masks=None, enabled=True, gate_group='', count_enabled=True,
                   crowd_detection=False, crowd_email_to='', long_stay_enabled=False, long_stay_limit_min=None, standing_enabled=False,
                   standing_limit_min=None, standing_zone='', standing_email_to='', speed_enabled=False, speed_limit_kmh=None, speed_calib='',
                   speed_email_to='', reserved_zones=None, master_zone_enabled=False, master_zone=''):
        url = str(url or '').strip()
        if not stream and url:
            clean = url.split('?')[0].rstrip('/')
            candidate = clean.split('/')[-1]
            stream = re.sub(r'[^A-Za-z0-9_-]', '', candidate)[:40]
            if not stream:
                stream = f'cam_{int(time.time())}'
        if not STREAM_RE.match(stream):
            raise ValueError('Invalid camera stream name')
        if role not in ROLES:
            raise ValueError(f"Role must be one of {', '.join(ROLES)}")
        name = str(name or stream).strip()[:80] or stream
        masks_json = json.dumps(masks or [])
        clean_group = normalize_gate_group(gate_group, display=True)
        ls_lim = min(43200, max(5, int(long_stay_limit_min))) if long_stay_limit_min not in (None, '') else None
        st_lim = min(43200, max(1, int(standing_limit_min))) if standing_limit_min not in (None, '') else None
        sp_lim = round(min(200.0, max(5.0, float(speed_limit_kmh))), 1) if speed_limit_kmh not in (None, '') else None
        st_zone = normalize_zone_rect(standing_zone)
        sp_cal = normalize_speed_calib(speed_calib)
        crowd_mail = ', '.join(_parse_email_list(crowd_email_to))[:240]
        stand_mail = ', '.join(_parse_email_list(standing_email_to))[:240]
        speed_mail = ', '.join(_parse_email_list(speed_email_to))[:240]
        rz_json = normalize_reserved_zones(reserved_zones)
        mz_json = normalize_master_zone(master_zone)
        with self.config_lock:
            cols = self._devices_cols or [r[1] for r in self.config_db.execute('PRAGMA table_info(devices)').fetchall()]
            self._devices_cols = cols
            prev_row = self.config_db.execute('SELECT role FROM devices WHERE stream=?', (stream,)).fetchone()
            prev_role = prev_row[0] if prev_row else None
            data_map = {
                'stream': stream,
                'name': name,
                'role': role,
                'anpr': 1 if anpr else 0,
                'created_at': int(time.time() * 1000)
            }
            if 'masks' in cols:
                data_map['masks'] = masks_json
            if 'enabled' in cols:
                data_map['enabled'] = 1 if enabled else 0
            if 'url' in cols:
                data_map['url'] = url
            if 'gate_group' in cols:
                data_map['gate_group'] = clean_group
            if 'count_enabled' in cols:
                data_map['count_enabled'] = 1 if count_enabled else 0
            if 'crowd_detection' in cols:
                data_map['crowd_detection'] = 1 if crowd_detection else 0
            if 'crowd_email_to' in cols:
                data_map['crowd_email_to'] = crowd_mail
            if 'long_stay_enabled' in cols:
                data_map['long_stay_enabled'] = 1 if long_stay_enabled else 0
            if 'long_stay_limit_min' in cols:
                data_map['long_stay_limit_min'] = ls_lim
            if 'standing_enabled' in cols:
                data_map['standing_enabled'] = 1 if standing_enabled else 0
            if 'standing_limit_min' in cols:
                data_map['standing_limit_min'] = st_lim
            if 'standing_zone' in cols:
                data_map['standing_zone'] = st_zone
            if 'standing_email_to' in cols:
                data_map['standing_email_to'] = stand_mail
            if 'speed_enabled' in cols:
                data_map['speed_enabled'] = 1 if speed_enabled else 0
            if 'speed_limit_kmh' in cols:
                data_map['speed_limit_kmh'] = sp_lim
            if 'speed_calib' in cols:
                data_map['speed_calib'] = sp_cal
            if 'speed_email_to' in cols:
                data_map['speed_email_to'] = speed_mail
            if 'reserved_zones' in cols:
                data_map['reserved_zones'] = rz_json
            if 'master_zone_enabled' in cols:
                data_map['master_zone_enabled'] = 1 if master_zone_enabled else 0
            if 'master_zone' in cols:
                data_map['master_zone'] = mz_json
            active_cols = [c for c in cols if c in data_map]
            placeholders = ','.join(['?'] * len(active_cols))
            col_names = ','.join(active_cols)
            update_clauses = ','.join([f"{c}=excluded.{c}" for c in active_cols if c != 'stream'])
            sql = f"INSERT INTO devices({col_names}) VALUES({placeholders}) ON CONFLICT(stream) DO UPDATE SET {update_clauses}"
            values = [data_map[c] for c in active_cols]
            self.config_db.execute(sql, values)
            self.config_db.commit()
        role_changed = (prev_role is not None and prev_role != role)
        if role_changed or prev_role is None:
            self._bump_version('meta', 'devices')
        else:
            # Non-role edits live exclusively in config.db — zero lock wait on records.db and zero cache wipe
            self._bump_version('devices')
        if role_changed:
            conn, rlock = self._read_conn()
            with rlock:
                has_sm = conn.execute('SELECT 1 FROM sightings_meta LIMIT 1').fetchone() is not None
            if has_sm:
                self._schedule_rebuild_visits()
        return [d for d in self.devices() if d['stream'] == stream][0]
    def remove_device(self, stream):
        with self.config_lock:
            if not self.config_db.execute('DELETE FROM devices WHERE stream=?', (stream,)).rowcount:
                raise ValueError('Unknown device')
            self.config_db.commit()
        self._bump_version('meta', 'devices')
        self._schedule_rebuild_visits()
    def set_device_enabled(self, stream, enabled=True):
        stream = str(stream or '').strip()
        if not stream:
            raise ValueError('Unknown device')
        val = 1 if enabled else 0
        with self.config_lock:
            cur = self.config_db.execute('UPDATE devices SET enabled=? WHERE stream=?', (val, stream))
            if not cur.rowcount:
                raise ValueError('Unknown device')
            self.config_db.commit()
        self._bump_version('devices')
        return self.devices()
    def upsert_vehicle_alert(self, alert_type, stream, camera_name='', plate='', vehicle_type='car', track_key='',
                             status='active', measured_val=0.0, limit_val=0.0, peak_val=0.0, started_at=None,
                             triggered_at=None, updated_at=None, ended_at=None, details=None, photo=None, plate_photo=None):
        """Create or update a persistent standing, long_stay, or overspeed vehicle alert."""
        now_ms = int(updated_at if updated_at is not None else time.time() * 1000)
        st_ms = int(started_at if started_at is not None else now_ms)
        tr_ms = int(triggered_at if triggered_at is not None else now_ms)
        atype = str(alert_type or 'standing').strip().lower()
        clean_plate = str(plate or '').strip().upper()
        vtype = normalize_vehicle_type(vehicle_type)
        details_json = json.dumps(details, separators=(',', ':')) if isinstance(details, dict) else str(details or '')
        tkey = str(track_key or '').strip()
        is_new = False
        aid = None
        with self.lock:
            row = None
            if tkey:
                row = self.db.execute(
                    "SELECT id, peak_val, plate, details, (has_photo=1 OR photo IS NOT NULL), (has_plate_photo=1 OR plate_photo IS NOT NULL), status FROM vehicle_alerts WHERE alert_type=? AND track_key=? AND status='active' ORDER BY triggered_at DESC LIMIT 1",
                    (atype, tkey)
                ).fetchone()
            enq_ph = None
            enq_pl = None
            if row is not None:
                aid, prev_peak, prev_plate, prev_det, has_ph, has_pl, _ = row
                new_peak = max(float(prev_peak or 0.0), float(peak_val or measured_val or 0.0))
                final_plate = clean_plate or prev_plate or ''
                if isinstance(details, dict) and prev_det:
                    try:
                        prev_d = json.loads(prev_det)
                        if isinstance(prev_d, dict):
                            merged_d = {k: v for k, v in prev_d.items() if k.startswith('last_email_')}
                            merged_d.update(details)
                            details_json = json.dumps(merged_d, separators=(',', ':'))
                    except Exception:
                        pass
                updates = [
                    'status=?', 'measured_val=?', 'limit_val=?', 'peak_val=?',
                    'updated_at=?', 'ended_at=?', 'vehicle_type=?', 'plate=?'
                ]
                params = [status, float(measured_val or 0.0), float(limit_val or 0.0), new_peak, now_ms, ended_at, vtype, final_plate]
                if details_json:
                    updates.append('details=?')
                    params.append(details_json)
                elif prev_det:
                    details_json = prev_det
                # Keep best vehicle photo in async photos.db (only tiny flag in records.db!)
                if photo is not None and (not has_ph or (atype == 'overspeed' and float(measured_val or 0.0) >= float(prev_peak or 0.0))):
                    updates.append('has_photo=1')
                    enq_ph = photo
                if plate_photo is not None and (not has_pl or clean_plate):
                    updates.append('has_plate_photo=1')
                    enq_pl = plate_photo
                params.append(aid)
                self.db.execute(f"UPDATE vehicle_alerts SET {','.join(updates)} WHERE id=?", params)
            else:
                is_new = True
                aid = uuid.uuid4().hex
                init_peak = max(float(peak_val or 0.0), float(measured_val or 0.0))
                enq_ph = photo
                enq_pl = plate_photo
                self.db.execute(
                    '''INSERT INTO vehicle_alerts(
                        id, alert_type, stream, camera_name, plate, vehicle_type, track_key, status,
                        measured_val, limit_val, peak_val, started_at, triggered_at, updated_at, ended_at,
                        details, photo, plate_photo, has_photo, has_plate_photo
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,NULL,NULL,?,?)''',
                    (
                        aid, atype, stream, str(camera_name or stream), clean_plate, vtype, tkey, status,
                        float(measured_val or 0.0), float(limit_val or 0.0), init_peak,
                        st_ms, tr_ms, now_ms, ended_at, details_json,
                        1 if photo is not None else 0, 1 if plate_photo is not None else 0
                    )
                )
            self.db.execute('DELETE FROM vehicle_alerts WHERE triggered_at<?', (now_ms - 90 * 86400000,))
            self.db.commit()
        if enq_ph is not None or enq_pl is not None:
            self._enqueue_photo('alert', aid, now_ms, enq_ph, enq_pl)
        self._bump_version('alerts')
        return {
            'id': aid, 'is_new': is_new, 'alert_type': atype, 'stream': stream,
            'camera_name': str(camera_name or stream), 'plate': clean_plate, 'vehicle_type': vtype,
            'track_key': tkey, 'status': status, 'measured_val': float(measured_val or 0.0),
            'limit_val': float(limit_val or 0.0), 'started_at': st_ms, 'triggered_at': tr_ms, 'updated_at': now_ms,
            'details': details if isinstance(details, dict) else {}
        }
    def resolve_vehicle_alert(self, alert_id=None, track_key=None, alert_type=None, status='resolved', ended_at=None,
                              stream='', camera_name='', plate='', vehicle_type='car', started_at=None):
        """Clear/resolve an alert; standing alerts are removed immediately from DB, while zone/speed/long-stay stay 90d."""
        now_ms = int(ended_at if ended_at is not None else time.time() * 1000)
        st_lbl = 'cleared' if status == 'cleared' else 'resolved'
        changed = 0
        with self.lock:
            if alert_id:
                row_t = self.db.execute('SELECT alert_type FROM vehicle_alerts WHERE id=?', (str(alert_id),)).fetchone()
                row_atype = str(row_t[0]).lower() if row_t and row_t[0] else str(alert_type or '').lower()
                if row_atype == 'standing':
                    cur = self.db.execute('DELETE FROM vehicle_alerts WHERE id=?', (str(alert_id),))
                else:
                    cur = self.db.execute(
                        'UPDATE vehicle_alerts SET status=?, ended_at=?, updated_at=? WHERE id=?',
                        (st_lbl, now_ms, now_ms, str(alert_id))
                    )
                changed = cur.rowcount
            elif track_key:
                if str(alert_type or '').lower() == 'standing':
                    cur = self.db.execute(
                        "DELETE FROM vehicle_alerts WHERE track_key=? AND alert_type='standing'",
                        (str(track_key),)
                    )
                    changed = cur.rowcount
                else:
                    q = "UPDATE vehicle_alerts SET status=?, ended_at=?, updated_at=? WHERE track_key=? AND status='active'"
                    params = [st_lbl, now_ms, now_ms, str(track_key)]
                    if alert_type:
                        q += ' AND alert_type=?'
                        params.append(str(alert_type))
                    cur = self.db.execute(q, params)
                    changed = cur.rowcount
                    if changed == 0 and alert_type == 'long_stay':
                        rid = uuid.uuid4().hex
                        self.db.execute(
                            '''INSERT INTO vehicle_alerts(
                                id, alert_type, stream, camera_name, plate, vehicle_type, track_key, status,
                                measured_val, limit_val, peak_val, started_at, triggered_at, updated_at, ended_at, details
                            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
                            (
                                rid, 'long_stay', stream or 'manual', camera_name or '', str(plate or '').upper(),
                                normalize_vehicle_type(vehicle_type), str(track_key), st_lbl,
                                0.0, 0.0, 0.0, int(started_at or now_ms), now_ms, now_ms, now_ms, '{"manual":true}'
                            )
                        )
                        changed = 1
            self.db.commit()
        if changed:
            self._bump_version('alerts')
        return changed > 0
    def resolved_long_stay_keys(self, since_ms=0):
        conn, rlock = self._read_conn()
        with rlock:
            rows = conn.execute(
                "SELECT track_key, ended_at FROM vehicle_alerts WHERE alert_type='long_stay' AND status IN ('resolved','cleared') AND updated_at>=? AND track_key!=''",
                (max(0, int(since_ms or 0)),)
            ).fetchall()
        return {r[0]: r[1] for r in rows if r[0]}
    @staticmethod
    def _build_alert_filters(alert_type=None, status=None, stream=None, since_ms=0, to_ts=None, search_q=None):
        clauses = ['triggered_at>=?']
        params = [max(0, int(since_ms or 0))]
        if to_ts is not None:
            clauses.append('triggered_at<=?')
            params.append(int(to_ts))
        if not alert_type or alert_type == 'all':
            clauses.append("alert_type NOT IN ('watchlist_notify','watchlist_blocked')")
        elif str(alert_type).lower() == 'watchlist_all':
            clauses.append("alert_type IN ('watchlist_notify','watchlist_blocked')")
        else:
            clauses.append('alert_type=?')
            params.append(str(alert_type).lower())
        if status and status != 'all':
            st_l = str(status).lower()
            if st_l == 'cleared':
                clauses.append("status IN ('cleared','resolved')")
            else:
                clauses.append('status=?')
                params.append(st_l)
        if stream and stream != 'all':
            clauses.append('stream=?')
            params.append(str(stream))
        q_clean = str(search_q or '').strip().lower()
        if q_clean:
            q_like = f'%{q_clean}%'
            clauses.append('(LOWER(plate) LIKE ? OR LOWER(camera_name) LIKE ? OR LOWER(details) LIKE ?)')
            params.extend([q_like, q_like, q_like])
        return clauses, params

    def count_vehicle_alerts(self, alert_type=None, status=None, stream=None, since_ms=0, to_ts=None, search_q=None):
        clauses, params = self._build_alert_filters(
            alert_type=alert_type, status=status, stream=stream, since_ms=since_ms, to_ts=to_ts, search_q=search_q
        )
        conn, rlock = self._read_conn()
        with rlock:
            total = int(conn.execute(f"SELECT COUNT(*) FROM vehicle_alerts WHERE {' AND '.join(clauses)}", params).fetchone()[0])
            active_rows = conn.execute(
                "SELECT alert_type, COUNT(*) FROM vehicle_alerts WHERE status='active' GROUP BY alert_type"
            ).fetchall()
        active_map = {str(r[0] or '').lower(): int(r[1] or 0) for r in active_rows}
        return {
            'total': total,
            'standing_active': active_map.get('standing', 0),
            'overspeed_active': active_map.get('overspeed', 0),
            'zone_active': active_map.get('zone_violation', 0),
            'watchlist_notify_active': active_map.get('watchlist_notify', 0),
            'watchlist_blocked_active': active_map.get('watchlist_blocked', 0),
        }

    # ── Vehicle Watchlist (VIP Notify & Blocked / Banned Vehicles in config.db) ──
    def _load_watchlist_cached(self):
        cached = self._watchlist_cache
        if cached is not None:
            return cached
        with self.config_lock:
            rows = self.config_db.execute(
                'SELECT id, plate, conf_key, list_type, person_name, reason, camera_scope, email_to, '
                'enabled, hits_count, last_seen_at, last_seen_camera, created_at, updated_at '
                'FROM watchlist_vehicles ORDER BY created_at DESC'
            ).fetchall()
        items = [
            {
                'id': r[0],
                'plate': r[1],
                'conf_key': r[2],
                'list_type': 'blocked' if str(r[3] or '').lower() == 'blocked' else 'notify',
                'person_name': r[4] or '',
                'reason': r[5] or '',
                'camera_scope': 'entry' if str(r[6] or '').lower() == 'entry' else 'all',
                'email_to': r[7] or '',
                'enabled': bool(r[8]),
                'hits_count': int(r[9] or 0),
                'last_seen_at': int(r[10]) if r[10] is not None else None,
                'last_seen_camera': r[11] or '',
                'created_at': int(r[12] or 0),
                'updated_at': int(r[13] or 0),
            }
            for r in rows
        ]
        self._watchlist_cache = items
        return items

    def watchlist_items(self, list_type=None):
        items = [dict(x) for x in self._load_watchlist_cached()]
        if list_type in ('notify', 'blocked'):
            return [x for x in items if x['list_type'] == list_type]
        return items

    def save_watchlist_vehicle(self, data):
        raw_plate = re.sub(r'[^A-Z0-9]', '', str((data or {}).get('plate') or '').upper())
        if len(raw_plate) < 4 or len(raw_plate) > 14:
            raise ValueError('Valid vehicle plate number (4-14 alphanumeric characters) is required.')
        conf_k = _normalize_conf_key(raw_plate) or raw_plate
        ltype = 'blocked' if str((data or {}).get('list_type') or '').lower() == 'blocked' else 'notify'
        person = str((data or {}).get('person_name') or '').strip()[:120]
        reason = str((data or {}).get('reason') or '').strip()[:240]
        scope = 'entry' if str((data or {}).get('camera_scope') or '').lower() == 'entry' else 'all'
        emails = ', '.join(_parse_email_list((data or {}).get('email_to')))
        enabled = 1 if bool((data or {}).get('enabled', True)) else 0
        wid = str((data or {}).get('id') or '').strip()
        now_ms = int(time.time() * 1000)

        with self.config_lock:
            existing = None
            if wid:
                existing = self.config_db.execute('SELECT id FROM watchlist_vehicles WHERE id=?', (wid,)).fetchone()
            if not existing:
                dup = self.config_db.execute(
                    'SELECT id FROM watchlist_vehicles WHERE plate=? AND list_type=? LIMIT 1',
                    (raw_plate, ltype)
                ).fetchone()
                if dup:
                    wid = dup[0]
                    existing = dup
            if existing:
                self.config_db.execute(
                    'UPDATE watchlist_vehicles SET plate=?, conf_key=?, list_type=?, person_name=?, reason=?, '
                    'camera_scope=?, email_to=?, enabled=?, updated_at=? WHERE id=?',
                    (raw_plate, conf_k, ltype, person, reason, scope, emails, enabled, now_ms, wid)
                )
            else:
                wid = wid or uuid.uuid4().hex
                self.config_db.execute(
                    'INSERT INTO watchlist_vehicles(id, plate, conf_key, list_type, person_name, reason, camera_scope, '
                    'email_to, enabled, hits_count, last_seen_at, last_seen_camera, created_at, updated_at) '
                    'VALUES(?,?,?,?,?,?,?,?,?,0,NULL,\'\',?,?)',
                    (wid, raw_plate, conf_k, ltype, person, reason, scope, emails, enabled, now_ms, now_ms)
                )
            self.config_db.commit()
        self._watchlist_cache = None
        self._bump_version('watchlist')
        return next((x for x in self.watchlist_items() if x['id'] == wid), None)

    def toggle_watchlist_vehicle(self, wid, enabled):
        wid_s = str(wid or '').strip()
        if not wid_s:
            raise ValueError('Watchlist id is required')
        now_ms = int(time.time() * 1000)
        with self.config_lock:
            self.config_db.execute(
                'UPDATE watchlist_vehicles SET enabled=?, updated_at=? WHERE id=?',
                (1 if enabled else 0, now_ms, wid_s)
            )
            self.config_db.commit()
        self._watchlist_cache = None
        self._bump_version('watchlist')
        return self.watchlist_items()

    def delete_watchlist_vehicle(self, wid):
        wid_s = str(wid or '').strip()
        if not wid_s:
            raise ValueError('Watchlist id is required')
        with self.config_lock:
            self.config_db.execute('DELETE FROM watchlist_vehicles WHERE id=?', (wid_s,))
            self.config_db.commit()
        self._watchlist_cache = None
        self._bump_version('watchlist')
        return self.watchlist_items()

    def match_watchlist_plate(self, plate, dev_role=''):
        """Fast RAM-cached lookup matching an OCR plate against active VIP / Blocked watchlist entries."""
        p_clean = re.sub(r'[^A-Z0-9]', '', str(plate or '').upper())
        if len(p_clean) < 4:
            return None
        ck = _normalize_conf_key(p_clean) or p_clean
        role_l = str(dev_role or '').lower()
        items = self._load_watchlist_cached()
        if not items:
            return None
        best_conf_match = None
        for it in items:
            if not it.get('enabled'):
                continue
            if it.get('camera_scope') == 'entry' and role_l != 'entry':
                continue
            if it['plate'] == p_clean:
                if it['list_type'] == 'blocked':
                    return it
                best_conf_match = it
            elif best_conf_match is None and it['conf_key'] == ck and len(p_clean) == len(it['plate']):
                best_conf_match = it
        return best_conf_match

    def record_watchlist_hit(self, wid, ts_ms, camera_name=''):
        if not wid:
            return
        ts_val = int(ts_ms or time.time() * 1000)
        with self.config_lock:
            self.config_db.execute(
                'UPDATE watchlist_vehicles SET hits_count=COALESCE(hits_count,0)+1, last_seen_at=?, last_seen_camera=?, updated_at=? WHERE id=?',
                (ts_val, str(camera_name or '')[:100], ts_val, str(wid))
            )
            self.config_db.commit()
        self._watchlist_cache = None
        self._bump_version('watchlist')

    def list_vehicle_alerts(self, alert_type=None, status=None, stream=None, since_ms=0, limit=300, offset=0, to_ts=None, search_q=None):
        clauses, params = self._build_alert_filters(
            alert_type=alert_type, status=status, stream=stream, since_ms=since_ms, to_ts=to_ts, search_q=search_q
        )
        lim = max(1, min(2000, int(limit)))
        off = max(0, int(offset or 0))
        params.extend([lim, off])
        sql = (
            'SELECT id,alert_type,stream,camera_name,plate,vehicle_type,track_key,status,'
            'measured_val,limit_val,peak_val,started_at,triggered_at,updated_at,ended_at,details,'
            '(has_photo=1 OR photo IS NOT NULL),(has_plate_photo=1 OR plate_photo IS NOT NULL) '
            f"FROM vehicle_alerts WHERE {' AND '.join(clauses)} ORDER BY triggered_at DESC LIMIT ? OFFSET ?"
        )
        conn, rlock = self._read_conn()
        with rlock:
            rows = conn.execute(sql, params).fetchall()
        out = []
        for r in rows:
            try:
                det = json.loads(r[15]) if r[15] else {}
            except Exception:
                det = {}
            out.append({
                'id': r[0], 'alert_type': r[1], 'stream': r[2], 'camera_name': r[3] or r[2],
                'plate': r[4] or '', 'vehicle_type': r[5] or 'car', 'track_key': r[6] or '',
                'status': r[7], 'measured_val': r[8] or 0.0, 'limit_val': r[9] or 0.0, 'peak_val': r[10] or 0.0,
                'started_at': r[11], 'triggered_at': r[12], 'updated_at': r[13], 'ended_at': r[14],
                'details': det,
                'photo_url': f'/alerts/{r[0]}/photo' if r[16] else None,
                'plate_url': f'/alerts/{r[0]}/plate' if r[17] else None,
            })
        return out
    def alert_photo(self, aid, kind='photo'):
        col = 'plate_photo' if kind == 'plate' else 'photo'
        blob = self._read_photo('alert', aid, col)
        if blob:
            return blob
        conn, rlock = self._read_conn()
        with rlock:
            row = conn.execute(f'SELECT {col} FROM vehicle_alerts WHERE id=?', (aid,)).fetchone()
        return row[0] if row and row[0] else None
    def get_vehicle_alert(self, aid):
        conn, rlock = self._read_conn()
        with rlock:
            row = conn.execute(
                'SELECT id,alert_type,stream,camera_name,plate,vehicle_type,track_key,status,'
                'measured_val,limit_val,peak_val,started_at,triggered_at,updated_at,ended_at,details,'
                '(has_photo=1 OR photo IS NOT NULL),(has_plate_photo=1 OR plate_photo IS NOT NULL) '
                'FROM vehicle_alerts WHERE id=?',
                (str(aid),)
            ).fetchone()
        if not row:
            return None
        try:
            det = json.loads(row[15]) if row[15] else {}
        except Exception:
            det = {}
        return {
            'id': row[0], 'alert_type': row[1], 'stream': row[2], 'camera_name': row[3] or row[2],
            'plate': row[4] or '', 'vehicle_type': row[5] or 'car', 'track_key': row[6] or '',
            'status': row[7], 'measured_val': row[8] or 0.0, 'limit_val': row[9] or 0.0, 'peak_val': row[10] or 0.0,
            'started_at': row[11], 'triggered_at': row[12], 'updated_at': row[13], 'ended_at': row[14],
            'details': det,
            'photo_url': f'/alerts/{row[0]}/photo' if row[16] else None,
            'plate_url': f'/alerts/{row[0]}/plate' if row[17] else None,
        }
    def mark_alert_dispatched(self, aid, recipients, message_id='', ts_ms=None):
        """Record latest SES email dispatch timestamp and recipients onto vehicle_alerts.details."""
        if not aid:
            return
        now_ms = int(ts_ms if ts_ms is not None else time.time() * 1000)
        recips = ', '.join(recipients) if isinstance(recipients, (list, tuple)) else str(recipients or '')
        with self.lock:
            row = self.db.execute('SELECT details FROM vehicle_alerts WHERE id=?', (str(aid),)).fetchone()
            if not row:
                return
            try:
                det = json.loads(row[0]) if row[0] else {}
                if not isinstance(det, dict):
                    det = {}
            except Exception:
                det = {}
            det['last_email_at'] = now_ms
            det['last_email_to'] = recips
            if message_id:
                det['last_email_msg_id'] = str(message_id)
            self.db.execute(
                'UPDATE vehicle_alerts SET details=?, updated_at=? WHERE id=?',
                (json.dumps(det, separators=(',', ':')), now_ms, str(aid))
            )
            self.db.commit()
        self._bump_version('alerts')
    def remember_plate_identity(self, plate, vtype, role='', ts_ms=None):
        """Cache a plate's recent vehicle_type & role for fast cross-camera entry<->exit reconciliation."""
        ck = _normalize_conf_key(plate)
        if not ck or len(ck) < 5:
            return
        vt = normalize_vehicle_type(vtype)
        now_ms = int(ts_ms if ts_ms is not None else time.time() * 1000)
        r_low = str(role or '').lower()
        with self._plate_vtype_lock:
            prev = self._plate_vtype_mem.get(ck)
            # Preserve an earlier verified ambulance or entry-gate identity within 12h unless promoted to ambulance
            if prev and prev[0] is not None and (now_ms - prev[2]) <= 12 * 3600000:
                if prev[0] == 'ambulance' and vt != 'ambulance':
                    self._plate_vtype_mem[ck] = ('ambulance', prev[1] or r_low, now_ms)
                    return
                if prev[1] == 'entry' and r_low != 'entry' and vt != 'ambulance':
                    self._plate_vtype_mem[ck] = (prev[0], 'entry', now_ms)
                    return
            if len(self._plate_vtype_mem) > 4096:
                cutoff = now_ms - 12 * 3600000
                self._plate_vtype_mem = {k: v for k, v in self._plate_vtype_mem.items() if v[2] >= cutoff}
            self._plate_vtype_mem[ck] = (vt, r_low, now_ms)

    def get_recent_plate_identity(self, plate, max_age_ms=12 * 3600000):
        """Return (vehicle_type, entry_role) for a plate seen recently, or (None, '') if unknown."""
        ck = _normalize_conf_key(plate)
        if not ck or len(ck) < 5:
            return None, ''
        now_ms = int(time.time() * 1000)
        with self._plate_vtype_lock:
            cached = self._plate_vtype_mem.get(ck)
            if cached is not None:
                c_vt, c_role, c_ts = cached
                ttl = 60000 if c_vt is None else max_age_ms
                if (now_ms - c_ts) <= ttl:
                    return c_vt, c_role
        since_ms = max(0, now_ms - int(max_age_ms))
        row = None
        try:
            conn, rlock = self._read_conn()
            with rlock:
                row = conn.execute(
                    'SELECT vehicle_type, entry_stream, last_ts FROM visits WHERE conf_key=? AND last_ts>=? ORDER BY last_ts DESC LIMIT 1',
                    (ck, since_ms)
                ).fetchone()
        except Exception:
            row = None
        if row:
            vt = normalize_vehicle_type(row[0])
            ent_stream = row[1] or ''
            d_info = self._devices_map_cached().get(ent_stream, {}) if hasattr(self, '_devices_map_cached') else {}
            r_low = str(d_info.get('role') or ('entry' if ent_stream else '')).lower()
            ts_val = int(row[2] or now_ms)
            with self._plate_vtype_lock:
                self._plate_vtype_mem[ck] = (vt, r_low, ts_val)
            return vt, r_low
        with self._plate_vtype_lock:
            self._plate_vtype_mem[ck] = (None, '', now_ms)
        return None, ''

    def save_sighting(self, stream, plate, confidence, ts, photo=None, plate_photo=None, vehicle_type='car', sid=None):
        sid = str(sid or uuid.uuid4().hex)
        vtype = normalize_vehicle_type(vehicle_type)
        plate_up = str(plate or '').upper()
        conf_key = _normalize_conf_key(plate_up)
        ts_val = int(ts)
        has_ph = 1 if photo is not None else 0
        has_pl = 1 if plate_photo is not None else 0
        with self.lock:
            cols = self._sightings_cols or [r[1] for r in self.db.execute('PRAGMA table_info(sightings)').fetchall()]
            self._sightings_cols = cols
            # Keep records.db BLOB-free: store NULL for photo/plate_photo and offload JPEGs asynchronously to photos.db
            data_map = {'id': sid, 'stream': stream, 'plate': plate_up, 'confidence': confidence, 'ts': ts_val, 'photo': None, 'plate_photo': None, 'verified': 0, 'vehicle_type': vtype}
            active_cols = [c for c in cols if c in data_map]
            placeholders = ','.join(['?'] * len(active_cols))
            self.db.execute(f"INSERT INTO sightings({','.join(active_cols)}) VALUES({placeholders})", [data_map[c] for c in active_cols])
            self.db.execute(
                'INSERT OR REPLACE INTO sightings_meta(id,stream,plate,conf_key,confidence,ts,has_photo,has_plate_photo,vehicle_type) VALUES(?,?,?,?,?,?,?,?,?)',
                (sid, stream, plate_up, conf_key, confidence, ts_val, has_ph, has_pl, vtype)
            )
            self._append_sighting_to_visits_locked(sid, stream, plate_up, conf_key, confidence, ts_val, has_ph, has_pl, vtype)
            self.db.commit()
        try:
            d_role = str(self._devices_map_cached().get(stream, {}).get('role') or '').lower()
        except Exception:
            d_role = ''
        self.remember_plate_identity(plate_up, vtype, role=d_role, ts_ms=ts_val)
        if photo is not None or plate_photo is not None:
            self._enqueue_photo('sighting', sid, ts_val, photo, plate_photo)
        self._bump_version('sightings')
        return sid
    def _update_visit_for_sighting_locked(self, sid, new_plate=None, new_vtype=None, new_conf=None):
        """Incrementally update the single visit row containing sid without calling rebuild_visits()."""
        visit_cols = (
            'visit_id, plate, conf_key, all_plates, all_conf_plates, p3, s3, vehicle_type, '
            'entry_id, entry_stream, entry_ts, entry_has_photo, entry_has_plate, entry_conf, '
            'last_id, last_stream, last_role, last_ts, last_has_photo, last_has_plate, last_conf, '
            'exit_confirmed, auto_closed, has_checkpoint_cam, reads_count, '
            'camera_streams_csv, camera_roles_csv, search_blob, cameras_json, reads_meta_json'
        )
        vrow = self.db.execute(
            f'SELECT {visit_cols} FROM visits WHERE entry_id=? OR last_id=? ORDER BY visit_id DESC LIMIT 1',
            (sid, sid)
        ).fetchone()
        if not vrow:
            return False
        v = self._row_to_visit_state(vrow)
        p_up = new_plate.upper() if new_plate else v['plate']
        v_norm = normalize_vehicle_type(new_vtype) if new_vtype else v['vehicle_type']
        c_f = round(float(new_conf), 3) if new_conf is not None else v['last_conf']
        if new_plate:
            v['all_plates_set'].add(p_up)
            v['all_conf_set'].add(_normalize_conf_key(p_up))
        if v['reads_meta']:
            v['reads_meta'][-1] = [p_up, c_f, v_norm]
        else:
            v['reads_meta'].append([p_up, c_f, v_norm])
        pseudo_reads = [{'plate': rm[0], 'confidence': rm[1], 'vehicle_type': rm[2]} for rm in v['reads_meta']]
        v['plate'] = _pick_journey_plate(pseudo_reads)
        v['conf_key'] = _normalize_conf_key(v['plate']) or v['conf_key']
        v['p3'] = v['conf_key'][:3] if len(v['conf_key']) >= 7 else ''
        v['s3'] = v['conf_key'][-3:] if len(v['conf_key']) >= 7 else ''
        v['vehicle_type'] = _pick_journey_vtype(pseudo_reads)
        if v['entry_id'] == sid and new_conf is not None:
            v['entry_conf'] = float(new_conf)
        if v['last_id'] == sid and new_conf is not None:
            v['last_conf'] = float(new_conf)
        streams_ord = [c['stream'] for c in v['cameras']]
        devices = {d['stream']: d for d in self.devices()}
        cam_names = [str(devices.get(st, {}).get('name') or st).strip().upper() for st in streams_ord]
        raw_clean_set = {_CLEAN_PLATE_RE.sub('', p) for p in v['all_plates_set']}
        blob_tokens = sorted(
            {t for t in (v['all_plates_set'] | raw_clean_set | v['all_conf_set'] | {s.upper() for s in streams_ord} | set(cam_names)) if t}
        )
        v['search_blob'] = ' '.join(blob_tokens)
        self.db.execute('''
            UPDATE visits SET
                plate=?, conf_key=?, all_plates=?, all_conf_plates=?, p3=?, s3=?, vehicle_type=?,
                entry_conf=?, last_conf=?, search_blob=?, reads_meta_json=?
            WHERE visit_id=?
        ''', (
            v['plate'], v['conf_key'], ','.join(sorted(v['all_plates_set'])), ','.join(sorted(v['all_conf_set'])),
            v['p3'], v['s3'], v['vehicle_type'], v['entry_conf'], v['last_conf'],
            v['search_blob'], json.dumps(v['reads_meta'], separators=(',', ':')), v['visit_id']
        ))
        return True

    def update_sighting(self, sid, plate=None, vehicle_type=None, confidence=None):
        """Refine an already-saved sighting in place when multi-frame voting improves plate or type."""
        if not sid:
            return
        with self.lock:
            cols = set(self._sightings_cols or [r[1] for r in self.db.execute('PRAGMA table_info(sightings)').fetchall()])
            updates, meta_updates, params, meta_params = [], [], [], []
            p_up = plate.upper() if plate else None
            v_norm = normalize_vehicle_type(vehicle_type) if vehicle_type else None
            c_val = float(confidence) if confidence is not None else None
            if p_up:
                updates.append('plate=?')
                params.append(p_up)
                meta_updates.extend(['plate=?', 'conf_key=?'])
                meta_params.extend([p_up, _normalize_conf_key(p_up)])
            if v_norm:
                meta_updates.append('vehicle_type=?')
                meta_params.append(v_norm)
                if 'vehicle_type' in cols:
                    updates.append('vehicle_type=?')
                    params.append(v_norm)
            if c_val is not None:
                updates.append('confidence=?')
                params.append(c_val)
                meta_updates.append('confidence=?')
                meta_params.append(c_val)
            if not updates and not meta_updates:
                return
            if updates:
                self.db.execute(f"UPDATE sightings SET {','.join(updates)} WHERE id=?", params + [sid])
            if meta_updates:
                self.db.execute(f"UPDATE sightings_meta SET {','.join(meta_updates)} WHERE id=?", meta_params + [sid])
            self._update_visit_for_sighting_locked(sid, new_plate=p_up, new_vtype=v_norm, new_conf=c_val)
            self.db.commit()
        self._bump_version('sightings')
    def sightings(self, since=0, plate=None, limit=500, to_ts=None):
        query = 'SELECT id,stream,plate,confidence,ts,has_photo,has_plate_photo,vehicle_type FROM sightings_meta WHERE ts>=?'
        params = [int(since)]
        if to_ts is not None:
            query += ' AND ts<=?'
            params.append(int(to_ts))
        if plate:
            query += ' AND plate=?'
            params.append(plate.upper())
        query += ' ORDER BY ts LIMIT ?'
        params.append(int(limit))
        conn, rlock = self._read_conn()
        with rlock:
            rows = conn.execute(query, params).fetchall()
        return [{'id': r[0], 'stream': r[1], 'plate': r[2], 'confidence': r[3], 'ts': r[4],
                 'photo_url': f'/sightings/{r[0]}/photo' if r[5] else None,
                 'plate_url': f'/sightings/{r[0]}/plate' if r[6] else None,
                 'vehicle_type': normalize_vehicle_type(r[7]) if r[7] else 'car'} for r in rows]
    def sighting_photo(self, sid, kind='photo'):
        column = 'plate_photo' if kind == 'plate' else 'photo'
        blob = self._read_photo('sighting', sid, column)
        if blob:
            return blob
        conn, rlock = self._read_conn()
        with rlock:
            row = conn.execute(f'SELECT {column} FROM sightings WHERE id=?', (sid,)).fetchone()
        return row[0] if row and row[0] else None
    def save_passage(self, stream, count, ts):
        with self.lock:
            self.db.execute('INSERT INTO passages(stream,count,ts) VALUES(?,?,?)', (stream, count, ts))
            self.db.commit()
    def passages(self, since=0):
        conn, rlock = self._read_conn()
        with rlock:
            return [{'stream': r[0], 'count': r[1], 'ts': r[2]} for r in conn.execute('SELECT stream,count,ts FROM passages WHERE ts>=? ORDER BY ts', (since,)).fetchall()]
    def save_overcrowding_event(self, stream, camera_name, vehicle_count, threshold, duration_sec, breakdown, ts, snapshot=None, eid=None):
        """Insert a newly triggered vehicle overcrowding event with optional JPEG snapshot (offloaded to photos.db)."""
        eid = str(eid or uuid.uuid4().hex)
        b_json = json.dumps(breakdown or {})
        cnt = int(vehicle_count)
        has_snap = 1 if snapshot is not None else 0
        with self.lock:
            self.db.execute('''
                INSERT INTO overcrowding_events
                    (id, stream, camera_name, vehicle_count, peak_count, threshold, duration_sec, breakdown, status, ts, resolved_ts, snapshot, has_snapshot)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, NULL, NULL, ?)
            ''', (eid, stream, camera_name, cnt, cnt, int(threshold), round(float(duration_sec), 1), b_json, int(ts), has_snap))
            self.db.execute('DELETE FROM overcrowding_events WHERE ts<?', (int(ts) - 30 * 86400000,))
            self.db.commit()
        if snapshot is not None:
            self._enqueue_photo('crowd', eid, int(ts), snapshot)
        self._bump_version('crowd')
        return eid
    def update_overcrowding_event(self, eid, vehicle_count=None, peak_count=None, duration_sec=None, breakdown=None, resolved_ts=None, status=None, snapshot=None):
        """Update an active overcrowding event, or delete it immediately when cleared/resolved."""
        if not eid:
            return
        if str(status or '').lower() in ('resolved', 'cleared'):
            with self.lock:
                self.db.execute('DELETE FROM overcrowding_events WHERE id=?', (str(eid),))
                self.db.commit()
            self._bump_version('crowd')
            return
        updates, params = [], []
        if vehicle_count is not None:
            updates.append('vehicle_count=?')
            params.append(int(vehicle_count))
        if peak_count is not None:
            updates.append('peak_count=?')
            params.append(int(peak_count))
        if duration_sec is not None:
            updates.append('duration_sec=?')
            params.append(round(float(duration_sec), 1))
        if breakdown is not None:
            updates.append('breakdown=?')
            params.append(json.dumps(breakdown))
        if resolved_ts is not None:
            updates.append('resolved_ts=?')
            params.append(int(resolved_ts))
        if status is not None:
            updates.append('status=?')
            params.append(str(status))
        if snapshot is not None:
            updates.append('has_snapshot=1')
        if not updates:
            return
        params.append(eid)
        with self.lock:
            self.db.execute(f"UPDATE overcrowding_events SET {','.join(updates)} WHERE id=?", params)
            self.db.commit()
        if snapshot is not None:
            self._enqueue_photo('crowd', eid, int(time.time() * 1000), snapshot)
        self._bump_version('crowd')
    def overcrowding_events(self, since=0, to_ts=None, stream=None, status=None, limit=200):
        """Query persisted overcrowding events ordered newest first."""
        query = '''
            SELECT id, stream, camera_name, vehicle_count, peak_count, threshold,
                   duration_sec, breakdown, status, ts, resolved_ts, (has_snapshot=1 OR snapshot IS NOT NULL)
            FROM overcrowding_events
            WHERE ts>=?
        '''
        params = [int(since)]
        if to_ts is not None:
            query += ' AND ts<=?'
            params.append(int(to_ts))
        if stream and stream != 'all':
            query += ' AND stream=?'
            params.append(stream)
        if status and status != 'all':
            query += ' AND status=?'
            params.append(status)
        query += ' ORDER BY ts DESC LIMIT ?'
        params.append(int(limit))
        conn, rlock = self._read_conn()
        with rlock:
            rows = conn.execute(query, params).fetchall()
            disp_rows = conn.execute(
                'SELECT id, ref_id, stream, recipients, subject, note, message_id, ts FROM crowd_dispatches WHERE ts>=? ORDER BY ts DESC LIMIT 500',
                (int(since),)
            ).fetchall()
        by_ref = {}
        for dr in disp_rows:
            if dr[1] and dr[1] not in by_ref:
                by_ref[dr[1]] = {
                    'id': dr[0], 'ref_id': dr[1], 'stream': dr[2], 'recipients': dr[3],
                    'subject': dr[4], 'note': dr[5], 'message_id': dr[6], 'ts': dr[7]
                }
        events = []
        for r in rows:
            try:
                bd = json.loads(r[7]) if r[7] else {}
            except Exception:
                bd = {}
            events.append({
                'id': r[0],
                'stream': r[1],
                'camera_name': r[2],
                'vehicle_count': r[3],
                'peak_count': r[4],
                'threshold': r[5],
                'duration_sec': r[6],
                'breakdown': bd,
                'status': r[8],
                'ts': r[9],
                'resolved_ts': r[10],
                'has_snapshot': bool(r[11]),
                'photo_url': f'/overcrowding/{r[0]}/photo' if r[11] else None,
                'last_dispatch': by_ref.get(r[0]),
            })
        return events
    def overcrowding_photo(self, eid):
        blob = self._read_photo('crowd', eid, 'snapshot')
        if blob:
            return blob
        conn, rlock = self._read_conn()
        with rlock:
            row = conn.execute('SELECT snapshot FROM overcrowding_events WHERE id=?', (eid,)).fetchone()
        return row[0] if row and row[0] else None
    def clear_overcrowding_events(self, stream=None):
        with self.lock:
            if stream and stream != 'all':
                self.db.execute('DELETE FROM overcrowding_events WHERE stream=?', (stream,))
            else:
                self.db.execute('DELETE FROM overcrowding_events')
            self.db.commit()
        if not stream or stream == 'all':
            try:
                self._photo_queue.put_nowait(('crowd_clear',))
            except Exception:
                pass
        self._bump_version('crowd')
    def resolve_overcrowding_event(self, eid=None, stream=None, status='resolved', resolved_ts=None):
        """Immediately delete overcrowding event(s) from DB and return (count, affected_streams)."""
        affected_streams = []
        changed = 0
        with self.lock:
            if eid:
                rows = self.db.execute(
                    'SELECT id, stream FROM overcrowding_events WHERE id=?',
                    (str(eid),)
                ).fetchall()
            elif stream and stream != 'all':
                rows = self.db.execute(
                    'SELECT id, stream FROM overcrowding_events WHERE stream=?',
                    (str(stream),)
                ).fetchall()
            else:
                rows = self.db.execute(
                    'SELECT id, stream FROM overcrowding_events'
                ).fetchall()
            for r_id, r_stream in rows:
                if r_stream and r_stream not in affected_streams:
                    affected_streams.append(r_stream)
                self.db.execute('DELETE FROM overcrowding_events WHERE id=?', (r_id,))
                changed += 1
            if changed:
                self.db.commit()
        if changed:
            self._bump_version('crowd')
        return changed, affected_streams
    @staticmethod
    def _pick_upgraded_type(existing_type, candidate_type, existing_conf=0.0, candidate_conf=0.0, trust_candidate=False):
        e = normalize_vehicle_type(existing_type)
        c = normalize_vehicle_type(candidate_type)
        if e == c:
            return e
        if trust_candidate:
            return c
        if {e, c} == {'car', 'ambulance'}:
            ec = float(existing_conf or 0.0)
            cc = float(candidate_conf or 0.0)
            if c == 'ambulance':
                return 'ambulance' if cc >= 0.72 else 'car'
            return 'car' if (ec < 0.72 and cc > ec) else 'ambulance'
        if float(candidate_conf or 0.0) > float(existing_conf or 0.0) + 0.08:
            return c
        if e == 'car' and float(existing_conf or 0.0) <= 0.0 and c != 'car':
            return c
        return e
    @staticmethod
    def _are_vtypes_compatible(t1, t2):
        a, b = normalize_vehicle_type(t1), normalize_vehicle_type(t2)
        return a == b or {a, b} <= {'car', 'ambulance'}
    @staticmethod
    def _normalize_plate_set(plates):
        return {re.sub(r'[^A-Z0-9]', '', str(p).upper()) for p in (plates or ()) if p}
    def _upsert_vc_photo_locked(self, row_id, ts_val, photo=None, plate_photo=None):
        """Update lightweight photo flags in records.db and offload JPEG BLOB asynchronously to photos.db."""
        if not row_id or (not photo and not plate_photo):
            return False, False
        cur_row = self.db.execute(
            'SELECT has_photo, has_plate_photo FROM vehicle_counts WHERE id=?',
            (row_id,)
        ).fetchone()
        has_ph = int(bool(photo) or (bool(cur_row[0]) if cur_row else False))
        has_pl = int(bool(plate_photo) or (bool(cur_row[1]) if cur_row else False))
        self.db.execute(
            'UPDATE vehicle_counts SET has_photo=?, has_plate_photo=? WHERE id=?',
            (has_ph, has_pl, row_id)
        )
        self._enqueue_photo('vc', row_id, int(ts_val or int(time.time() * 1000)), photo, plate_photo, merge_larger=True)
        return bool(has_ph), bool(has_pl)

    def save_vehicle_count_photo(self, row_id, ts, photo, plate_photo=None):
        """Save or upgrade a closer/sharper snapshot for an existing vehicle_counts row."""
        if not row_id or (not photo and not plate_photo):
            return False
        changed = False
        with self.lock:
            exists = self.db.execute('SELECT ts FROM vehicle_counts WHERE id=?', (row_id,)).fetchone()
            if exists:
                ts_use = int(ts or exists[0] or int(time.time() * 1000))
                has_ph, has_pl = self._upsert_vc_photo_locked(row_id, ts_use, photo, plate_photo)
                if has_ph or has_pl:
                    self.db.commit()
                    changed = True
        if changed:
            self._bump_version('vc', 'amb')
        return changed

    def vehicle_count_photo(self, row_id, kind='photo'):
        """Read persisted JPEG snapshot ('photo' or 'plate') from photos.db (with legacy fallback)."""
        if not row_id:
            return None
        col = 'photo' if kind == 'photo' else 'plate_photo'
        blob = self._read_photo('vc', row_id, col)
        if blob:
            return blob
        conn, rlock = self._read_conn()
        with rlock:
            row = conn.execute(f'SELECT {col} FROM vehicle_count_photos WHERE id=?', (row_id,)).fetchone()
        return bytes(row[0]) if (row and row[0]) else None

    def _claim_gate_row(self, row, stream, vtype, clean_plate=None, conf=None, prefer_new_plate=False, photo=None, plate_photo=None, ts_val=None):
        """Merge a synchronized multi-camera or track-stitched observation into an existing vehicle_counts record."""
        row_id, row_stream, cur_vtype, cur_plate, cur_conf, cur_merged = row
        merged = _merge_stream_csv(cur_merged or row_stream, row_stream, stream)
        cur_conf_f = float(cur_conf or 0)
        cand_conf_f = float(conf or 0)
        new_vtype = self._pick_upgraded_type(cur_vtype, vtype, cur_conf_f, cand_conf_f)
        if not cur_plate:
            new_plate = clean_plate
        elif clean_plate and prefer_new_plate and cand_conf_f > cur_conf_f + 0.04:
            new_plate = clean_plate
        else:
            new_plate = cur_plate
        new_conf = max(cur_conf_f, cand_conf_f)
        self.db.execute(
            'UPDATE vehicle_counts SET vehicle_type=?, plate=?, confidence=?, merged_streams=? WHERE id=?',
            (new_vtype, new_plate, new_conf, merged, row_id)
        )
        if photo or plate_photo:
            self._upsert_vc_photo_locked(row_id, ts_val, photo, plate_photo)
        self.db.commit()
        self._bump_version('vc', 'amb')
        return row_id
    @staticmethod
    def _norm_plate(plate):
        return re.sub(r'[^A-Z0-9]', '', str(plate or '').upper())

    def record_vehicle_count(self, stream, direction, vehicle_type, plate, track_id, confidence, ts, dedup_gap_ms=1800000, gate_group='', gate_dedup_ms=15000, coactive_plates=None, photo=None, plate_photo=None, eid=None):
        """Persist an incoming, outgoing, or basement gate vehicle event with same-gate fuzzy OCR + 1-to-1 dedup."""
        if direction not in GATE_DIRECTIONS:
            return None, False
        vtype = normalize_vehicle_type(vehicle_type)
        clean_plate = plate.upper() if plate else None
        norm_grp = normalize_gate_group(gate_group)
        ts_val = int(ts)
        conf_val = float(confidence or 0)
        gate_dedup_ms = max(0, int(gate_dedup_ms or 0))
        coactive_set = self._normalize_plate_set(coactive_plates)
        with self.lock:
            # Tier 1: Exact or OCR-confusable plate match across the visit gap window
            if clean_plate:
                plate_cands = self.db.execute(
                    'SELECT id, stream, vehicle_type, plate, confidence, merged_streams FROM vehicle_counts '
                    'WHERE direction=? AND plate IS NOT NULL AND ts>=? AND ts<=? ORDER BY ABS(ts - ?) ASC',
                    (direction, ts_val - dedup_gap_ms, ts_val + dedup_gap_ms, ts_val)
                ).fetchall()
                for row in plate_cands:
                    if self._norm_plate(row[3]) in coactive_set:
                        continue
                    if are_plates_similar_vc(row[3], clean_plate, allow_single_edit=False):
                        return self._claim_gate_row(row, stream, vtype, clean_plate, conf_val, prefer_new_plate=True, photo=photo, plate_photo=plate_photo, ts_val=ts_val), True

                # Tier 1B: Short-window dedup (same-camera confusable only, peer-camera 1-edit ONLY when sharing explicit gate_group)
                same_cam_win = 12000
                short_win = max(same_cam_win, gate_dedup_ms)
                short_cands = self.db.execute(
                    "SELECT id, stream, vehicle_type, plate, confidence, merged_streams, COALESCE(gate_group,''), ts FROM vehicle_counts "
                    "WHERE direction=? AND plate IS NOT NULL AND ts>=? AND ts<=? ORDER BY ABS(ts - ?) ASC",
                    (direction, ts_val - short_win, ts_val + short_win, ts_val)
                ).fetchall()
                for row in short_cands:
                    if self._norm_plate(row[3]) in coactive_set:
                        continue
                    dt_row = abs(int(row[7]) - ts_val)
                    claimed = set(_merge_stream_csv(row[5] or row[1], row[1]).split(','))
                    in_same_stream = (stream in claimed) and (dt_row <= same_cam_win)
                    in_peer_gate = bool(norm_grp) and (stream not in claimed) and (normalize_gate_group(row[6]) == norm_grp) and (dt_row <= gate_dedup_ms)
                    if in_same_stream and are_plates_similar_vc(row[3], clean_plate, allow_single_edit=False):
                        return self._claim_gate_row(row[:6], stream, vtype, clean_plate, conf_val, prefer_new_plate=True, photo=photo, plate_photo=plate_photo, ts_val=ts_val), True
                    if in_peer_gate and are_plates_similar_vc(row[3], clean_plate, allow_single_edit=True):
                        return self._claim_gate_row(row[:6], stream, vtype, clean_plate, conf_val, prefer_new_plate=True, photo=photo, plate_photo=plate_photo, ts_val=ts_val), True

            # Tier 2 & 3: Dynamic multi-camera 1-to-1 consumption within gate_dedup_ms ONLY for cameras with explicit gate_group
            if gate_dedup_ms > 0 and norm_grp:
                gate_rows = self.db.execute(
                    "SELECT id, stream, vehicle_type, plate, confidence, merged_streams, ts FROM vehicle_counts "
                    "WHERE direction=? AND LOWER(TRIM(COALESCE(gate_group,'')))=? AND ts>=? AND ts<=? ORDER BY ABS(ts - ?) ASC",
                    (direction, norm_grp, ts_val - gate_dedup_ms, ts_val + gate_dedup_ms, ts_val)
                ).fetchall()
                unclaimed = []
                for row in gate_rows:
                    claimed = set(_merge_stream_csv(row[5] or row[1], row[1]).split(','))
                    if stream not in claimed:
                        unclaimed.append(row)

                if clean_plate:
                    # Tier 2: 1-char OCR variant on a peer camera at the same gate
                    for row in unclaimed:
                        if row[3] and self._norm_plate(row[3]) not in coactive_set and are_plates_similar_vc(row[3], clean_plate, allow_single_edit=True):
                            return self._claim_gate_row(row[:6], stream, vtype, clean_plate, conf_val, prefer_new_plate=True, photo=photo, plate_photo=plate_photo, ts_val=ts_val), True
                    # Tier 3: Attach late plate onto an unplated peer-camera detection of the same vehicle type
                    unplated = [r for r in unclaimed if not r[3] and self._are_vtypes_compatible(r[2], vtype)]
                    unplated.sort(key=lambda r: (0 if normalize_vehicle_type(r[2]) == vtype else 1, abs(int(r[6]) - ts_val)))
                    if unplated:
                        return self._claim_gate_row(unplated[0][:6], stream, vtype, clean_plate, conf_val, prefer_new_plate=True, photo=photo, plate_photo=plate_photo, ts_val=ts_val), True
                else:
                    # Tier 3b: Unplated detection on a peer camera claims 1 compatible peer row (prefers exact type + unplated first)
                    compat = [r for r in unclaimed if self._are_vtypes_compatible(r[2], vtype)]
                    compat.sort(key=lambda r: (0 if normalize_vehicle_type(r[2]) == vtype else 1, 0 if not r[3] else 1, abs(int(r[6]) - ts_val)))
                    if compat:
                        return self._claim_gate_row(compat[0][:6], stream, vtype, None, conf_val, photo=photo, plate_photo=plate_photo, ts_val=ts_val), True

            eid = str(eid or uuid.uuid4().hex)
            has_ph = int(bool(photo))
            has_pl = int(bool(plate_photo))
            self.db.execute(
                'INSERT INTO vehicle_counts(id, stream, direction, vehicle_type, plate, track_id, confidence, ts, gate_group, merged_streams, has_photo, has_plate_photo) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',
                (eid, stream, direction, vtype, clean_plate, track_id, conf_val, ts_val, norm_grp, stream, has_ph, has_pl)
            )
            if has_ph or has_pl:
                self._upsert_vc_photo_locked(eid, ts_val, photo, plate_photo)
            self.db.commit()
        self._bump_version('vc', 'amb')
        return eid, False
    def update_vehicle_count(self, row_id, vehicle_type=None, plate=None, dedup_gap_ms=1800000, gate_dedup_ms=15000, confidence=None, coactive_plates=None, photo=None, plate_photo=None):
        """Refine vehicle type or attach/consensus-update ANPR plate (merging duplicate rows cleanly)."""
        if not row_id:
            return row_id
        gate_dedup_ms = max(0, int(gate_dedup_ms or 0))
        same_cam_win = 12000
        coactive_set = self._normalize_plate_set(coactive_plates)
        with self.lock:
            cur_row = self.db.execute(
                "SELECT stream, direction, COALESCE(gate_group,''), vehicle_type, plate, ts, merged_streams, confidence FROM vehicle_counts WHERE id=?",
                (row_id,)
            ).fetchone()
            if not cur_row:
                return row_id
            cur_stream, direction, cur_grp, cur_vtype, cur_plate, cur_ts, cur_merged, cur_conf = cur_row
            norm_grp = normalize_gate_group(cur_grp)
            cur_streams = [s for s in _merge_stream_csv(cur_merged or cur_stream, cur_stream).split(',') if s]
            cur_stream_set = set(cur_streams)
            cur_conf_f = float(cur_conf or 0)
            cand_conf_f = float(confidence) if confidence is not None else cur_conf_f
            # Allow two-way type correction from track voter when single-camera, or confidence-weighted when merged
            if vehicle_type:
                new_vtype = self._pick_upgraded_type(
                    cur_vtype, vehicle_type, cur_conf_f, cand_conf_f,
                    trust_candidate=(len(cur_streams) <= 1)
                )
            else:
                new_vtype = cur_vtype
            clean_plate = plate.upper() if plate else cur_plate
            if clean_plate and clean_plate != cur_plate:
                cands = self.db.execute(
                    "SELECT id, stream, COALESCE(gate_group,''), vehicle_type, plate, ts, merged_streams, confidence FROM vehicle_counts "
                    "WHERE direction=? AND plate IS NOT NULL AND ts>=? AND ts<=? AND id!=? ORDER BY ABS(ts - ?) ASC",
                    (direction, int(cur_ts) - dedup_gap_ms, int(cur_ts) + dedup_gap_ms, row_id, int(cur_ts))
                ).fetchall()
                other = next((
                    r for r in cands
                    if self._norm_plate(r[4]) not in coactive_set and are_plates_similar_vc(r[4], clean_plate, allow_single_edit=False)
                ), None)
                if not other:
                    for r in cands:
                        if self._norm_plate(r[4]) in coactive_set:
                            continue
                        dt_row = abs(int(r[5]) - int(cur_ts))
                        other_set = set(_merge_stream_csv(r[6] or r[1], r[1]).split(','))
                        in_same_stream = (not cur_stream_set.isdisjoint(other_set)) and (dt_row <= same_cam_win)
                        in_peer_gate = bool(norm_grp) and cur_stream_set.isdisjoint(other_set) and (normalize_gate_group(r[2]) == norm_grp) and (dt_row <= gate_dedup_ms)
                        if in_same_stream and are_plates_similar_vc(r[4], clean_plate, allow_single_edit=False):
                            other = r
                            break
                        if in_peer_gate and are_plates_similar_vc(r[4], clean_plate, allow_single_edit=True):
                            other = r
                            break
                if other:
                    other_conf_f = float(other[7] or 0)
                    target_type = self._pick_upgraded_type(other[3], new_vtype, other_conf_f, cand_conf_f)
                    merged_union = _merge_stream_csv(other[6] or other[1], other[1], *cur_streams)
                    best_plate = clean_plate if (cand_conf_f > other_conf_f + 0.04) else other[4]
                    best_conf = max(other_conf_f, cand_conf_f)
                    self.db.execute(
                        'UPDATE vehicle_counts SET vehicle_type=?, plate=?, confidence=?, merged_streams=? WHERE id=?',
                        (target_type, best_plate, best_conf, merged_union, other[0])
                    )
                    old_ph = self._read_photo('vc', row_id, 'photo')
                    old_pl = self._read_photo('vc', row_id, 'plate_photo')
                    if old_ph is None or old_pl is None:
                        src_ph_row = self.db.execute('SELECT photo, plate_photo FROM vehicle_count_photos WHERE id=?', (row_id,)).fetchone()
                        if src_ph_row:
                            if old_ph is None:
                                old_ph = src_ph_row[0]
                            if old_pl is None:
                                old_pl = src_ph_row[1]
                    merged_ph = photo if (photo and (not old_ph or len(photo) >= len(old_ph))) else old_ph
                    merged_pl = plate_photo if plate_photo else old_pl
                    if merged_ph or merged_pl:
                        self._upsert_vc_photo_locked(other[0], int(cur_ts), merged_ph, merged_pl)
                    self.db.execute('DELETE FROM vehicle_count_photos WHERE id=?', (row_id,))
                    try:
                        self._photo_queue.put_nowait(('vc_del', str(row_id)))
                    except Exception:
                        pass
                    self.db.execute('DELETE FROM vehicle_counts WHERE id=?', (row_id,))
                    self.db.commit()
                    self._bump_version('vc', 'amb')
                    return other[0]
            new_conf = max(cur_conf_f, cand_conf_f)
            self.db.execute(
                'UPDATE vehicle_counts SET vehicle_type=?, plate=?, confidence=?, merged_streams=? WHERE id=?',
                (new_vtype, clean_plate, new_conf, ','.join(cur_streams), row_id)
            )
            if photo or plate_photo:
                self._upsert_vc_photo_locked(row_id, int(cur_ts), photo, plate_photo)
            self.db.commit()
        self._bump_version('vc', 'amb')
        return row_id
    @staticmethod
    def _empty_vtype_bucket():
        return {'car': 0, 'bike': 0, 'auto': 0, 'ambulance': 0, 'total': 0}

    @staticmethod
    def _append_direction_filter(sql, params, direction):
        if direction == 'main':
            sql += " AND direction IN ('incoming','outgoing')"
        elif direction == 'basement':
            sql += " AND direction IN ('basement_incoming','basement_outgoing')"
        elif direction in GATE_DIRECTIONS:
            sql += ' AND direction=?'
            params.append(direction)
        return sql

    def vehicle_counts_summary(self, from_ts=0, to_ts=None, granularity='hourly', event_limit=50, direction=None, vehicle_type=None):
        """Query persisted historical incoming/outgoing and basement vehicle counts from vehicle_counts table."""
        end_ts = int(to_ts) if to_ts is not None else int(time.time() * 1000)
        start_ts = max(0, int(from_ts or 0))
        devices = {d['stream']: d for d in self.devices()}
        if granularity in ('hourly', 'daily'):
            is_daily = (granularity == 'daily')
        else:
            is_daily = (start_ts > 0 and (end_ts - start_ts) > 48 * 3600000) or (start_ts == 0)
        bucket_ms = 86400000 if is_daily else 3600000

        ev_sql = (
            "SELECT id, stream, direction, vehicle_type, plate, confidence, ts, COALESCE(gate_group,''), COALESCE(merged_streams,'') "
            "FROM vehicle_counts WHERE ts>=? AND ts<=?"
        )
        ev_params = [start_ts, end_ts]
        ev_sql = self._append_direction_filter(ev_sql, ev_params, direction)
        if vehicle_type in VEHICLE_TYPES:
            ev_sql += ' AND vehicle_type=?'
            ev_params.append(vehicle_type)
        ev_sql += ' ORDER BY ts DESC LIMIT ?'
        ev_params.append(max(1, int(event_limit)))

        all_time_cached = self._cached_fetch(
            'vc_all_time',
            ('meta', 'vc'),
            lambda: self._load_vc_all_time_stats(),
            max_age_on_clean=15.0,
            min_fresh_on_dirty=0.0,
        )

        conn, rlock = self._read_conn()
        with rlock:
            agg_rows = conn.execute(
                'SELECT direction, vehicle_type, COUNT(*) FROM vehicle_counts WHERE ts>=? AND ts<=? GROUP BY direction, vehicle_type',
                (start_ts, end_ts)
            ).fetchall()
            cam_rows = conn.execute(
                'SELECT stream, direction, vehicle_type, COUNT(*) FROM vehicle_counts WHERE ts>=? AND ts<=? GROUP BY stream, direction, vehicle_type',
                (start_ts, end_ts)
            ).fetchall()
            hist_rows = conn.execute(
                'SELECT ((CAST(ts AS INTEGER) + ?) / ? * ? - ?) AS b_ts, direction, vehicle_type, COUNT(*) '
                'FROM vehicle_counts WHERE ts>=? AND ts<=? GROUP BY b_ts, direction, vehicle_type ORDER BY b_ts',
                (IST_OFFSET_MS, bucket_ms, bucket_ms, IST_OFFSET_MS, start_ts, end_ts)
            ).fetchall()
            event_rows = conn.execute(ev_sql, ev_params).fetchall()

        agg_buckets = {d: self._empty_vtype_bucket() for d in GATE_DIRECTIONS}
        for dir_key, vtype, cnt in agg_rows:
            if dir_key in agg_buckets:
                vt = normalize_vehicle_type(vtype)
                agg_buckets[dir_key][vt] += int(cnt)
                agg_buckets[dir_key]['total'] += int(cnt)

        all_buckets = all_time_cached['buckets']
        bounds = all_time_cached['bounds']
        incoming = agg_buckets['incoming']
        outgoing = agg_buckets['outgoing']
        all_in = all_buckets['incoming']
        all_out = all_buckets['outgoing']

        cam_map = {}
        for stream, dir_key, vtype, cnt in cam_rows:
            vt = normalize_vehicle_type(vtype)
            key = (stream, dir_key)
            if key not in cam_map:
                dev = devices.get(stream, {})
                cam_map[key] = {
                    'stream': stream,
                    'name': dev.get('name', stream),
                    'role': dev.get('role', dir_key),
                    'direction': dir_key,
                    'gate_group': dev.get('gate_group', ''),
                    **self._empty_vtype_bucket()
                }
            cam_map[key][vt] += int(cnt)
            cam_map[key]['total'] += int(cnt)

        hist_buckets = {}
        basement_hist_buckets = {}
        for b_ts, dir_key, vtype, cnt in hist_rows:
            if dir_key in ('incoming', 'outgoing'):
                target_map, side_key = hist_buckets, dir_key
            elif dir_key in ('basement_incoming', 'basement_outgoing'):
                target_map = basement_hist_buckets
                side_key = 'incoming' if dir_key == 'basement_incoming' else 'outgoing'
            else:
                continue
            vt = normalize_vehicle_type(vtype)
            b_ts_int = int(b_ts)
            slot = target_map.setdefault(b_ts_int, {
                'bucket': b_ts_int,
                'incoming': self._empty_vtype_bucket(),
                'outgoing': self._empty_vtype_bucket()
            })
            side = slot[side_key]
            c_int = int(cnt)
            side[vt] += c_int
            side['total'] += c_int

        recent_events = []
        for r in event_rows:
            streams_seen = [s for s in _merge_stream_csv(r[8] or r[1], r[1]).split(',') if s]
            dev_info = devices.get(r[1], {})
            grp_disp = dev_info.get('gate_group') or r[7] or ''
            recent_events.append({
                'id': r[0],
                'stream': r[1],
                'camera': dev_info.get('name', r[1]),
                'direction': r[2],
                'vehicle_type': normalize_vehicle_type(r[3]),
                'plate': r[4],
                'confidence': round(float(r[5]), 2) if r[5] is not None else None,
                'ts': r[6],
                'gate_group': grp_disp,
                'merged_streams': streams_seen,
                'merged_cameras': [devices.get(s, {}).get('name', s) for s in streams_seen]
            })

        return {
            'window': {'from_ts': start_ts, 'to_ts': end_ts, 'granularity': 'daily' if is_daily else 'hourly'},
            'incoming': incoming,
            'outgoing': outgoing,
            'basement': {
                'incoming': agg_buckets['basement_incoming'],
                'outgoing': agg_buckets['basement_outgoing'],
                'history': [basement_hist_buckets[k] for k in sorted(basement_hist_buckets.keys())],
                'all_time': {
                    'incoming': all_buckets['basement_incoming'],
                    'outgoing': all_buckets['basement_outgoing'],
                }
            },
            'by_camera': sorted(cam_map.values(), key=lambda x: (x['direction'], -x['total'])),
            'history': [hist_buckets[k] for k in sorted(hist_buckets.keys())],
            'recent_events': recent_events,
            'all_time': {
                'incoming': all_in,
                'outgoing': all_out,
                'earliest_ts': bounds[0] if bounds else None,
                'latest_ts': bounds[1] if bounds else None
            }
        }
    def _load_vc_all_time_stats(self):
        conn, rlock = self._read_conn()
        with rlock:
            all_rows = conn.execute(
                'SELECT direction, vehicle_type, COUNT(*) FROM vehicle_counts GROUP BY direction, vehicle_type'
            ).fetchall()
            bounds = conn.execute('SELECT MIN(ts), MAX(ts) FROM vehicle_counts').fetchone()
        all_buckets = {d: self._empty_vtype_bucket() for d in GATE_DIRECTIONS}
        for dir_key, vtype, cnt in all_rows:
            if dir_key in all_buckets:
                vt = normalize_vehicle_type(vtype)
                all_buckets[dir_key][vt] += int(cnt)
                all_buckets[dir_key]['total'] += int(cnt)
        return {'buckets': all_buckets, 'bounds': bounds}
    def vehicle_counts_events(self, from_ts=0, to_ts=None, direction=None, vehicle_type=None, limit=5000):
        end_ts = int(to_ts) if to_ts is not None else int(time.time() * 1000)
        start_ts = max(0, int(from_ts or 0))
        devices = {d['stream']: d for d in self.devices()}
        sql = "SELECT id, stream, direction, vehicle_type, plate, confidence, ts, COALESCE(gate_group,''), COALESCE(merged_streams,''), COALESCE(has_photo, 0), COALESCE(has_plate_photo, 0) FROM vehicle_counts WHERE ts>=? AND ts<=?"
        params = [start_ts, end_ts]
        sql = self._append_direction_filter(sql, params, direction)
        if vehicle_type in VEHICLE_TYPES:
            sql += ' AND vehicle_type=?'
            params.append(vehicle_type)
        sql += ' ORDER BY ts DESC LIMIT ?'
        params.append(max(1, min(20000, int(limit))))
        conn, rlock = self._read_conn()
        with rlock:
            rows = conn.execute(sql, params).fetchall()
        out = []
        for r in rows:
            streams_seen = [s for s in _merge_stream_csv(r[8] or r[1], r[1]).split(',') if s]
            dev_info = devices.get(r[1], {})
            has_ph = bool(r[9])
            has_pl = bool(r[10])
            out.append({
                'id': r[0], 'stream': r[1], 'camera': dev_info.get('name', r[1]),
                'direction': r[2], 'vehicle_type': normalize_vehicle_type(r[3]),
                'plate': r[4], 'confidence': round(float(r[5]), 2) if r[5] is not None else None, 'ts': r[6],
                'gate_group': dev_info.get('gate_group') or r[7] or '',
                'merged_streams': streams_seen,
                'merged_cameras': [devices.get(s, {}).get('name', s) for s in streams_seen],
                'has_photo': has_ph,
                'has_plate_photo': has_pl,
                'photo_url': f"/vehicle-counts/{r[0]}/photo" if has_ph else None,
                'plate_url': f"/vehicle-counts/{r[0]}/plate" if has_pl else None,
            })
        return out
def _pick_journey_plate(reads):
    scores = collections.defaultdict(float)
    for r in reads:
        p = str(r.get('plate') or '').upper()
        if not p:
            continue
        bonus = 0.05 if STRICT_RE.match(p.lower()) else 0.0
        scores[p] += float(r.get('confidence') or 0.70) + bonus
    return max(scores.items(), key=lambda x: x[1])[0] if scores else (reads[0].get('plate') or '')

def _pick_journey_vtype(reads):
    weights = collections.defaultdict(float)
    counts = collections.Counter()
    for r in reads:
        vt = normalize_vehicle_type(r.get('vehicle_type'))
        weights[vt] += max(0.30, float(r.get('confidence') or 0.70))
        counts[vt] += 1
    total = sum(weights.values()) or 1.0
    amb_share = weights.get('ambulance', 0.0) / total
    req_amb = 2 if len(reads) >= 2 else 1
    if counts.get('ambulance', 0) >= req_amb and amb_share > 0.55:
        return 'ambulance'
    non_amb = [(vt, w) for vt, w in weights.items() if vt != 'ambulance']
    if non_amb:
        return max(non_amb, key=lambda x: x[1])[0]
    return max(weights.items(), key=lambda x: x[1])[0]

def _hydrate_visit_row(row, devices, grace_ms, now_ms):
    """Convert a materialized visits SQLite row into the API journey dictionary."""
    (plate, vtype, entry_id, entry_stream, entry_ts, entry_has_ph, entry_has_pl, entry_conf,
     last_id, last_stream, last_ts, last_has_ph, last_has_pl, last_conf,
     exit_confirmed, auto_closed, reads_count, cameras_json) = row
    entry_ts = int(entry_ts)
    last_ts = int(last_ts)
    try:
        cam_slots = json.loads(cameras_json) if cameras_json else []
    except Exception:
        cam_slots = []
    cameras_out = []
    for slot in cam_slots:
        st = slot.get('stream', '')
        dev = devices.get(st, {})
        photo_id = slot.get('photo_id')
        plate_id = slot.get('plate_id')
        sid_slot = slot.get('id') or photo_id or plate_id
        cameras_out.append({
            'stream': st,
            'name': dev.get('name', st),
            'role': dev.get('role', 'unassigned'),
            'id': sid_slot,
            'reads': int(slot.get('reads') or 1),
            'first': int(slot.get('first') or entry_ts),
            'last': int(slot.get('last') or last_ts),
            'photo_url': f'/sightings/{photo_id}/photo' if photo_id else None,
            'plate_url': f'/sightings/{plate_id}/plate' if plate_id else None,
            'confidence': slot.get('confidence') or 0,
        })
    exit_dev = devices.get(last_stream, {})
    if exit_confirmed:
        status, exited_at, exit_conf_flag = 'exited', last_ts, True
        exit_obj = {
            'id': last_id,
            'stream': last_stream,
            'device': exit_dev.get('name', last_stream),
            'role': exit_dev.get('role', 'exit'),
            'at': exited_at,
            'photo_url': f'/sightings/{last_id}/photo' if last_has_ph else None,
            'plate_url': f'/sightings/{last_id}/plate' if last_has_pl else None,
            'confidence': last_conf,
            'inferred': False,
        }
    elif auto_closed:
        status, exited_at, exit_conf_flag = 'exited', last_ts, False
        exit_obj = {
            'id': None,
            'stream': None,
            'device': 'Prior Exit Unseen (Re-entry)',
            'role': None,
            'at': exited_at,
            'photo_url': None,
            'plate_url': None,
            'confidence': None,
            'inferred': True,
        }
    elif grace_ms > 0 and (now_ms - last_ts) > grace_ms:
        status, exited_at, exit_conf_flag = 'exited', last_ts + grace_ms, False
        grace_min_lbl = int(round(grace_ms / 60000))
        exit_obj = {
            'id': None,
            'stream': None,
            'device': f'Grace Timeout (+{grace_min_lbl}m)',
            'role': None,
            'at': exited_at,
            'photo_url': None,
            'plate_url': None,
            'confidence': None,
            'inferred': True,
        }
    else:
        status, exited_at, exit_conf_flag = 'on_site', None, False
        exit_obj = None
    end = exited_at or now_ms
    entry_dev = devices.get(entry_stream, {})
    return {
        'plate': plate,
        'vehicle_type': normalize_vehicle_type(vtype),
        'status': status,
        'exit_confirmed': exit_conf_flag,
        'entry': {
            'id': entry_id,
            'stream': entry_stream,
            'device': entry_dev.get('name', entry_stream),
            'at': entry_ts,
            'photo_url': f'/sightings/{entry_id}/photo' if entry_has_ph else None,
            'plate_url': f'/sightings/{entry_id}/plate' if entry_has_pl else None,
            'confidence': entry_conf,
        },
        'exit': exit_obj,
        'cameras': cameras_out,
        'camera_count': len(cameras_out),
        'reads': int(reads_count or 1),
        'first_at': entry_ts,
        'last_at': last_ts,
        'dwell_ms': max(0, end - entry_ts),
    }


def query_journeys(store, since_ms, to_ts=None, plate_filter=None, vtype_filter=None, status_filter=None,
                   camera_filter=None, page=None, limit=50000):
    """Query materialized visits in SQLite with lock-free WAL concurrency, FTS5 trigram search, and SQL pagination."""
    rules = store.rules()
    grace_ms = rules['exit_grace_min'] * 60000
    devices = {d['stream']: d for d in store.devices()}
    now_ms = int(time.time() * 1000)

    win_clauses = []
    win_params = []
    since_val = max(0, int(since_ms or 0))
    if grace_ms > 0:
        win_clauses.append('entry_ts>=?')
        win_params.append(since_val)
    else:
        win_clauses.append('(entry_ts>=? OR last_ts>=? OR (exit_confirmed=0 AND auto_closed=0))')
        win_params.extend([since_val, since_val])
    if to_ts is not None:
        win_clauses.append('entry_ts<=?')
        win_params.append(int(to_ts))
    win_sql = ' AND '.join(win_clauses)

    clauses = list(win_clauses)
    params = list(win_params)

    if grace_ms > 0:
        cutoff_grace = now_ms - grace_ms
        if status_filter == 'on_site':
            clauses.append('exit_confirmed=0 AND auto_closed=0 AND last_ts>=?')
            params.append(cutoff_grace)
        elif status_filter == 'exited':
            clauses.append('(exit_confirmed=1 OR auto_closed=1 OR last_ts<?)')
            params.append(cutoff_grace)
    else:
        if status_filter == 'on_site':
            clauses.append('exit_confirmed=0 AND auto_closed=0')
        elif status_filter == 'exited':
            clauses.append('(exit_confirmed=1 OR auto_closed=1)')

    if vtype_filter and vtype_filter != 'all':
        clauses.append('vehicle_type=?')
        params.append(normalize_vehicle_type(vtype_filter))

    if camera_filter and camera_filter != 'all':
        if camera_filter == 'role_entry':
            clauses.append("camera_roles_csv LIKE '%,entry,%'")
        elif camera_filter == 'role_exit':
            clauses.append("camera_roles_csv LIKE '%,exit,%'")
        elif camera_filter == 'role_checkpoint':
            clauses.append('has_checkpoint_cam=1')
        else:
            clauses.append('(camera_streams_csv LIKE ? OR search_blob LIKE ?)')
            params.extend([f'%,{camera_filter},%', f'%{str(camera_filter).strip().upper()}%'])

    if plate_filter and str(plate_filter).strip():
        q_raw = str(plate_filter).strip().upper()
        q_alnum = _CLEAN_PLATE_RE.sub('', q_raw)
        q_conf = q_alnum.translate(_VC_CONFUSABLE) if q_alnum else q_raw
        if len(q_conf) >= 3 and getattr(store, '_has_visits_fts', False):
            q_fts = '"' + q_conf.replace('"', '""') + '"'
            if ' ' in q_raw and q_raw != q_conf and len(q_raw) >= 3:
                q_fts = f'{q_fts} OR "' + q_raw.replace('"', '""') + '"'
            clauses.append('visit_id IN (SELECT rowid FROM visits_fts WHERE visits_fts MATCH ?)')
            params.append(q_fts)
        else:
            clauses.append('(search_blob LIKE ? OR search_blob LIKE ?)')
            params.extend([f'%{q_conf}%', f'%{q_raw}%'])

    where_sql = ' AND '.join(clauses)
    lim_val = max(1, min(50000, int(limit or 50000)))
    page_num = max(1, int(page)) if page is not None else 1
    offset_val = (page_num - 1) * lim_val if page is not None else 0

    sel_cols = (
        'plate, vehicle_type, entry_id, entry_stream, entry_ts, entry_has_photo, entry_has_plate, entry_conf, '
        'last_id, last_stream, last_ts, last_has_photo, last_has_plate, last_conf, '
        'exit_confirmed, auto_closed, reads_count, cameras_json'
    )
    conn, rlock = store._read_conn()
    with rlock:
        total_in_window = int(conn.execute(f'SELECT COUNT(*) FROM visits WHERE {win_sql}', win_params).fetchone()[0] or 0)
        if where_sql == win_sql:
            total_filtered = total_in_window
        else:
            total_filtered = int(conn.execute(f'SELECT COUNT(*) FROM visits WHERE {where_sql}', params).fetchone()[0] or 0)
        rows = conn.execute(
            f'SELECT {sel_cols} FROM visits WHERE {where_sql} ORDER BY entry_ts DESC LIMIT ? OFFSET ?',
            params + [lim_val, offset_val]
        ).fetchall()

    out = [_hydrate_visit_row(r, devices, grace_ms, now_ms) for r in rows]
    total_pages = max(1, math.ceil(total_filtered / lim_val)) if lim_val else 1
    return {
        'journeys': out,
        'count': total_filtered,
        'total_in_window': total_in_window,
        'pagination': {
            'page': page_num,
            'limit': lim_val,
            'total': total_filtered,
            'total_pages': total_pages,
        }
    }


def journeys(store, since_ms, plate_filter=None, to_ts=None, limit=50000):
    """Return journey records from materialized visits (backwards-compatible list API)."""
    res = query_journeys(store, since_ms, to_ts=to_ts, plate_filter=plate_filter, limit=limit)
    return res['journeys']


def _cached_window_journeys(store, win_spec, is_heavy_win=False, fresh=False):
    """Fetch unfiltered journeys for a semantic window using materialized visits."""
    def _compute():
        since_ms, to_ms, has_to = _resolve_win_spec(win_spec)
        return query_journeys(store, since_ms, to_ts=to_ms if has_to else None, limit=50000)['journeys']
    if is_heavy_win:
        return store._cached_fetch(
            ('journeys_base', win_spec),
            ('meta', 'sightings'),
            _compute,
            max_age_on_clean=15.0,
            min_fresh_on_dirty=12.0,
            swr_max_age=30.0,
            force_refresh=fresh,
        )
    return store._cached_fetch(
        ('journeys_base', win_spec),
        ('meta', 'sightings'),
        _compute,
        max_age_on_clean=3.0,
        min_fresh_on_dirty=2.0,
        swr_max_age=4.0,
        force_refresh=fresh,
    )

def _filter_journeys_list(base_visits, plate_filter=None, vtype_filter=None):
    res = base_visits
    if plate_filter:
        norm_filter = _CLEAN_PLATE_RE.sub('', plate_filter.strip().upper())
        conf_filter = norm_filter.translate(_VC_CONFUSABLE) if norm_filter else ''
        if norm_filter:
            res = [
                v for v in res
                if _matches_plate_filter([v.get('plate')], v.get('plate'), norm_filter, conf_filter)
            ]
    if vtype_filter and vtype_filter != 'all':
        norm_vt = normalize_vehicle_type(vtype_filter)
        res = [v for v in res if normalize_vehicle_type(v.get('vehicle_type')) == norm_vt]
    return res

def _compute_analytics_from_visits(visits):
    now_sec = int(time.time())
    seconds_today_in_ist = (now_sec + IST_OFFSET_SEC) % 86400
    today = (now_sec - seconds_today_in_ist) * 1000
    dwell = [v['dwell_ms'] for v in visits if v['status'] == 'exited']
    per_camera = collections.Counter()
    hourly = collections.Counter()
    bucket_ms = 3600000
    for v in visits:
        for cam in v['cameras']:
            per_camera[cam['stream']] += cam['reads']
        ist_bucket = (v['first_at'] + IST_OFFSET_MS) // bucket_ms * bucket_ms - IST_OFFSET_MS
        hourly[ist_bucket] += 1
    return {
        'vehicles_today': sum(1 for v in visits if v['first_at'] >= today),
        'on_site': sum(1 for v in visits if v['status'] == 'on_site'),
        'exited': sum(1 for v in visits if v['status'] == 'exited'),
        'unique_plates': len({v['plate'] for v in visits}),
        'avg_dwell_ms': int(sum(dwell) / len(dwell)) if dwell else None,
        'per_camera': dict(per_camera),
        'hourly_entries': [{'bucket': ts, 'count': n} for ts, n in sorted(hourly.items())],
    }

def _compute_analytics_sql(store, win_spec):
    """Compute Gate & Journey KPIs directly from lightweight columns in materialized visits."""
    since_ms, to_ms, has_to = _resolve_win_spec(win_spec)
    rules = store.rules()
    grace_ms = rules['exit_grace_min'] * 60000
    now_ms = int(time.time() * 1000)
    now_sec = int(time.time())
    seconds_today_in_ist = (now_sec + IST_OFFSET_SEC) % 86400
    today_ms = (now_sec - seconds_today_in_ist) * 1000

    clauses = []
    params = []
    since_val = max(0, int(since_ms or 0))
    if grace_ms > 0:
        clauses.append('entry_ts>=?')
        params.append(since_val)
    else:
        clauses.append('(entry_ts>=? OR last_ts>=? OR (exit_confirmed=0 AND auto_closed=0))')
        params.extend([since_val, since_val])
    if has_to and to_ms is not None:
        clauses.append('entry_ts<=?')
        params.append(int(to_ms))

    conn, rlock = store._read_conn()
    with rlock:
        rows = conn.execute(
            f"SELECT plate, entry_ts, last_ts, exit_confirmed, auto_closed, cameras_json FROM visits WHERE {' AND '.join(clauses)}",
            params
        ).fetchall()

    dwell = []
    per_camera = collections.Counter()
    hourly = collections.Counter()
    unique_plates = set()
    vehicles_today = 0
    on_site = 0
    exited = 0
    bucket_ms = 3600000
    for plate, entry_ts_r, last_ts_r, exit_conf, auto_closed, cams_json in rows:
        e_ts = int(entry_ts_r)
        l_ts = int(last_ts_r)
        unique_plates.add(plate)
        if e_ts >= today_ms:
            vehicles_today += 1
        if exit_conf:
            exited += 1
            dwell.append(max(0, l_ts - e_ts))
        elif auto_closed:
            exited += 1
            dwell.append(max(0, l_ts - e_ts))
        elif grace_ms > 0 and (now_ms - l_ts) > grace_ms:
            exited += 1
            dwell.append(max(0, (l_ts + grace_ms) - e_ts))
        else:
            on_site += 1
        if cams_json:
            try:
                for c in json.loads(cams_json):
                    per_camera[c['stream']] += int(c.get('reads') or 1)
            except Exception:
                pass
        ist_bucket = (e_ts + IST_OFFSET_MS) // bucket_ms * bucket_ms - IST_OFFSET_MS
        hourly[ist_bucket] += 1

    return {
        'vehicles_today': vehicles_today,
        'on_site': on_site,
        'exited': exited,
        'unique_plates': len(unique_plates),
        'avg_dwell_ms': int(sum(dwell) / len(dwell)) if dwell else None,
        'per_camera': dict(per_camera),
        'hourly_entries': [{'bucket': ts, 'count': n} for ts, n in sorted(hourly.items())],
    }

def _serialize_json_bundle(data, heavy=False):
    raw = json.dumps(data, separators=(',', ':')).encode('utf-8')
    gz = gzip.compress(raw, compresslevel=5) if len(raw) >= 512 else None
    return {'raw': raw, 'gz': gz, '_heavy': bool(heavy or len(raw) >= 200000)}

def _record_dispatch(store, table, secondary_col, cache_key, ref_id, secondary_val, recipients, subject, note='', message_id='', ts=None):
    """Persist an outbound alert email audit record and bump the matching UI cache version."""
    did = uuid.uuid4().hex
    ts_val = int(ts if ts is not None else time.time() * 1000)
    recips_str = ', '.join(recipients) if isinstance(recipients, (list, tuple)) else str(recipients or '')
    with store.lock:
        store.db.execute(
            f'INSERT INTO {table}(id, ref_id, {secondary_col}, recipients, subject, note, message_id, ts) VALUES(?,?,?,?,?,?,?,?)',
            (did, ref_id or '', secondary_val or '', recips_str, subject, note or '', message_id or '', ts_val)
        )
        store.db.commit()
    store._bump_version(cache_key)
    return {'id': did, 'ref_id': ref_id or '', secondary_col: secondary_val or '', 'recipients': recips_str, 'subject': subject, 'note': note or '', 'message_id': message_id or '', 'ts': ts_val}


def _list_dispatches(store, table, secondary_col, since_ms=0, limit=500):
    """Query persisted outbound alert email records ordered newest first."""
    conn, rlock = store._read_conn()
    with rlock:
        rows = conn.execute(
            f'SELECT id, ref_id, {secondary_col}, recipients, subject, note, message_id, ts FROM {table} WHERE ts>=? ORDER BY ts DESC LIMIT ?',
            (max(0, int(since_ms or 0)), max(1, int(limit)))
        ).fetchall()
    return [
        {'id': r[0], 'ref_id': r[1], secondary_col: r[2], 'recipients': r[3], 'subject': r[4], 'note': r[5], 'message_id': r[6], 'ts': r[7]}
        for r in rows
    ]


def record_ambulance_dispatch(store, ref_id, plate, recipients, subject, note='', message_id='', ts=None):
    clean_plate = plate.upper() if plate else ''
    return _record_dispatch(store, 'ambulance_dispatches', 'plate', 'amb', ref_id, clean_plate, recipients, subject, note=note, message_id=message_id, ts=ts)


def list_ambulance_dispatches(store, since_ms=0, limit=500):
    return _list_dispatches(store, 'ambulance_dispatches', 'plate', since_ms=since_ms, limit=limit)


def record_crowd_dispatch(store, ref_id, stream, recipients, subject, note='', message_id='', ts=None):
    """Persist an overcrowding alert email dispatch record in crowd_dispatches."""
    return _record_dispatch(store, 'crowd_dispatches', 'stream', 'crowd', ref_id, stream or '', recipients, subject, note=note, message_id=message_id, ts=ts)


def list_crowd_dispatches(store, since_ms=0, limit=500):
    """List overcrowding alert email dispatch records since a timestamp."""
    return _list_dispatches(store, 'crowd_dispatches', 'stream', since_ms=since_ms, limit=limit)

def build_ambulance_list(store, hours=24, limit=200, win_spec=None, fresh=False):
    """Build unified Ambulance Registry combining plated ambulance journeys and unplated gate counts."""
    if win_spec is None:
        win_spec = ('hours', round(float(hours), 4))
    since_ms, now_ms, has_to = _resolve_win_spec(win_spec)
    amb_journeys = query_journeys(
        store,
        since_ms,
        to_ts=now_ms if has_to else None,
        vtype_filter='ambulance',
        limit=5000,
    )['journeys']
    vc_events = store.vehicle_counts_events(from_ts=since_ms, to_ts=now_ms, vehicle_type='ambulance', limit=1000)
    dispatches = list_ambulance_dispatches(store, since_ms=since_ms, limit=500)

    by_ref = {}
    by_plate_disp = {}
    for d in dispatches:
        if d.get('ref_id') and d['ref_id'] not in by_ref:
            by_ref[d['ref_id']] = d
        if d.get('plate') and d['plate'] not in by_plate_disp:
            by_plate_disp[d['plate']] = d

    items = []
    for v in amb_journeys:
        entry = v.get('entry') or {}
        exit_info = v.get('exit')
        item_id = entry.get('id') or f"j_{v['plate']}_{v['first_at']}"
        last_disp = by_ref.get(item_id) or by_plate_disp.get(v['plate'])
        items.append({
            'id': item_id,
            'source': 'journey',
            'plate': v['plate'],
            'status': v['status'],
            'exit_confirmed': bool(v.get('exit_confirmed')),
            'direction': 'exited' if v['status'] == 'exited' else 'on_site',
            'entry': entry,
            'exit': exit_info,
            'dwell_ms': v.get('dwell_ms', 0),
            'first_at': v['first_at'],
            'last_at': v['last_at'],
            'cameras': v.get('cameras', []),
            'reads': v.get('reads', 1),
            'confidence': max([c.get('confidence') or 0 for c in v.get('cameras', [])] or [entry.get('confidence') or 0]),
            'photo_url': (exit_info or {}).get('photo_url') or entry.get('photo_url') or next((c.get('photo_url') for c in v.get('cameras', []) if c.get('photo_url')), None),
            'plate_url': entry.get('plate_url') or (exit_info or {}).get('plate_url') or next((c.get('plate_url') for c in v.get('cameras', []) if c.get('plate_url')), None),
            'entry_sighting_id': entry.get('id'),
            'exit_sighting_id': (exit_info or {}).get('id'),
            'last_dispatch': last_disp,
        })

    # Include unplated (or standalone gate-count) ambulances not covered by a plated journey
    conn_ro, rlock_ro = store._read_conn()
    for ev in vc_events:
        ev_plate = ev.get('plate')
        ev_ts = int(ev['ts'])
        covered = False
        if ev_plate:
            for it in items:
                if it['source'] == 'journey' and are_plates_similar_vc(it['plate'], ev_plate, allow_single_edit=True):
                    if (it['first_at'] - 120000) <= ev_ts <= (it['last_at'] + 120000):
                        covered = True
                        break
        if covered:
            continue
        photo_url = ev.get('photo_url')
        plate_url = ev.get('plate_url')
        fb_sid = None
        if not photo_url and ev_plate:
            with rlock_ro:
                srow = conn_ro.execute(
                    'SELECT id, has_plate_photo FROM sightings_meta WHERE conf_key=? AND ts>=? AND ts<=? AND has_photo=1 ORDER BY ABS(ts - ?) ASC LIMIT 1',
                    (_normalize_conf_key(ev_plate), ev_ts - 600000, ev_ts + 600000, ev_ts)
                ).fetchone()
            if srow:
                fb_sid = srow[0]
                photo_url = f"/sightings/{fb_sid}/photo"
                if not plate_url and srow[1]:
                    plate_url = f"/sightings/{fb_sid}/plate"
        is_in = (ev.get('direction') in ('incoming', 'basement_incoming'))
        cam_node = {
            'stream': ev['stream'],
            'name': ev.get('camera') or ev['stream'],
            'role': 'entry' if is_in else 'exit',
            'first': ev_ts,
            'last': ev_ts,
            'reads': 1,
            'confidence': ev.get('confidence'),
            'photo_url': photo_url,
            'plate_url': plate_url,
        }
        gate_node = {
            'stream': ev['stream'],
            'device': ev.get('camera'),
            'at': ev_ts,
            'confidence': ev.get('confidence'),
            'photo_url': photo_url,
            'plate_url': plate_url,
        }
        items.append({
            'id': ev['id'],
            'source': 'gate_count',
            'plate': ev_plate,
            'status': 'on_site' if is_in else 'exited',
            'exit_confirmed': not is_in,
            'direction': ev.get('direction'),
            'entry': gate_node if is_in else None,
            'exit': gate_node if not is_in else None,
            'dwell_ms': 0,
            'first_at': ev_ts,
            'last_at': ev_ts,
            'cameras': [cam_node],
            'merged_cameras': ev.get('merged_cameras') or [ev.get('camera') or ev['stream']],
            'reads': 1,
            'confidence': ev.get('confidence') or 0,
            'photo_url': photo_url,
            'plate_url': plate_url,
            'entry_sighting_id': fb_sid if is_in else None,
            'exit_sighting_id': fb_sid if not is_in else None,
            'last_dispatch': by_ref.get(ev['id']) or (by_plate_disp.get(ev_plate) if ev_plate else None),
        })

    items.sort(key=lambda x: x.get('last_at') or x.get('first_at') or 0, reverse=True)
    trimmed = items[:max(1, int(limit))]
    return {
        'ambulances': trimmed,
        'summary': {
            'total': len(items),
            'on_site': sum(1 for x in items if x['status'] == 'on_site'),
            'exited': sum(1 for x in items if x['status'] == 'exited'),
            'plated': sum(1 for x in items if x.get('plate')),
            'unplated': sum(1 for x in items if not x.get('plate')),
            'dispatched': sum(1 for x in items if x.get('last_dispatch')),
        }
    }

def build_alert_email_html(
    subject, title=None, summary=None, metadata=None, status_tag='on_site',
    has_plate_crop=False, has_vehicle_photo=False,
    header_subtitle='Ambulance & Emergency Gate Tracker',
    meta_heading='Ambulance Movement Details',
    evidence_heading='📷 Ambulance Visual Evidence',
    primary_photo_label='🚑 Ambulance Vehicle Snapshot',
    primary_photo_caption='Gate Camera Capture',
    active_badge_text='AMBULANCE ON PREMISES',
    inactive_badge_text='AMBULANCE EXITED',
    active_statuses=('on_site', 'incoming', 'arrival', 'active', 'overcrowded'),
    footer_app_label='Ambulance &amp; Vehicle Tracker.',
):
    """Build styled Medanta operational alert HTML compatible with 31040 inline CID attachments."""
    is_active = (str(status_tag or '').lower() in active_statuses)
    badge_bg = '#fee2e2' if is_active else '#e0f2fe'
    badge_color = '#b91c1c' if is_active else '#0369a1'
    badge_border = '#fca5a5' if is_active else '#7dd3fc'
    badge_text = active_badge_text if is_active else inactive_badge_text
    accent_color = '#dc2626' if is_active else '#0284c7'

    safe_subject = html.escape(str(subject or 'Medanta Operations Alert'))
    safe_title = html.escape(str(title or '🏥 Operational Gate Advisory'))
    safe_subtitle = html.escape(str(header_subtitle))
    safe_meta_heading = html.escape(str(meta_heading))
    safe_evidence_heading = html.escape(str(evidence_heading))
    safe_primary_label = html.escape(str(primary_photo_label))
    safe_primary_caption = html.escape(str(primary_photo_caption))
    summary_html = ''
    if summary:
        summary_html = (
            f'<div style="margin-bottom:20px;padding:12px 16px;background-color:#f8fafc;'
            f'border-left:4px solid {accent_color};border-radius:4px;font-size:14px;color:#334155;line-height:1.5;">'
            f'{html.escape(str(summary))}</div>'
        )

    meta_rows = ''
    for k, v in (metadata or {}).items():
        if v is None or not str(v).strip():
            continue
        k_esc = html.escape(str(k))
        v_str = str(v)
        v_esc = html.escape(v_str)
        v_low = v_str.lower()
        if any(w in v_low for w in ('on premises', 'still on premises', 'emergency', 'urgent', 'priority', 'overcrowded', 'active', 'exceeded')):
            val_style = 'color:#b91c1c;font-weight:700;background-color:#fee2e2;padding:2px 6px;border-radius:4px;display:inline-block;'
        elif any(w in v_low for w in ('exited', 'departed', 'cleared', 'resolved')):
            val_style = 'color:#0369a1;font-weight:700;background-color:#e0f2fe;padding:2px 6px;border-radius:4px;display:inline-block;'
        else:
            val_style = 'color:#0f172a;font-weight:600;'
        meta_rows += (
            '<tr style="border-bottom:1px solid #f1f5f9;">'
            f'<td style="padding:9px 12px;font-size:13px;color:#64748b;font-weight:600;width:38%;vertical-align:top;">{k_esc}</td>'
            f'<td style="padding:9px 12px;font-size:13px;vertical-align:top;"><span style="{val_style}">{v_esc}</span></td>'
            '</tr>'
        )

    evidence_section = ''
    if has_plate_crop or has_vehicle_photo:
        cols = []
        if has_plate_crop:
            cols.append(
                '<td align="center" style="background-color:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:14px;vertical-align:top;">'
                '<div style="font-size:11px;font-weight:700;color:#475569;text-transform:uppercase;margin-bottom:8px;">🪪 License Plate Crop</div>'
                '<img src="cid:face_crop" alt="License Plate Crop" style="max-height:110px;max-width:100%;object-fit:contain;border-radius:6px;border:2px solid #cbd5e1;display:block;margin:0 auto;" />'
                '<div style="font-size:10px;color:#94a3b8;margin-top:6px;">ANPR Plate Read</div></td>'
            )
        if has_vehicle_photo:
            cols.append(
                '<td align="center" style="background-color:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:14px;vertical-align:top;">'
                f'<div style="font-size:11px;font-weight:700;color:#475569;text-transform:uppercase;margin-bottom:8px;">{safe_primary_label}</div>'
                f'<img src="cid:body_crop" alt="{safe_primary_label}" style="max-height:240px;max-width:100%;object-fit:contain;border-radius:6px;border:2px solid #cbd5e1;display:block;margin:0 auto;" />'
                f'<div style="font-size:10px;color:#94a3b8;margin-top:6px;">{safe_primary_caption}</div></td>'
            )
        evidence_section = (
            '<div style="margin-top:24px;padding-top:20px;border-top:1px solid #e2e8f0;">'
            '<div style="font-size:13px;font-weight:800;color:#1e293b;text-transform:uppercase;letter-spacing:0.5px;margin-bottom:14px;">'
            f'{safe_evidence_heading}</div>'
            f'<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="border-collapse:separate;border-spacing:10px 0;"><tr>{"".join(cols)}</tr></table>'
            '</div>'
        )

    return f'''<!DOCTYPE html>
<html lang="en">
<head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0"><title>{safe_subject}</title></head>
<body style="margin:0;padding:0;background-color:#f1f5f9;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;color:#0f172a;">
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="background-color:#f1f5f9;padding:24px 12px;">
<tr><td align="center">
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="max-width:620px;background-color:#ffffff;border-radius:12px;overflow:hidden;box-shadow:0 4px 6px -1px rgba(0,0,0,0.1);border:1px solid #e2e8f0;">
<tr><td style="background-color:#0f172a;padding:16px 24px;color:#ffffff;">
<table role="presentation" width="100%" cellpadding="0" cellspacing="0"><tr>
<td><div style="font-size:11px;text-transform:uppercase;letter-spacing:1.2px;color:#38bdf8;font-weight:700;">🏥 MEDANTA HOSPITAL OPERATIONS</div>
<div style="font-size:16px;font-weight:800;color:#ffffff;margin-top:2px;">{safe_subtitle}</div></td>
<td align="right" style="vertical-align:middle;"><span style="display:inline-block;padding:4px 10px;border-radius:9999px;font-size:10px;font-weight:800;background-color:{badge_bg};color:{badge_color};border:1px solid {badge_border};text-transform:uppercase;">{badge_text}</span></td>
</tr></table></td></tr>
<tr><td style="padding:24px 24px 20px 24px;">
<div style="font-size:18px;font-weight:800;color:#0f172a;margin-bottom:12px;">{safe_title}</div>
{summary_html}
<div style="border:1px solid #e2e8f0;border-radius:8px;overflow:hidden;margin-top:14px;">
<div style="background-color:#f8fafc;padding:8px 12px;font-size:11px;font-weight:700;color:#64748b;text-transform:uppercase;letter-spacing:0.5px;border-bottom:1px solid #e2e8f0;">{safe_meta_heading}</div>
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="border-collapse:collapse;">{meta_rows}</table>
</div>
{evidence_section}
</td></tr>
<tr><td style="background-color:#f8fafc;padding:16px 24px;border-top:1px solid #e2e8f0;text-align:center;">
<div style="font-size:11px;color:#64748b;line-height:1.4;">Dispatched via <strong>Medanta Hospital AI Ops Suite</strong> • {footer_app_label}</div>
<div style="font-size:10px;color:#94a3b8;margin-top:4px;">GoDezk AI Vision Fleet • Powered by AWS SES</div>
</td></tr></table></td></tr></table></body></html>'''


def build_ambulance_email_html(subject, title=None, summary=None, metadata=None, status_tag='on_site', has_plate_crop=False, has_vehicle_photo=False):
    """Build custom Medanta Ambulance Alert HTML compatible with 31040 inline CID attachments."""
    return build_alert_email_html(
        subject=subject,
        title=title or '🚑 Ambulance Gate Movement Advisory',
        summary=summary,
        metadata=metadata,
        status_tag=status_tag,
        has_plate_crop=has_plate_crop,
        has_vehicle_photo=has_vehicle_photo,
    )


def build_overcrowding_email_html(subject, title=None, summary=None, metadata=None, status_tag='active', has_vehicle_photo=False):
    """Build custom Medanta Vehicle Overcrowding Alert HTML compatible with 31040 inline CID attachments."""
    return build_alert_email_html(
        subject=subject,
        title=title or '🚨 Vehicle Overcrowding Advisory',
        summary=summary,
        metadata=metadata,
        status_tag=status_tag,
        has_plate_crop=False,
        has_vehicle_photo=has_vehicle_photo,
        header_subtitle='Overcrowding & Gate Traffic Monitor',
        meta_heading='Overcrowding Trigger Details',
        evidence_heading='📷 Overcrowding Visual Evidence',
        primary_photo_label='🚨 Overcrowding Camera Snapshot',
        primary_photo_caption='Annotated Peak Frame Capture',
        active_badge_text='OVERCROWDING ACTIVE',
        inactive_badge_text='OVERCROWDING CLEARED',
        footer_app_label='Vehicle Overcrowding &amp; Gate Monitor.',
    )

def _compute_long_stay_sessions(store, lookback_days=30, from_ts=None, to_ts=None):
    """Cluster sightings over up to 30+ days or custom window across every camera until Exit Gate departure."""
    now_ms = int(time.time() * 1000)
    days = min(30.0, max(0.04, float(lookback_days or 30.0)))
    has_custom = (from_ts is not None) or (to_ts is not None)
    if has_custom:
        since_ms = max(0, int(float(from_ts))) if from_ts is not None else (now_ms - int(days * 86400000))
        until_ms = min(now_ms, int(float(to_ts))) if to_ts is not None else now_ms
        if until_ms < since_ms:
            until_ms = since_ms
        sql = (
            'SELECT id,stream,plate,confidence,ts,has_photo,has_plate_photo,vehicle_type '
            'FROM sightings_meta WHERE ts>=? AND ts<=? ORDER BY ts LIMIT 200000'
        )
        sql_params = (since_ms, until_ms)
    else:
        since_ms = now_ms - int(days * 86400000)
        sql = (
            'SELECT id,stream,plate,confidence,ts,has_photo,has_plate_photo,vehicle_type '
            'FROM sightings_meta WHERE ts>=? ORDER BY ts LIMIT 200000'
        )
        sql_params = (since_ms,)
    devices = {d['stream']: d for d in store.devices()}

    def _is_exit_cam(dev):
        return str(dev.get('role') or '').lower() == 'exit'

    def _can_open_stay(dev):
        # Automatically track from entry gates AND internal/porch/basement cameras if entry was missed
        return not _is_exit_cam(dev)

    def _is_main_entry_cam(dev):
        return str(dev.get('role') or '').lower() == 'entry'

    conn, rlock = store._read_conn()
    with rlock:
        raw_rows = conn.execute(sql, sql_params).fetchall()

    def _row_to_dict(r):
        if not r:
            return None
        return {
            'id': r[0],
            'stream': r[1],
            'plate': r[2],
            'confidence': r[3],
            'ts': r[4],
            'photo_url': f'/sightings/{r[0]}/photo' if r[5] else None,
            'plate_url': f'/sightings/{r[0]}/plate' if r[6] else None,
            'vehicle_type': normalize_vehicle_type(r[7]) if (len(r) > 7 and r[7]) else 'car',
        }

    sessions = []
    exact_open = {}
    p5_open = collections.defaultdict(list)
    p3_open = collections.defaultdict(lambda: collections.deque(maxlen=24))
    s3_open = collections.defaultdict(lambda: collections.deque(maxlen=48))

    def _find_open_session(conf_key):
        s = exact_open.get(conf_key)
        if s is not None:
            return s
        if len(conf_key) < 7:
            return None
        cands = {}
        if len(conf_key) >= 9:
            for item in p5_open.get(conf_key[:5], ()):
                if item['status'] == 'on_site':
                    cands[item['_idx']] = item
        for item in s3_open.get(conf_key[-3:], ()):
            if item['status'] == 'on_site':
                cands[item['_idx']] = item
        for item in p3_open.get(conf_key[:3], ()):
            if item['status'] == 'on_site':
                cands[item['_idx']] = item
        for _, cand in sorted(cands.items(), key=lambda kv: kv[0], reverse=True):
            if any(_fast_confusable_1edit(ck, conf_key) for ck in cand['conf_keys']):
                return cand
        return None

    def _register_open(sess, conf_key):
        exact_open[conf_key] = sess
        if len(conf_key) >= 9:
            p5_open[conf_key[:5]].append(sess)
        if len(conf_key) >= 7:
            p3_open[conf_key[:3]].append(sess)
            s3_open[conf_key[-3:]].append(sess)

    def _close_open(sess, end_ts, new_status, exit_read=None, reason=''):
        sess['status'] = new_status
        sess['ended_at'] = end_ts
        sess['exit_read'] = exit_read
        sess['exit_reason'] = reason
        for ck in sess['conf_keys']:
            if exact_open.get(ck) is sess:
                exact_open.pop(ck, None)
            if len(ck) >= 9 and ck[:5] in p5_open:
                p5_open[ck[:5]] = [x for x in p5_open[ck[:5]] if x['status'] == 'on_site']

    for r in raw_rows:
        plate = str(r[2] or '').upper()
        if not plate:
            continue
        clean_p = _CLEAN_PLATE_RE.sub('', plate)
        conf_key = clean_p.translate(_VC_CONFUSABLE)
        ts = int(r[4])
        stream = r[1]
        dev = devices.get(stream, {})
        sess = _find_open_session(conf_key)

        if sess is not None:
            is_exit = _is_exit_cam(dev)
            if is_exit and (ts - sess['entry_ts']) >= 45000:
                sess['reads_meta'].append((r[2], r[3], normalize_vehicle_type(r[7]) if (len(r) > 7 and r[7]) else 'car'))
                sess['streams_seen'].add(stream)
                if stream not in sess['cam_order']:
                    sess['cam_order'].append(stream)
                sess['last_read'] = r
                sess['last_ts'] = ts
                sess['last_stream'] = stream
                _close_open(sess, ts, 'exited', exit_read=r, reason='Confirmed Exit Gate')
                continue
            # If plate re-appears at an outside Entry Gate >= 6h later without recorded exit, auto-close prior visit
            if (not is_exit) and _is_main_entry_cam(dev) and (ts - sess['entry_ts']) >= 6 * 3600000 and (ts - sess['last_ts']) >= 6 * 3600000:
                _close_open(sess, sess['last_ts'], 'auto_closed', exit_read=None, reason='Re-entered at Entry Gate (prior exit unseen)')
                sess = None

        if sess is None:
            if not _can_open_stay(dev):
                continue
            vt_init = normalize_vehicle_type(r[7]) if (len(r) > 7 and r[7]) else 'car'
            sess = {
                '_idx': len(sessions),
                'track_key': f"ls:{r[0]}",
                'entry_read': r,
                'entry_stream': stream,
                'entry_ts': ts,
                'last_read': r,
                'last_ts': ts,
                'last_stream': stream,
                'exit_read': None,
                'ended_at': None,
                'exit_reason': '',
                'status': 'on_site',
                'reads_meta': [(r[2], r[3], vt_init)],
                'cam_order': [stream],
                'streams_seen': {stream},
                'plates': {plate},
                'conf_keys': {conf_key},
            }
            sessions.append(sess)
            _register_open(sess, conf_key)
        else:
            vt_cur = normalize_vehicle_type(r[7]) if (len(r) > 7 and r[7]) else 'car'
            sess['reads_meta'].append((r[2], r[3], vt_cur))
            if stream not in sess['streams_seen']:
                sess['streams_seen'].add(stream)
                sess['cam_order'].append(stream)
            sess['last_read'] = r
            sess['last_ts'] = ts
            sess['last_stream'] = stream
            sess['plates'].add(plate)
            if conf_key not in sess['conf_keys']:
                sess['conf_keys'].add(conf_key)
                _register_open(sess, conf_key)

    compact = []
    for sess in sessions:
        pseudo_reads = [{'plate': rm[0], 'confidence': rm[1], 'vehicle_type': rm[2]} for rm in sess['reads_meta']]
        plate = _pick_journey_plate(pseudo_reads)
        vtype = _pick_journey_vtype(pseudo_reads)
        compact.append({
            'track_key': sess['track_key'],
            'entry_read': _row_to_dict(sess['entry_read']),
            'exit_read': _row_to_dict(sess['exit_read']),
            'last_read': _row_to_dict(sess['last_read']),
            'entry_stream': sess['entry_stream'],
            'entry_ts': sess['entry_ts'],
            'last_stream': sess['last_stream'],
            'last_ts': sess['last_ts'],
            'ended_at': sess['ended_at'],
            'exit_reason': sess['exit_reason'],
            'status': sess['status'],
            'plate': plate,
            'vehicle_type': vtype,
            'plates': tuple(sess['plates']),
            'reads_count': len(sess['reads_meta']),
            'cam_order': tuple(sess['cam_order']),
        })
    return compact

def build_long_stay_vehicles(store, lookback_days=30, min_minutes=None, scope='all', status_filter='all',
                             vtype_filter='all', plate_filter=None, search_q=None, limit=500, offset=0,
                             fresh=False, sort_by='dwell', from_ts=None, to_ts=None):
    """Build multi-hour & multi-day (up to 30+ days or custom window) long-stay list automatically across every camera."""
    now_ms = int(time.time() * 1000)
    days = min(30.0, max(0.04, float(lookback_days or 30.0)))
    has_custom = (from_ts is not None) or (to_ts is not None)
    if has_custom:
        since_ms = max(0, int(float(from_ts))) if from_ts is not None else (now_ms - int(days * 86400000))
        until_ms = min(now_ms, int(float(to_ts))) if to_ts is not None else now_ms
        if until_ms < since_ms:
            until_ms = since_ms
        ref_end_ms = until_ms
        cache_key = ('long_stay_custom', since_ms // 60000, until_ms // 60000)
        compute_fn = lambda: _compute_long_stay_sessions(store, days, from_ts=since_ms, to_ts=until_ms)
    else:
        since_ms = now_ms - int(days * 86400000)
        ref_end_ms = now_ms
        cache_key = ('long_stay_base', round(days, 2))
        compute_fn = lambda: _compute_long_stay_sessions(store, days)
    rules = store.rules()
    devices = {d['stream']: d for d in store.devices()}
    resolved_map = store.resolved_long_stay_keys(since_ms=since_ms)
    base_sessions = store._cached_fetch(
        cache_key,
        ('meta', 'sightings'),
        compute_fn,
        max_age_on_clean=30.0,
        min_fresh_on_dirty=20.0,
        swr_max_age=45.0,
        force_refresh=fresh,
    )

    global_limit_min = int(rules.get('long_stay_campus_min', 2880))
    custom_min = int(min_minutes) if min_minutes not in (None, '', 'cam') else None
    effective_limit_min = custom_min if custom_min is not None else global_limit_min
    norm_filter = _CLEAN_PLATE_RE.sub('', plate_filter.strip().upper()) if plate_filter else None
    conf_filter = norm_filter.translate(_VC_CONFUSABLE) if norm_filter else None
    norm_vt = normalize_vehicle_type(vtype_filter) if (vtype_filter and vtype_filter != 'all') else None
    q_raw = str(search_q or '').strip()
    q_lower = q_raw.lower()
    q_norm = _CLEAN_PLATE_RE.sub('', q_raw.upper()) if q_raw else ''
    q_conf = q_norm.translate(_VC_CONFUSABLE) if q_norm else ''

    sum_total = 0
    sum_on_site = 0
    sum_over_2_days = 0
    sum_exited = 0
    sum_resolved = 0

    out = []
    for sess in base_sessions:
        st_cur = sess['status']
        end_ts = sess['ended_at'] if sess['ended_at'] is not None else ref_end_ms
        exit_reason = sess['exit_reason']
        if sess['track_key'] in resolved_map and st_cur == 'on_site':
            st_cur = 'resolved'
            end_ts = resolved_map[sess['track_key']] or sess['last_ts']
            exit_reason = 'Marked Resolved by Operator'
        stay_ms = max(0, end_ts - sess['entry_ts'])
        stay_min = round(stay_ms / 60000.0, 1)
        if stay_min < effective_limit_min:
            continue
        plate = sess['plate']
        vtype = sess['vehicle_type']
        if norm_filter and not _matches_plate_filter(sess['plates'], plate, norm_filter, conf_filter):
            continue
        if norm_vt and normalize_vehicle_type(vtype) != norm_vt:
            continue
        if status_filter == 'on_site' and st_cur != 'on_site':
            continue
        if status_filter == 'exited' and st_cur not in ('exited', 'auto_closed', 'resolved'):
            continue

        is_over_2d = stay_ms >= 2 * 86400000
        sum_total += 1
        if st_cur == 'on_site':
            sum_on_site += 1
        if is_over_2d:
            sum_over_2_days += 1
        if st_cur == 'exited':
            sum_exited += 1
        if st_cur in ('resolved', 'auto_closed'):
            sum_resolved += 1

        entry_r = sess['entry_read'] or {}
        exit_r = sess['exit_read'] or {}
        last_r = sess['last_read'] or {}
        entry_dev = devices.get(sess['entry_stream'], {})
        last_dev = devices.get(sess['last_stream'], {})
        exit_dev = devices.get(exit_r.get('stream', ''), {}) if exit_r else {}
        entry_cam_name = entry_dev.get('name', sess['entry_stream'])
        last_cam_name = last_dev.get('name', sess['last_stream'])
        exit_cam_name = exit_dev.get('name') if exit_r else None

        if q_lower:
            cam_blob = f"{entry_cam_name} {last_cam_name} {exit_cam_name or ''} {sess['entry_stream']} {sess['last_stream']}".lower()
            plate_hit = (q_norm and _matches_plate_filter(sess['plates'], plate, q_norm, q_conf)) or (q_lower in str(plate or '').lower())
            if not (plate_hit or q_lower in cam_blob):
                continue

        cams = [devices.get(st, {}).get('name', st) for st in sess['cam_order']]
        out.append({
            'id': sess['track_key'],
            'track_key': sess['track_key'],
            'plate': plate,
            'vehicle_type': vtype,
            'status': st_cur,
            'exit_confirmed': st_cur == 'exited',
            'exit_reason': exit_reason or ('Still on premises (no exit gate seen)' if st_cur == 'on_site' else ''),
            'entry_stream': sess['entry_stream'],
            'entry_camera': entry_cam_name,
            'entry_at': sess['entry_ts'],
            'last_stream': sess['last_stream'],
            'last_camera': last_cam_name,
            'last_at': sess['last_ts'],
            'exit_camera': exit_cam_name,
            'exit_at': exit_r.get('ts') if exit_r else None,
            'dwell_ms': stay_ms,
            'dwell_min': stay_min,
            'dwell_text': format_duration_human(stay_ms),
            'limit_min': effective_limit_min,
            'over_2_days': is_over_2d,
            'reads': sess['reads_count'],
            'cameras_path': cams,
            'photo_url': exit_r.get('photo_url') or last_r.get('photo_url') or entry_r.get('photo_url'),
            'entry_photo_url': entry_r.get('photo_url'),
            'plate_url': entry_r.get('plate_url') or exit_r.get('plate_url') or last_r.get('plate_url'),
            'entry_sighting_id': entry_r.get('id'),
            'breach_at': int(sess['entry_ts'] + effective_limit_min * 60000),
        })
    if sort_by == 'recent_breach':
        out.sort(key=lambda x: (0 if x['status'] == 'on_site' else 1, -x['breach_at'], -x['last_at']))
    else:
        out.sort(key=lambda x: (0 if x['status'] == 'on_site' else 1, -x['dwell_ms']))
    eff_limit = max(1, min(20000, int(limit or 500)))
    eff_offset = max(0, int(offset or 0))
    total_filtered = len(out)
    page_items = out[eff_offset:eff_offset + eff_limit]
    return {
        'items': page_items,
        'summary': {
            'total': sum_total,
            'filtered_total': total_filtered,
            'on_site': sum_on_site,
            'over_2_days': sum_over_2_days,
            'exited': sum_exited,
            'resolved': sum_resolved,
            'limit_min_default': global_limit_min,
            'auto_all_cameras': True,
        },
        'pagination': {
            'offset': eff_offset,
            'limit': eff_limit,
            'page': (eff_offset // eff_limit) + 1,
            'total': total_filtered,
            'total_pages': max(1, (total_filtered + eff_limit - 1) // eff_limit),
            'returned': len(page_items),
        },
    }

def build_violation_email_html(subject, alert_type, title, summary, metadata=None, has_plate_crop=False, has_vehicle_photo=False):
    """Build custom HTML advisory email for Zone, Standing, Long-Stay, or Overspeed violations via 31040 SES relay."""
    atype = str(alert_type or 'standing').lower()
    if atype == 'zone_violation':
        badge_bg, badge_color, badge_border, badge_text, accent = '#fef2f2', '#b91c1c', '#fca5a5', 'RESERVED ZONE VIOLATION', '#dc2626'
    elif atype == 'overspeed':
        badge_bg, badge_color, badge_border, badge_text, accent = '#fee2e2', '#b91c1c', '#fca5a5', 'OVERSPEED ALERT', '#dc2626'
    elif atype == 'watchlist_blocked':
        badge_bg, badge_color, badge_border, badge_text, accent = '#fef2f2', '#b91c1c', '#fca5a5', 'BLOCKED / BANNED VEHICLE', '#dc2626'
    elif atype == 'watchlist_notify':
        badge_bg, badge_color, badge_border, badge_text, accent = '#ecfdf5', '#047857', '#6ee7b7', 'VIP / PRIORITY ARRIVAL', '#059669'
    elif atype == 'long_stay':
        badge_bg, badge_color, badge_border, badge_accent = '#fef3c7', '#b45309', '#fcd34d', '#d97706'
        badge_text, accent = 'LONG-STAY VEHICLE', badge_accent
    else:
        badge_bg, badge_color, badge_border, badge_text, accent = '#ffedd5', '#c2410c', '#fdba74', 'STANDING VEHICLE ALERT', '#ea580c'
    safe_sub = html.escape(str(subject or 'Medanta Traffic & Parking Alert'))
    safe_title = html.escape(str(title or 'Medanta Vehicle Operations Alert'))
    sum_html = (
        f'<div style="margin-bottom:18px;padding:12px 16px;background:#f8fafc;border-left:4px solid {accent};border-radius:4px;font-size:14px;color:#334155;">'
        f'{html.escape(str(summary or ""))}</div>'
    ) if summary else ''
    rows = ''
    for k, v in (metadata or {}).items():
        if v is None or not str(v).strip():
            continue
        rows += (
            f'<tr style="border-bottom:1px solid #f1f5f9;"><td style="padding:8px 12px;font-size:13px;color:#64748b;font-weight:600;width:38%;">{html.escape(str(k))}</td>'
            f'<td style="padding:8px 12px;font-size:13px;color:#0f172a;font-weight:700;">{html.escape(str(v))}</td></tr>'
        )
    ev_cols = []
    if has_plate_crop:
        ev_cols.append('<td align="center" style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:12px;"><div style="font-size:11px;font-weight:700;color:#475569;margin-bottom:6px;">Plate Crop</div><img src="cid:face_crop" style="max-height:110px;max-width:100%;object-fit:contain;border-radius:6px;" /></td>')
    if has_vehicle_photo:
        ev_cols.append('<td align="center" style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:12px;"><div style="font-size:11px;font-weight:700;color:#475569;margin-bottom:6px;">Vehicle Snapshot</div><img src="cid:body_crop" style="max-height:200px;max-width:100%;object-fit:contain;border-radius:6px;" /></td>')
    ev_html = f'<table role="presentation" width="100%" style="margin-top:16px;border-collapse:separate;border-spacing:10px 0;"><tr>{"".join(ev_cols)}</tr></table>' if ev_cols else ''
    return f'''<!DOCTYPE html><html><head><meta charset="UTF-8"><title>{safe_sub}</title></head>
<body style="margin:0;padding:20px;background:#f1f5f9;font-family:Inter,Arial,sans-serif;color:#0f172a;">
<div style="max-width:620px;margin:0 auto;background:#fff;border-radius:12px;overflow:hidden;border:1px solid #e2e8f0;">
<div style="background:#0f172a;padding:16px 22px;color:#fff;display:flex;justify-content:space-between;align-items:center;">
<div><div style="font-size:11px;color:#38bdf8;font-weight:700;letter-spacing:1px;">MEDANTA VEHICLE OPERATIONS</div><div style="font-size:16px;font-weight:800;margin-top:2px;">Security &amp; Traffic Compliance</div></div>
<span style="padding:4px 10px;border-radius:999px;font-size:10px;font-weight:800;background:{badge_bg};color:{badge_color};border:1px solid {badge_border};">{badge_text}</span>
</div>
<div style="padding:20px 22px;"><div style="font-size:17px;font-weight:800;margin-bottom:10px;">{safe_title}</div>{sum_html}
<table role="presentation" width="100%" style="border-collapse:collapse;border:1px solid #e2e8f0;border-radius:8px;">{rows}</table>{ev_html}</div>
<div style="background:#f8fafc;padding:12px 20px;border-top:1px solid #e2e8f0;text-align:center;font-size:11px;color:#64748b;">Medanta Hospital AI Ops Suite • Automated Alert</div>
</div></body></html>'''

def build_violation_email_content(alert_row, dev_cfg=None, note=''):
    """Build standardized subject, title, summary, and metadata dict for all violation alert types."""
    atype = str(alert_row.get('alert_type') or 'standing').lower()
    cam_name = alert_row.get('camera_name') or (dev_cfg or {}).get('name') or alert_row.get('stream') or 'Unknown Camera'
    plate_lbl = alert_row.get('plate') or 'UNPLATED VEHICLE'
    vtype_lbl = str(alert_row.get('vehicle_type') or 'car').upper()
    det = alert_row.get('details') if isinstance(alert_row.get('details'), dict) else {}
    if atype == 'zone_violation':
        zname = str(det.get('zone_name') or 'Reserved Zone')
        allowed_list = [str(x).upper() for x in (det.get('allowed_types') or []) if x]
        allowed_str = ', '.join(allowed_list) if allowed_list else 'AUTHORIZED ONLY'
        el_sec = float(det.get('elapsed_sec') if det.get('elapsed_sec') is not None else (float(alert_row.get('measured_val') or 0) * 60.0))
        dur_txt = format_duration_human(int(el_sec * 1000))
        subj = f"Medanta Zone Alert — {vtype_lbl} parked in {zname} ({allowed_str} Only)"
        title = f"🚧 Unauthorized {vtype_lbl} Parked in {zname}"
        summary = (
            f"A {vtype_lbl} ({plate_lbl}) parked inside reserved zone '{zname}' ({allowed_str} only) "
            f"on camera {cam_name} for {dur_txt}."
        )
        meta = {
            'Zone Name': zname,
            'Allowed Vehicle(s)': f"{allowed_str} ONLY",
            'Parked Vehicle Type': vtype_lbl,
            'License Plate': plate_lbl,
            'Camera': cam_name,
            'Parked Duration': dur_txt,
            'Zone Grace (sec)': f"{int(det.get('grace_sec') or alert_row.get('limit_val') or 15)}s",
            'Started (IST)': to_ist_strftime((alert_row.get('started_at') or time.time() * 1000) / 1000),
        }
    elif atype == 'overspeed':
        subj = f"Medanta Overspeed Alert — {plate_lbl} ({alert_row.get('measured_val', 0):.1f} km/h)"
        title = f"🚨 Overspeed Detected: {plate_lbl}"
        summary = f"Vehicle exceeded configured limit ({alert_row.get('limit_val', 0):.0f} km/h) at {cam_name}."
        meta = {
            'License Plate': plate_lbl,
            'Vehicle Type': vtype_lbl,
            'Camera': cam_name,
            'Measured Speed': f"{alert_row.get('measured_val', 0):.1f} km/h",
            'Configured Limit': f"{alert_row.get('limit_val', 0):.0f} km/h",
            'Time (IST)': to_ist_strftime((alert_row.get('triggered_at') or time.time() * 1000) / 1000),
        }
    elif atype in ('watchlist_blocked', 'watchlist_notify'):
        is_blk = (atype == 'watchlist_blocked')
        person = str(det.get('person_name') or '').strip()
        reason = str(det.get('reason') or '').strip()
        scope_lbl = 'Entry Gates Only' if str(det.get('camera_scope') or '').lower() == 'entry' else 'All Cameras'
        if is_blk:
            subj = f"🚫 Medanta Security Alert — Blocked Vehicle {plate_lbl} Detected ({cam_name})"
            title = f"🚫 Blocked / Banned Vehicle Detected: {plate_lbl}"
            summary = f"Flagged blocked vehicle {plate_lbl}{f' ({person})' if person else ''} was detected on {cam_name}.{f' Reason: {reason}' if reason else ''}"
        else:
            subj = f"⭐ Medanta VIP / Priority Arrival — {plate_lbl}{f' ({person})' if person else ''} at {cam_name}"
            title = f"⭐ VIP / Priority Vehicle Detected: {plate_lbl}"
            summary = f"Watchlist notify vehicle {plate_lbl}{f' ({person})' if person else ''} was detected on {cam_name}.{f' Note: {reason}' if reason else ''}"
        meta = {
            'Category': 'Blocked / Banned Vehicle' if is_blk else 'VIP / Priority Notify',
            'License Plate': plate_lbl,
            'Person / Label': person or '—',
            'Reason / Note': reason or '—',
            'Camera': cam_name,
            'Vehicle Type': vtype_lbl,
            'Trigger Scope': scope_lbl,
            'Detected (IST)': to_ist_strftime((alert_row.get('triggered_at') or time.time() * 1000) / 1000),
        }
    elif atype == 'long_stay':
        dur_txt = format_duration_human((alert_row.get('measured_val') or 0) * 60000)
        subj = f"Medanta Long-Stay Alert — {plate_lbl} ({dur_txt})"
        title = f"🕒 Campus Long-Stay Alert: {plate_lbl}"
        summary = f"Vehicle exceeded configured campus stay limit ({int(alert_row.get('limit_val') or 0)} min)."
        meta = {
            'License Plate': plate_lbl,
            'Entry Camera': cam_name,
            'Total Stay': dur_txt,
            'Threshold': f"{int(alert_row.get('limit_val') or 0)} min",
            'Time (IST)': to_ist_strftime((alert_row.get('updated_at') or time.time() * 1000) / 1000),
        }
    else:
        dur_txt = format_duration_human((alert_row.get('measured_val') or 0) * 60000)
        subj = f"Medanta Standing Vehicle Alert — {cam_name} ({dur_txt})"
        title = f"⏸️ Vehicle Standing Too Long: {plate_lbl}"
        summary = f"Vehicle remained stationary in {cam_name} beyond configured {int(alert_row.get('limit_val') or 0)} min limit."
        meta = {
            'License Plate': plate_lbl,
            'Vehicle Type': vtype_lbl,
            'Camera': cam_name,
            'Standing Duration': dur_txt,
            'Configured Limit': f"{int(alert_row.get('limit_val') or 0)} min",
            'Started (IST)': to_ist_strftime((alert_row.get('started_at') or time.time() * 1000) / 1000),
        }
    if note:
        meta['Dispatcher Note'] = str(note).strip()
    return subj, title, summary, meta

def _parse_email_list(raw):
    """Normalize comma-separated string or sequence into stripped valid email addresses."""
    if not raw:
        return []
    items = raw.split(',') if isinstance(raw, str) else raw
    out = []
    for item in items:
        s = str(item or '').strip()
        if s and '@' in s and s not in out:
            out.append(s)
    return out

def relay_email_dispatch(payload):
    """Send email dispatch JSON payload to centralized 31040 AWS SES microservice."""
    raw_body = json.dumps(payload).encode('utf-8')
    last_net_err = None
    urls = [u.strip() for u in os.environ.get('EMAIL_DISPATCH_URL', '').split(',') if u.strip()] or EMAIL_DISPATCH_URLS
    for url in urls:
        req = urllib.request.Request(url, data=raw_body, headers={'Content-Type': 'application/json'}, method='POST')
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read().decode('utf-8'))
        except urllib.error.HTTPError as http_err:
            err_body = http_err.read().decode('utf-8', errors='replace')
            try:
                detail = json.loads(err_body).get('detail', err_body)
            except Exception:
                detail = err_body or str(http_err)
            raise RuntimeError(f'Email service error ({http_err.code}): {detail}')
        except (urllib.error.URLError, OSError, TimeoutError) as net_err:
            last_net_err = net_err
            continue
    raise RuntimeError(f'Could not reach Email Dispatch service on port 31040: {last_net_err}')
def http_json(url, body=None, key=KEY, timeout=15):
    request = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                     headers={'X-Local-Vision-Key': key, 'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())
class Engine:
    """Continuous multi-stream ANPR collector + async inference & DB writer pipeline."""
    def __init__(self, store):
        self.store = store
        self.detector = None
        self.detector_lock = threading.Lock()
        self.model_lock = threading.Lock()
        self.lock = threading.Condition()
        self.workers = {}  # stream -> {latest, jpeg, sequence, seen, pending, noise, last_out, meta, gen, running}
        self.generation = 0
        self.obj_cursors = {}
        self.stats = {'scans': 0, 'sightings': 0, 'passages': 0, 'error': None}
        self.detector_error = None
        self._email_cooldowns = {}
        self._email_lock = threading.Lock()
        self._watchlist_cooldowns = {}
        self._watchlist_lock = threading.Lock()
        self._db_queue = queue.Queue(maxsize=256)
        self._vc_alias = {}
        self._infer_sched_lock = threading.Lock()
        self._in_flight_streams = set()
        self._last_infer_frame = {}
        self._last_infer_time = {}
        threading.Thread(target=self._db_writer_loop, daemon=True).start()
        infer_workers = min(3, max(2, int(os.environ.get('ANPR_INFER_WORKERS', 2))))
        for w_idx in range(infer_workers):
            threading.Thread(target=self.infer_loop, args=(w_idx,), daemon=True).start()
        threading.Thread(target=self.objects_loop, daemon=True).start()
        threading.Thread(target=self.alerts_sync_loop, daemon=True).start()
    def ensure_detector(self):
        if self.detector is None and self.detector_error is None:
            with self.detector_lock:
                if self.detector is None and self.detector_error is None:
                    try:
                        self.detector = Detector()
                    except Exception as error:
                        self.detector_error = str(error)[:200]
        return self.detector
    def flush_db_queue(self, timeout=5.0):
        """Block up to timeout seconds until queued async crop/SQLite jobs finish (for tests & shutdown)."""
        q = getattr(self, '_db_queue', None)
        if q is None:
            return True
        deadline = time.monotonic() + max(0.05, float(timeout))
        with q.all_tasks_done:
            while q.unfinished_tasks > 0:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                q.all_tasks_done.wait(timeout=min(0.1, rem))
        return True
    @staticmethod
    def _draw_crowd_banner(hud_frame, crowd_alert):
        """Overlay red overcrowding alert banner onto a frame copy."""
        if not crowd_alert:
            return hud_frame
        fh, fw = hud_frame.shape[:2]
        cnt = int(crowd_alert.get('count', 0))
        lim = int(crowd_alert.get('threshold', 0))
        banner_h = max(36, int(fh * 0.065))
        cv2.rectangle(hud_frame, (0, 0), (fw, banner_h), (28, 32, 220), -1)
        msg = f"OVERCROWDING ALERT: {cnt} VEHICLES DETECTED (LIMIT > {lim})"
        f_scale = max(0.55, round(fw / 1600.0, 2))
        cv2.putText(hud_frame, msg, (14, int(banner_h * 0.70)), cv2.FONT_HERSHEY_DUPLEX, f_scale, (255, 255, 255), 2, cv2.LINE_AA)
        return hud_frame

    @staticmethod
    def _encode_crowd_snapshot(frame, active_v, active_d, crowd_alert):
        """Render annotated overcrowding frame and encode as compact JPEG bytes."""
        if frame is None or frame.size == 0:
            return None
        hud_frame = frame.copy()
        for v in active_v:
            vx1, vy1, vx2, vy2 = v['bbox']
            cv2.rectangle(hud_frame, (vx1, vy1), (vx2, vy2), (240, 160, 40), 2)
            cv2.putText(hud_frame, f"{v['name']} {int(v['score']*100)}%", (vx1, max(18, vy1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 160, 40), 2, cv2.LINE_AA)
        for det in active_d:
            x, y, w_d, h_d = det['bbox']
            cv2.polylines(hud_frame, [det['quad'].astype(np.int32)], True, (60, 220, 120), 2)
            cv2.putText(hud_frame, det['plate'], (x, max(15, y - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 220, 120), 2, cv2.LINE_AA)
        Engine._draw_crowd_banner(hud_frame, crowd_alert)
        if hud_frame.shape[1] > 1280:
            hud_frame = cv2.resize(hud_frame, (1280, int(hud_frame.shape[0] * 1280 / hud_frame.shape[1])), interpolation=cv2.INTER_LINEAR)
        ok, buf = cv2.imencode('.jpg', hud_frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        return buf.tobytes() if ok else None

    def worker(self, stream):
        with self.lock:
            if stream not in self.workers:
                self.workers[stream] = {
                    'gen': self.generation,
                    'running': True,
                    'latest': None, 'jpeg': None, 'raw_jpeg': None, 'sequence': 0, 'seen': {}, 'pending': {}, 'noise': {},
                    'tracks': {}, 'retired_tracks': {}, 'stationary_slots': {}, 'reserved_slots': {}, 'next_track_id': 1,
                    'active_boxes': ([], []), 'scan_seq': 0,
                    'crowd_alert': None,
                    'stream_cond': threading.Condition(),
                    'viewers': 0,
                    'hud_viewers': 0,
                    'raw_viewers': 0,
                    'last_view_mono': 0.0,
                    'last_hud_view_mono': 0.0,
                    'last_raw_view_mono': 0.0,
                    'live_counts': {
                        'in_frame': Store._empty_vtype_bucket(),
                        'session': Store._empty_vtype_bucket(),
                        'updated_at': None
                    },
                    'crowd_state': {
                        'active': False, 'over_hits': 0, 'under_hits': 0,
                        'over_start_mono': None, 'started_ms': 0, 'last_db_sync_ms': 0,
                        'event_id': None, 'peak_count': 0, 'last_count': 0,
                    },
                    'last_out': 0,
                    'meta': {
                        'fps': 0, 'scan_ms': 0, 'plates': 0,
                        'vehicles_in_frame': 0, 'crowd_detection': False,
                        'crowd_active': False, 'crowd_threshold': 5, 'error': None
                    }
                }
                threading.Thread(target=self.capture, args=(stream, self.generation), daemon=True).start()
            return self.workers[stream]
    def _finalize_worker_crowd(self, w):
        st = (w or {}).get('crowd_state') or {}
        if st.get('active') and st.get('event_id'):
            try:
                now_ms = int(time.time() * 1000)
                dur_s = max(0.0, (now_ms - st.get('started_ms', now_ms)) / 1000.0)
                self.store.update_overcrowding_event(
                    st['event_id'], status='resolved', resolved_ts=now_ms, duration_sec=dur_s
                )
            except Exception:
                pass
            st['active'] = False
            st['event_id'] = None
    def clear_worker_crowd_state(self, stream=None):
        """Reset active overcrowding state & HUD alert on target worker(s) after manual clear."""
        now_m = time.monotonic()
        with self.lock:
            targets = [self.workers.get(stream)] if stream else list(self.workers.values())
            for w in targets:
                if not w:
                    continue
                st = w.get('crowd_state')
                prev_cnt = 0
                if isinstance(st, dict):
                    prev_cnt = max(int(st.get('peak_count', 0)), int(st.get('last_count', 0)))
                    st.update(
                        active=False, over_hits=0, under_hits=0,
                        over_start_mono=None, started_ms=0, last_db_sync_ms=0,
                        event_id=None, peak_count=0, last_count=0,
                        manual_clear_mono=now_m if prev_cnt > 0 else 0.0,
                        manual_clear_peak=prev_cnt,
                    )
                w['crowd_alert'] = None
                meta = w.get('meta')
                if isinstance(meta, dict):
                    meta['crowd_active'] = False
    def drop(self, stream):
        w = None
        with self.lock:
            w = self.workers.pop(stream, None)
            if w:
                w['running'] = False
            self.lock.notify_all()
        if w and w.get('stream_cond'):
            with w['stream_cond']:
                w['stream_cond'].notify_all()
        if w:
            self._finalize_worker_crowd(w)
    def sync(self):
        """Ensure a capture worker per enabled device (live view even if ANPR paused); stop removed ones."""
        wanted = {d['stream'] for d in self.store.devices() if d.get('enabled', True)}
        for stream in wanted:
            self.worker(stream)
        stopped = []
        with self.lock:
            for stream in list(self.workers):
                if stream not in wanted:
                    w = self.workers.pop(stream, None)
                    if w:
                        w['running'] = False
                        stopped.append(w)
            self.lock.notify_all()
        for w in stopped:
            if w.get('stream_cond'):
                with w['stream_cond']:
                    w['stream_cond'].notify_all()
            self._finalize_worker_crowd(w)
    def capture(self, stream, my_gen):
        fps_history = collections.deque(maxlen=30)
        open_fail_streak = 0
        while True:
            with self.lock:
                w = self.workers.get(stream)
                if not w or w.get('gen') != my_gen or not w.get('running', True):
                    return
            dev = next((d for d in self.store.devices() if d['stream'] == stream), None)
            if CURRENT_FEED_MODE == 'demo':
                source = DEMO_VEHICLE_RECORDINGS.get(stream, str(RECORDINGS_DIR / "mgptz"))
            else:
                source = (dev.get('url') if dev and dev.get('url') else f'{RTSP_BASE}/{stream}')

            playlist = get_playlist(source)
            playlist_idx = 0
            current_source = playlist[playlist_idx] if playlist else source
            is_file = (playlist and len(playlist) > 0 and os.path.isfile(playlist[0])) or os.path.isfile(current_source)

            os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'rtsp_transport;tcp|fflags;nobuffer+discardcorrupt|flags;low_delay|max_delay;500000'
            cap = cv2.VideoCapture(current_source, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
            if not cap.isOpened():
                open_fail_streak = min(4, open_fail_streak + 1)
                retry_delay = 15 * open_fail_streak
                w_err = None
                with self.lock:
                    if stream in self.workers and self.workers[stream].get('gen') == my_gen:
                        w_err = self.workers[stream]
                        w_err['jpeg'] = None
                        w_err['raw_jpeg'] = None
                        w_err['meta']['fps'] = 0
                        w_err['meta']['error'] = f'Camera connection unavailable; auto-retry in {retry_delay}s'
                if w_err and w_err.get('stream_cond'):
                    with w_err['stream_cond']:
                        w_err['stream_cond'].notify_all()
                cap.release()
                time.sleep(retry_delay)
                continue
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass

            consecutive_fails = 0
            raw_vfps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            video_fps = raw_vfps if 1.0 <= raw_vfps <= 120.0 else 25.0
            frame_delay = 1.0 / max(10.0, min(30.0, video_fps)) if is_file else 0.0
            nom_dt = 1.0 / max(5.0, min(30.0, video_fps))
            last_enc_mono = 0.0

            # Speed optical-flow state owned exclusively by this capture thread (no model_lock overhead)
            speed_cfg_ver = -1
            speed_enabled = False
            speed_limit_kmh = 20.0
            speed_buffer_kmh = 2.0
            speed_email_to = ''
            speed_calib_str = ''
            speed_calib_obj = None
            speed_H = None
            speed_poly = None
            speed_shape = None
            prev_gray = None
            prev_gray_ts = 0.0
            last_scan_seq_seen = -1
            speed_tracks = {}
            standing_zone_poly = None
            standing_enabled = False
            reserved_zones_list = []
            master_zone_enabled = False
            master_zone_pts = None
            master_poly = None
            anpr_enabled = True

            while True:
                t_frame_start = time.monotonic()
                with self.lock:
                    w = self.workers.get(stream)
                    if not w or w.get('gen') != my_gen or not w.get('running', True):
                        cap.release()
                        return

                if is_file:
                    ok, frame = cap.read()
                else:
                    ok = cap.grab()
                    if ok:
                        for _ in range(4):
                            tg0 = time.monotonic()
                            if not cap.grab():
                                break
                            if (time.monotonic() - tg0) >= 0.004:
                                break
                        ok, frame = cap.retrieve()
                    else:
                        frame = None

                if not ok or frame is None:
                    if is_file and playlist:
                        playlist_idx = (playlist_idx + 1) % len(playlist)
                        current_source = playlist[playlist_idx]
                        cap.release()
                        cap = cv2.VideoCapture(current_source, cv2.CAP_FFMPEG)
                        prev_gray = None
                        speed_tracks.clear()
                        time.sleep(0.02)
                        continue
                    consecutive_fails += 1
                    if consecutive_fails > 10:
                        w_err = None
                        with self.lock:
                            if stream in self.workers and self.workers[stream].get('gen') == my_gen:
                                w_err = self.workers[stream]
                                w_err['jpeg'] = None
                                w_err['raw_jpeg'] = None
                                w_err['meta']['fps'] = 0
                                w_err['meta']['error'] = 'Camera connection unavailable; auto-retry in 15s'
                        if w_err and w_err.get('stream_cond'):
                            with w_err['stream_cond']:
                                w_err['stream_cond'].notify_all()
                        cap.release()
                        time.sleep(15)
                        break
                    time.sleep(0.05)
                    continue

                consecutive_fails = 0
                open_fail_streak = 0
                now = time.monotonic()

                # Refresh per-camera monitoring config whenever meta/rules bump
                cur_meta_ver = self.store._ver_snapshot('meta')[0]
                if cur_meta_ver != speed_cfg_ver:
                    speed_cfg_ver = cur_meta_ver
                    d_cfg = next((d for d in self.store.devices() if d['stream'] == stream), None) or {}
                    r_cfg = self.store.rules()
                    anpr_enabled = bool(d_cfg.get('anpr', True))
                    crowd_enabled_cap = bool(d_cfg.get('crowd_detection', False))
                    speed_enabled = bool(d_cfg.get('speed_enabled'))
                    speed_limit_kmh = float(d_cfg.get('speed_limit_kmh') or r_cfg.get('speed_limit_kmh', 20.0))
                    speed_buffer_kmh = float(r_cfg.get('speed_buffer_kmh', 2.0))
                    speed_email_to = str(d_cfg.get('speed_email_to') or '')
                    speed_calib_str = str(d_cfg.get('speed_calib') or '')
                    speed_calib_obj = (parse_speed_calib(speed_calib_str) or DEFAULT_SPEED_CALIB) if speed_enabled else None
                    standing_enabled = bool(d_cfg.get('standing_enabled'))
                    standing_zone_poly = parse_zone_polygon(d_cfg.get('standing_zone')) if standing_enabled else None
                    reserved_zones_list = [z for z in parse_reserved_zones(d_cfg.get('reserved_zones')) if z.get('enabled', True)]
                    master_zone_enabled = bool(d_cfg.get('master_zone_enabled', False))
                    master_zone_pts = parse_master_zone(d_cfg.get('master_zone')) if master_zone_enabled else None
                    has_vehicle_features = anpr_enabled or crowd_enabled_cap or speed_enabled or standing_enabled or bool(reserved_zones_list)
                    speed_H = None
                    speed_poly = None
                    master_poly = None
                    speed_shape = None
                    if not speed_enabled:
                        speed_tracks.clear()
                        prev_gray = None

                with self.lock:
                    w = self.workers.get(stream)
                    if not w or w.get('gen') != my_gen or not w.get('running', True):
                        cap.release()
                        return
                    w['latest'] = (frame, now)
                    w['meta']['error'] = None
                    active_v, active_d = w.get('active_boxes', ([], [])) if has_vehicle_features else ([], [])
                    crowd_alert = w.get('crowd_alert') if crowd_enabled_cap else None
                    cur_scan_seq = w.get('scan_seq', 0)
                    hud_viewers = int(w.get('hud_viewers', 0))
                    raw_viewers = int(w.get('raw_viewers', 0))
                    has_viewers = (hud_viewers + raw_viewers) > 0 or w.get('viewers', 0) > 0
                    need_hud = hud_viewers > 0 or ((now - w.get('last_hud_view_mono', 0.0)) < 8.0)
                    need_raw = raw_viewers > 0 or (w.get('raw_jpeg') is None) or ((now - w.get('last_raw_view_mono', 0.0)) < 8.0)
                    need_thumb = (w.get('jpeg') is None and w.get('raw_jpeg') is None) or ((now - w.get('last_view_mono', 0.0)) < 8.0)

                fps_history.append(now)
                cutoff = now - 1.0
                while fps_history and fps_history[0] < cutoff:
                    fps_history.popleft()
                measured_fps = round(len(fps_history) / max(now - fps_history[0], 0.001), 1) if len(fps_history) > 1 else (video_fps if is_file else 25.0)
                display_fps = min(max(measured_fps, 10.0), 30.0)
                w['meta']['fps'] = display_fps

                fh_f, fw_f = frame.shape[:2]
                if speed_enabled and speed_calib_obj and (speed_shape != (fh_f, fw_f) or speed_H is None):
                    speed_H, _ = self._build_speed_homography(speed_calib_obj, fw_f, fh_f)
                    speed_poly = None
                    speed_shape = (fh_f, fw_f)

                if speed_enabled and speed_H is not None and active_v:
                    prev_gray, prev_gray_ts, last_scan_seq_seen = self._step_capture_speed(
                        frame, now, active_v, cur_scan_seq, last_scan_seq_seen,
                        prev_gray, prev_gray_ts, nom_dt, is_file,
                        speed_H, speed_poly, speed_tracks, stream,
                        d_cfg.get('name', stream), speed_limit_kmh, speed_buffer_kmh,
                        speed_email_to=speed_email_to
                    )
                elif not speed_enabled:
                    prev_gray = None

                # Encode MJPEG at 15 FPS ONLY when actively viewed/thumbnail-requested, else 0.5 FPS background keep-fresh
                enc_interval = 0.064 if (has_viewers or need_thumb) else 2.0
                if (w.get('jpeg') is None and w.get('raw_jpeg') is None) or (now - last_enc_mono) >= enc_interval:
                    last_enc_mono = now
                    raw_bytes = None
                    hud_bytes = None

                    # 1. Encode clean raw frame (no frame.copy(), zero OpenCV HUD drawing) when HUD is OFF or camera is idle
                    if need_raw or not need_hud:
                        if frame.shape[1] > 680:
                            raw_stream_frame = cv2.resize(frame, (680, max(1, int(frame.shape[0] * 680 / frame.shape[1]))), interpolation=cv2.INTER_LINEAR)
                        else:
                            raw_stream_frame = frame
                        ok_raw, raw_enc = cv2.imencode('.jpg', raw_stream_frame, [cv2.IMWRITE_JPEG_QUALITY, 55])
                        if ok_raw:
                            raw_bytes = raw_enc.tobytes()

                    # 2. Only run full-frame copy + bbox/zone OpenCV HUD drawing when an active viewer requests HUD=ON
                    if need_hud:
                        has_overlay = bool(
                            (master_zone_enabled and master_zone_pts is not None)
                            or (standing_enabled and standing_zone_poly is not None)
                            or reserved_zones_list
                            or active_v
                            or active_d
                            or crowd_alert
                        )
                        if has_overlay:
                            hud_frame = frame.copy()
                            if master_zone_enabled and master_zone_pts is not None:
                                if master_poly is None or len(master_poly) != len(master_zone_pts):
                                    master_poly = np.array([[int(px * fw_f), int(py * fh_f)] for px, py in master_zone_pts], dtype=np.int32)
                                cv2.polylines(hud_frame, [master_poly], True, (235, 195, 20), 2, cv2.LINE_AA)
                                for mpt in master_poly:
                                    cv2.circle(hud_frame, (int(mpt[0]), int(mpt[1])), 4, (235, 195, 20), -1, cv2.LINE_AA)
                                cv2.putText(hud_frame, "MASTER ZONE", (int(master_poly[0][0]) + 6, max(18, int(master_poly[0][1]) - 6)),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 195, 20), 2, cv2.LINE_AA)
                            if standing_enabled and standing_zone_poly is not None:
                                st_poly = np.array([[int(px * fw_f), int(py * fh_f)] for px, py in standing_zone_poly], dtype=np.int32)
                                cv2.polylines(hud_frame, [st_poly], True, (245, 158, 11), 2, cv2.LINE_AA)
                                for spt in st_poly:
                                    cv2.circle(hud_frame, (int(spt[0]), int(spt[1])), 3, (245, 158, 11), -1, cv2.LINE_AA)
                            for rz in reserved_zones_list:
                                rz_geom = rz.get('points') or _rect_to_poly(rz['rect'])
                                rz_poly = np.array([[int(px * fw_f), int(py * fh_f)] for px, py in rz_geom], dtype=np.int32)
                                zx1, zy1, _, _ = rz['rect']
                                rx1, ry1 = int(zx1 * fw_f), int(zy1 * fh_f)
                                has_viol = any(
                                    any(rv.get('zone_id') == rz['id'] and rv.get('violating') for rv in (av.get('rz_violations') or ()))
                                    for av in active_v
                                )
                                rz_col = (48, 48, 235) if has_viol else (129, 185, 16)
                                cv2.polylines(hud_frame, [rz_poly], True, rz_col, 2, cv2.LINE_AA)
                                for rpt in rz_poly:
                                    cv2.circle(hud_frame, (int(rpt[0]), int(rpt[1])), 3, rz_col, -1, cv2.LINE_AA)
                                rz_lbl = f"{rz['name']} ({'/'.join(t.upper() for t in rz['allowed_types'])})"
                                cv2.putText(hud_frame, rz_lbl, (int(rz_poly[0][0]) + 4, max(16, ry1 + 16)),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, rz_col, 2, cv2.LINE_AA)

                            for v in active_v:
                                vx1, vy1, vx2, vy2 = v['bbox']
                                tid_v = v.get('tid')
                                sp_info = speed_tracks.get(tid_v) if (speed_enabled and tid_v is not None) else None
                                sp_kmh = sp_info.get('last_kmh') if sp_info else None
                                sp_over = bool(sp_info and sp_kmh is not None and sp_kmh >= (speed_limit_kmh + speed_buffer_kmh) and sp_info.get('over_hits', 0) >= 2)
                                st_min = v.get('standing_min')
                                st_sec = v.get('standing_sec')
                                is_st_over = bool(v.get('standing_exceeded'))
                                rz_vlist = v.get('rz_violations') or []
                                rz_active_v = next((rv for rv in rz_vlist if rv.get('violating')), None)
                                rz_warn_v = next((rv for rv in rz_vlist if not rv.get('violating')), None)
                                if sp_over or is_st_over or rz_active_v:
                                    box_color = (48, 48, 235)
                                elif rz_warn_v or (standing_enabled and st_sec is not None and st_sec >= 15):
                                    box_color = (0, 165, 255)
                                else:
                                    box_color = (240, 160, 40)
                                lbl = f"{v['name']} {int(v['score']*100)}%"
                                if (standing_enabled or reserved_zones_list) and tid_v is not None:
                                    lbl = f"#T{tid_v} " + lbl
                                if sp_kmh is not None and sp_kmh >= 2.0:
                                    lbl += f" | {sp_kmh:.0f} km/h"
                                if rz_active_v:
                                    lbl += f" | WRONG ZONE {int(rz_active_v.get('elapsed_sec', 0))}s!"
                                elif rz_warn_v:
                                    lbl += f" | ZONE? {int(rz_warn_v.get('elapsed_sec', 0))}s"
                                if is_st_over and st_min is not None:
                                    lbl += f" | STAY {st_min:.1f}m!"
                                elif standing_enabled and st_sec is not None and st_sec >= 10:
                                    lbl += f" | {int(st_sec)}s" if st_sec < 60 else f" | {st_min:.1f}m"
                                cv2.rectangle(hud_frame, (vx1, vy1), (vx2, vy2), box_color, 2)
                                cv2.putText(hud_frame, lbl, (vx1, max(18, vy1 - 6)),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2, cv2.LINE_AA)

                            for det in active_d:
                                x, y, w_d, h_d = det['bbox']
                                cv2.polylines(hud_frame, [det['quad'].astype(np.int32)], True, (60, 220, 120), 2)
                                cv2.putText(hud_frame, det['plate'], (x, max(15, y - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 220, 120), 2, cv2.LINE_AA)
                            self._draw_crowd_banner(hud_frame, crowd_alert)

                            if hud_frame.shape[1] > 680:
                                stream_frame = cv2.resize(hud_frame, (680, max(1, int(hud_frame.shape[0] * 680 / hud_frame.shape[1]))), interpolation=cv2.INTER_LINEAR)
                            else:
                                stream_frame = hud_frame
                            ok_enc, jpeg = cv2.imencode('.jpg', stream_frame, [cv2.IMWRITE_JPEG_QUALITY, 55])
                            if ok_enc:
                                hud_bytes = jpeg.tobytes()
                        else:
                            if raw_bytes is not None:
                                hud_bytes = raw_bytes
                            else:
                                if frame.shape[1] > 680:
                                    stream_frame = cv2.resize(frame, (680, max(1, int(frame.shape[0] * 680 / frame.shape[1]))), interpolation=cv2.INTER_LINEAR)
                                else:
                                    stream_frame = frame
                                ok_enc, jpeg = cv2.imencode('.jpg', stream_frame, [cv2.IMWRITE_JPEG_QUALITY, 55])
                                if ok_enc:
                                    hud_bytes = jpeg.tobytes()

                    if raw_bytes is not None or hud_bytes is not None:
                        s_cond = w.get('stream_cond')
                        if s_cond is not None:
                            with s_cond:
                                if w.get('gen') == my_gen and w.get('running', True):
                                    if raw_bytes is not None:
                                        w['raw_jpeg'] = raw_bytes
                                    if hud_bytes is not None:
                                        w['jpeg'] = hud_bytes
                                    elif w.get('jpeg') is None and raw_bytes is not None:
                                        w['jpeg'] = raw_bytes
                                    w['sequence'] += 1
                                    s_cond.notify_all()
                        else:
                            if raw_bytes is not None:
                                w['raw_jpeg'] = raw_bytes
                            if hud_bytes is not None:
                                w['jpeg'] = hud_bytes
                            elif w.get('jpeg') is None and raw_bytes is not None:
                                w['jpeg'] = raw_bytes
                            w['sequence'] += 1

                # Accurate real-time frame pacing (1.0x normal speed playback)
                if is_file:
                    elapsed = time.monotonic() - t_frame_start
                    sleep_needed = frame_delay - elapsed
                    if sleep_needed > 0:
                        time.sleep(sleep_needed)

            cap.release()
            time.sleep(1.0)
    def canonical(self, worker, plate, score=0.85, center=None):
        """Merge same-vehicle OCR jitter in pending/seen buffers without collapsing co-present vehicles."""
        for other, item in worker['pending'].items():
            if not are_plates_similar_vc(other, plate, allow_single_edit=True):
                continue
            if center is not None and item.get('center') is not None:
                if float(np.linalg.norm(center - item['center'])) > 260 and not are_plates_similar_vc(other, plate, allow_single_edit=False):
                    continue
            cands = item.setdefault('candidates', {})
            cands[plate] = cands.get(plate, 0.0) + float(score or 0.5)
            return max(cands.items(), key=lambda x: x[1])[0]
        return plate
    @staticmethod
    def _bbox_iou(a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        inter = (ix2 - ix1) * (iy2 - iy1)
        area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
        area_b = max(1, (bx2 - bx1) * (by2 - by1))
        return inter / float(area_a + area_b - inter)

    @staticmethod
    def _track_edge_clipped(bbox, fw, fh):
        x1, y1, x2, y2 = bbox
        return x1 <= 4 or y1 <= 4 or x2 >= (fw - 4) or y2 >= (fh - 4)

    @staticmethod
    def _resolve_track_type(type_votes):
        if not type_votes:
            return 'car'
        best_t = max(VEHICLE_TYPES, key=lambda t: (type_votes.get(t, 0), 1 if t == 'car' else 0))
        return best_t if type_votes.get(best_t, 0) > 0 else 'car'

    def _update_track_type_votes(self, tr, dv, fw, fh):
        clipped = self._track_edge_clipped(dv['bbox'], fw, fh)
        tr['last_edge_clipped'] = clipped
        vw = max(1, dv['bbox'][2] - dv['bbox'][0])
        vh = max(1, dv['bbox'][3] - dv['bbox'][1])
        spatial_w = 0.55 if clipped else (1.15 if (vw * vh) >= 15000 else 1.0)
        type_scores = tr.setdefault('type_scores', {})
        cls_scores = dv.get('cls_scores')
        if cls_scores:
            amb_ver = bool(dv.get('amb_verified'))
            for vt, sc in cls_scores.items():
                nvt = normalize_vehicle_type(vt)
                vw_mul = max(spatial_w, 1.0) if (amb_ver and nvt == 'ambulance') else spatial_w
                type_scores[nvt] = type_scores.get(nvt, 0.0) + float(sc) * vw_mul
        else:
            vt = dv['vtype']
            vw_mul = max(spatial_w, 1.0) if (dv.get('amb_verified') and vt == 'ambulance') else spatial_w
            type_scores[vt] = type_scores.get(vt, 0.0) + float(dv.get('score', 0.5)) * vw_mul
        tr['types'][dv['vtype']] += 1
        if dv.get('amb_verified'):
            tr['amb_verified'] = True
        if dv.get('amb_has_text'):
            tr['amb_has_text'] = True
        if dv.get('amb_cls_prob') is not None:
            p_c = float(dv['amb_cls_prob'])
            tr['amb_cls_evals'] = int(tr.get('amb_cls_evals', 0)) + 1
            tr['amb_cls_max'] = max(float(tr.get('amb_cls_max', 0.0)), p_c)
            if dv.get('amb_verified') and dv['vtype'] == 'ambulance':
                tr['amb_cls_hits'] = int(tr.get('amb_cls_hits', 0)) + 1

    def _reconcile_plate_vtype(self, plate, v_type, dev_role='', amb_has_text=False, amb_verified=False):
        """Cross-camera plate identity memory:
        - Never let unverified orphan detections save as 'ambulance'.
        - If a plate already entered as 'ambulance', keep it 'ambulance' on exit even if rear cues are hidden.
        - If a plate already entered as 'car'/'auto'/'bike', block exit camera from flipping it to 'ambulance'
          unless explicit AMBULANCE text/OCR is detected."""
        vt = normalize_vehicle_type(v_type)
        if vt == 'ambulance' and not amb_verified:
            vt = 'car'
        if not plate:
            return vt
        try:
            prev_vt, _prev_role = self.store.get_recent_plate_identity(plate)
        except Exception:
            prev_vt = None
        if prev_vt == 'ambulance' and vt != 'ambulance':
            return 'ambulance'
        if prev_vt in ('car', 'auto', 'bike') and vt == 'ambulance' and str(dev_role or '').lower() == 'exit' and not amb_has_text:
            return prev_vt
        return vt

    def _resolve_track_type_from_track(self, tr):
        type_scores = tr.get('type_scores')
        if not type_scores:
            return self._resolve_track_type(tr.get('types'))
        types_cnt = tr.get('types') or {}
        amb_cnt = int(types_cnt.get('ambulance', 0))
        car_cnt = int(types_cnt.get('car', 0))
        amb_w = float(type_scores.get('ambulance', 0.0))
        car_w = float(type_scores.get('car', 0.0))
        allow_amb = (
            bool(tr.get('amb_verified')) and amb_cnt >= 1 and amb_w >= max(0.55, car_w * 0.70)
        )
        cls_evals = int(tr.get('amb_cls_evals', 0))
        cls_hits = int(tr.get('amb_cls_hits', 0))
        force_amb_upgrade = (
            cls_hits >= 2
            and cls_hits >= (cls_evals * 0.55)
            and amb_w > max(float(type_scores.get('auto', 0.0)), float(type_scores.get('bike', 0.0)))
        )
        if cls_evals >= 3 and (cls_hits / float(cls_evals)) < 0.35:
            allow_amb = False
            tr['amb_verified'] = False
            force_amb_upgrade = False
        elif force_amb_upgrade:
            allow_amb = True
        cand_types = VEHICLE_TYPES if allow_amb else ('car', 'auto', 'bike')
        best_type = 'ambulance' if force_amb_upgrade else max(cand_types, key=lambda t: (type_scores.get(t, 0.0), 1 if t == 'car' else 0))
        if best_type in ('auto', 'bike') and car_w > 0.0:
            bt_cnt = int(types_cnt.get(best_type, 0))
            bt_w = float(type_scores.get(best_type, 0.0))
            if bt_cnt < 2 and bt_w < max(0.45, car_w * 1.15):
                best_type = 'car'
        cur = tr.get('resolved_type')
        if cur and best_type != cur and tr.get('type_confirmed'):
            if cur == 'ambulance' and not allow_amb:
                tr['resolved_type'] = best_type
                return best_type
            if best_type == 'ambulance' and (bool(tr.get('amb_verified')) or force_amb_upgrade):
                tr['resolved_type'] = 'ambulance'
                return 'ambulance'
            cur_w = type_scores.get(cur, 0.0)
            best_w = type_scores.get(best_type, 0.0)
            best_cnt = types_cnt.get(best_type, 0)
            if cur == 'ambulance' and best_type == 'car':
                margin = 1.65 if tr.get('amb_verified') else 1.15
            elif best_type == 'ambulance':
                margin = 1.35
            else:
                margin = 1.40
            if best_cnt < 2 or best_w < cur_w * margin:
                return cur
        tr['resolved_type'] = best_type
        return best_type

    def _add_track_plate_vote(self, tr, det, now_mono):
        plate = str(det['plate']).upper()
        q = float(det.get('quality', max(0.05, (det.get('ocr_conf', 0.75) ** 2) * 0.8)))
        if STRICT_RE.match(plate.lower()):
            q *= 1.15
        votes = tr.setdefault('plate_votes', {})
        counts = tr.setdefault('plate_counts', {})
        pos_votes = tr.setdefault('plate_pos_votes', {})
        votes[plate] = votes.get(plate, 0.0) + q
        counts[plate] = counts.get(plate, 0) + 1
        slots = pos_votes.setdefault(len(plate), [collections.defaultdict(float) for _ in range(len(plate))])
        for i, ch in enumerate(plate):
            slots[i][ch] += q

        if q >= tr.get('best_plate_q', 0.0):
            tr['best_plate_q'] = q
            tr['best_plate_det'] = det
            tr['best_plate_mono'] = now_mono
            tx1, ty1 = tr['bbox'][0], tr['bbox'][1]
            tr['best_plate_offset'] = det['quad'] - np.array([tx1, ty1], dtype=np.float64)
            tr['best_crop_stale'] = True

        self._resolve_track_plate(tr)

    def _resolve_track_plate(self, tr):
        votes = tr.get('plate_votes')
        counts = tr.get('plate_counts')
        pos_votes = tr.get('plate_pos_votes')
        if not votes:
            return None

        top_whole, _ = max(votes.items(), key=lambda x: x[1])
        consensus = top_whole

        if pos_votes:
            best_len = max(pos_votes.items(), key=lambda kv: sum(max(d.values()) for d in kv[1]))[0]
            char_str = ''.join(max(slot.items(), key=lambda x: x[1])[0] for slot in pos_votes[best_len])
            if char_str != top_whole and counts.get(top_whole, 0) < 2 and STRICT_RE.match(char_str.lower()):
                fixed_char = fix_plate(char_str, ocr_conf=0.90)
                if fixed_char == char_str and are_plates_similar_vc(char_str, top_whole, allow_single_edit=True):
                    consensus = char_str

        cluster_cnt = sum(c for k, c in counts.items() if are_plates_similar_vc(k, consensus, allow_single_edit=True))
        cluster_w = sum(w for k, w in votes.items() if are_plates_similar_vc(k, consensus, allow_single_edit=True))
        unrelated_w = sum(w for k, w in votes.items() if not are_plates_similar_vc(k, consensus, allow_single_edit=True))

        best_det = tr.get('best_plate_det') or {}
        best_ocr = float(best_det.get('ocr_conf', 0.0))
        pb = best_det.get('bbox') or [0, 0, 0, 0]
        pw = pb[2] if len(pb) >= 3 else 0

        confirmed = (cluster_cnt >= 2) or (best_ocr >= 0.85 and pw >= 70 and bool(STRICT_RE.match(consensus.lower())))
        locked = confirmed and (cluster_cnt >= 3 or (cluster_cnt >= 2 and best_ocr >= 0.88)) and (cluster_w >= max(0.45, unrelated_w * 1.5))

        cur_plate = tr.get('plate')
        if cur_plate and tr.get('plate_locked'):
            cur_w = sum(w for k, w in votes.items() if are_plates_similar_vc(k, cur_plate, allow_single_edit=True))
            if not are_plates_similar_vc(consensus, cur_plate, allow_single_edit=True) and cluster_w <= cur_w * 1.35:
                consensus = cur_plate
            elif are_plates_similar_vc(consensus, cur_plate, allow_single_edit=True) and cluster_w <= votes.get(cur_plate, 0.0) * 1.20:
                if counts.get(cur_plate, 0) >= 2:
                    consensus = cur_plate

        if best_det.get('plate') and best_ocr >= 0.72:
            tr['best_plate_candidate'] = str(best_det['plate']).upper()

        if confirmed:
            tr['plate'] = consensus
            tr['plate_confirmed'] = True
        if locked:
            tr['plate_locked'] = True
        return tr.get('plate')

    def _update_tracks_and_collect_ops(self, worker, stream, role, count_enabled, vehicles, detections, frame_shape, now_mono, now_ms, night_mode=False, crowd_enabled=False, master_zone_pts=None, retired_out=None):
        """Match detected vehicles to persistent per-camera tracks with motion prediction, stitching, and multi-frame voting."""
        fh, fw = frame_shape[:2]
        min_v_score = 0.20 if night_mode else 0.24
        min_w = 24 if crowd_enabled else 34
        min_h = 22 if crowd_enabled else 34
        min_area = 650 if crowd_enabled else 1600
        valid_vehicles = []
        for v in vehicles:
            vx1, vy1, vx2, vy2 = v['bbox']
            vw, vh = vx2 - vx1, vy2 - vy1
            if v.get('score', 0) < min_v_score or vw < min_w or vh < min_h or (vw * vh) < min_area:
                continue
            cx, cy = (vx1 + vx2) / 2.0, (vy1 + vy2) / 2.0
            if is_watermark_zone(int(cx), int(cy), fw, fh):
                continue
            if master_zone_pts and not _bbox_in_master_zone(v['bbox'], fw, fh, master_zone_pts):
                continue
            vtype = normalize_vehicle_type(v.get('name'))
            valid_vehicles.append({
                'bbox': [vx1, vy1, vx2, vy2],
                'center': (cx, cy),
                'area': float(vw * vh),
                'score': float(v.get('score', 0)),
                'vtype': vtype,
                'cls_scores': v.get('cls_scores'),
                'raw_amb': v.get('raw_amb', 0.0),
                'amb_verified': bool(v.get('amb_verified')),
                'amb_has_text': bool(v.get('amb_has_text')),
                'amb_cls_prob': v.get('amb_cls_prob'),
                'diag': float(np.hypot(vw, vh)),
                'matched_dets': []
            })

        # Assign frame's plate detections to best enclosing vehicle detections for track stitching & voting
        orphan_dets = []
        for det in detections:
            dc = det['quad'].mean(axis=0)
            if master_zone_pts and not _point_in_master_zone(dc[0], dc[1], fw, fh, master_zone_pts):
                continue
            has_vbox = bool(det.get('matched_v', True))
            best_di, best_dm = None, 0.0
            for di, dv in enumerate(valid_vehicles):
                vx1, vy1, vx2, vy2 = dv['bbox']
                vw, vh = max(1.0, vx2 - vx1), max(1.0, vy2 - vy1)
                strict_in = vx1 <= dc[0] <= vx2 and vy1 <= dc[1] <= vy2
                loose_in = (vx1 - 6) <= dc[0] <= (vx2 + 6) and (vy1 - 6) <= dc[1] <= (vy2 + 6)
                if not loose_in and not has_vbox:
                    continue
                iou = self._bbox_iou(dv['bbox'], det['vehicle_bbox']) if (has_vbox and det.get('vehicle_bbox')) else 0.0
                if not loose_in and iou < 0.35:
                    continue
                rel_x = abs(dc[0] - (vx1 + vx2) / 2.0) / (vw * 0.5)
                rel_y = (dc[1] - vy1) / vh
                bumper = (0.30 if 0.35 <= rel_y <= 0.98 else 0.0) + max(0.0, 1.0 - min(1.5, rel_x)) * 0.35
                m_val = iou + (0.65 if strict_in else (0.30 if loose_in else 0.0)) + bumper
                if m_val > best_dm:
                    best_dm, best_di = m_val, di
            if best_di is not None and best_dm > 0.15:
                valid_vehicles[best_di]['matched_dets'].append(det)
                det['_track_di'] = best_di
            else:
                orphan_dets.append(det)

        tracks = worker.setdefault('tracks', {})
        retired = worker.setdefault('retired_tracks', {})

        # Retire tracks unseen > 8.0s into a 12.0s stitching buffer; purge stale retired tracks
        for tid in [k for k, tr in tracks.items() if now_mono - tr['last_mono'] > 8.0]:
            rtr = tracks.pop(tid)
            retired[tid] = rtr
            if retired_out is not None:
                retired_out.append((tid, rtr))
        for tid in [k for k, tr in retired.items() if now_mono - tr['last_mono'] > 12.0]:
            retired.pop(tid, None)
        if len(retired) > 25:
            for tid, _ in sorted(retired.items(), key=lambda kv: kv[1]['last_mono'])[:-25]:
                retired.pop(tid, None)

        # Greedy 1-to-1 matching against active tracks using velocity prediction + size sanity
        pairs = []
        for tid, tr in tracks.items():
            dt = max(0.0, min(2.0, now_mono - tr['last_mono']))
            vx, vy = tr.get('vel', (0.0, 0.0))
            tx1, ty1, tx2, ty2 = tr['bbox']
            dx_p, dy_p = vx * dt, vy * dt
            pred_bbox = [tx1 + dx_p, ty1 + dy_p, tx2 + dx_p, ty2 + dy_p]
            pred_cx, pred_cy = tr['center'][0] + dx_p, tr['center'][1] + dy_p
            tdiag = float(np.hypot(tx2 - tx1, ty2 - ty1))
            t_area = max(1.0, (tx2 - tx1) * (ty2 - ty1))
            for di, dv in enumerate(valid_vehicles):
                iou = max(self._bbox_iou(tr['bbox'], dv['bbox']), self._bbox_iou(pred_bbox, dv['bbox']))
                area_ratio = dv['area'] / t_area
                if (area_ratio < 0.30 or area_ratio > 3.3) and iou < 0.40:
                    continue
                dist_raw = float(np.hypot(tr['center'][0] - dv['center'][0], tr['center'][1] - dv['center'][1]))
                dist_pred = float(np.hypot(pred_cx - dv['center'][0], pred_cy - dv['center'][1]))
                dist = min(dist_raw, dist_pred)
                max_diag = max(tdiag, dv['diag'], 1.0)
                if iou >= 0.20 or dist <= 0.55 * max_diag:
                    type_pen = 0.0 if Store._are_vtypes_compatible(tr.get('resolved_type', dv['vtype']), dv['vtype']) else 0.15
                    score = iou + max(0.0, 1.0 - dist / max_diag) * 0.45 - type_pen
                    pairs.append((score, tid, di))
        pairs.sort(reverse=True)

        matched_tids, matched_didx = set(), set()
        for _, tid, di in pairs:
            if tid in matched_tids or di in matched_didx:
                continue
            matched_tids.add(tid)
            matched_didx.add(di)
            valid_vehicles[di]['_tid'] = tid
            self._apply_det_to_track(tracks[tid], valid_vehicles[di], fh, fw, now_mono)

        for tid, tr in tracks.items():
            if tid not in matched_tids:
                tr['misses'] += 1

        # Track Stitching: attempt to reconnect remaining detections to recently retired tracks before allocating new IDs
        active_plates = {tr['plate'] for tr in tracks.values() if tr.get('plate') and tr.get('misses', 0) == 0}
        for di, dv in enumerate(valid_vehicles):
            if di in matched_didx:
                continue
            stitched_tid = self._try_stitch_retired(dv, retired, active_plates, now_mono)
            if stitched_tid is not None:
                tr = retired.pop(stitched_tid)
                tracks[stitched_tid] = tr
                self._apply_det_to_track(tr, dv, fh, fw, now_mono)
                matched_didx.add(di)
                matched_tids.add(stitched_tid)
                dv['_tid'] = stitched_tid
                continue

            tid = worker.get('next_track_id', 1)
            worker['next_track_id'] = tid + 1
            tr = {
                'id': tid,
                'bbox': dv['bbox'],
                'center': dv['center'],
                'vel': (0.0, 0.0),
                'first_ts': now_ms,
                'last_mono': now_mono,
                'hits': 1,
                'misses': 0,
                'best_score': dv['score'],
                'score_sum': dv['score'],
                'types': collections.Counter(),
                'type_scores': {},
                'resolved_type': dv['vtype'],
                'type_confirmed': False,
                'last_edge_clipped': self._track_edge_clipped(dv['bbox'], fw, fh),
                'plate': None,
                'plate_votes': {},
                'plate_counts': {},
                'plate_pos_votes': {},
                'plate_confirmed': False,
                'plate_locked': False,
                'best_plate_det': None,
                'best_plate_q': 0.0,
                'best_plate_offset': None,
                'amb_verified': False,
                'amb_has_text': False,
                'amb_cls_evals': 0,
                'amb_cls_hits': 0,
                'amb_cls_max': 0.0,
                'counted': False,
                'db_id': None,
                'saved_type': None,
                'saved_plate': None,
                'vc_photo_saved': False,
                'vc_photo_q': 0.0,
                'vc_photo_upgrades': 0,
                'sighting_id': None,
                'sighting_plate': None,
                'sighting_vtype': None,
                'sighting_suppressed': False
            }
            self._update_track_type_votes(tr, dv, fw, fh)
            tr['resolved_type'] = self._resolve_track_type_from_track(tr)
            for det in dv['matched_dets']:
                self._add_track_plate_vote(tr, det, now_mono)
            tracks[tid] = tr
            dv['_tid'] = tid

        # Track plate->tid mapping on matched detections
        for di, dv in enumerate(valid_vehicles):
            if '_tid' not in dv:
                for tid, tr in tracks.items():
                    if tr['misses'] == 0 and tr['bbox'] == dv['bbox']:
                        dv['_tid'] = tid
                        break
            tid = dv.get('_tid')
            if tid is not None and tid in tracks:
                for det in dv['matched_dets']:
                    det['_tid'] = tid

        in_frame = Store._empty_vtype_bucket()
        for tid, tr in tracks.items():
            if master_zone_pts and not _bbox_in_master_zone(tr['bbox'], fw, fh, master_zone_pts):
                continue
            visible_now = (tr['misses'] == 0) or (tr['misses'] == 1 and tr['hits'] >= 3 and not tr.get('last_edge_clipped', False))
            if visible_now and (tr['hits'] >= 2 or tr['best_score'] >= 0.35):
                vt = tr.get('resolved_type') or 'car'
                in_frame[vt] += 1
                in_frame['total'] += 1

        live = worker.setdefault('live_counts', {
            'in_frame': Store._empty_vtype_bucket(),
            'session': Store._empty_vtype_bucket(),
            'updated_at': None
        })
        live['in_frame'] = in_frame
        live['updated_at'] = now_ms

        direction = COUNTABLE_ROLE_DIRECTION.get(role) if count_enabled else None
        db_ops = []

        # Collect coactive confirmed plates to protect distinct adjacent fleet vehicles
        visible_plates_by_tid = {
            tid: tr['plate'] for tid, tr in tracks.items()
            if tr.get('plate') and tr.get('misses', 0) == 0
        }

        min_2hit_avg = 0.36 if night_mode else 0.45
        if direction in GATE_DIRECTIONS:
            for tid, tr in tracks.items():
                avg_score = tr.get('score_sum', tr['best_score']) / max(1, tr['hits'])
                is_confirmed = (
                    tr['hits'] >= 3
                    or (tr['hits'] >= 2 and not tr.get('last_edge_clipped', False) and avg_score >= min_2hit_avg)
                    or (tr['hits'] >= 2 and (tr.get('plate_confirmed') or tr['best_score'] >= 0.55))
                    or (bool(tr.get('amb_verified')) and tr['hits'] >= 2 and not tr.get('last_edge_clipped', False) and tr.get('resolved_type') == 'ambulance')
                )
                if not is_confirmed:
                    continue
                tr['type_confirmed'] = True
                v_type = self._resolve_track_type_from_track(tr)
                if tr.get('plate'):
                    v_type = self._reconcile_plate_vtype(
                        tr['plate'], v_type,
                        dev_role=('exit' if direction in ('outgoing', 'basement_outgoing') else 'entry'),
                        amb_has_text=bool(tr.get('amb_has_text')),
                        amb_verified=bool(tr.get('amb_verified')),
                    )
                    tr['resolved_type'] = v_type
                coactive = tuple(p for other_tid, p in visible_plates_by_tid.items() if other_tid != tid)
                want_amb_photo = False
                vbox_snap, pbox_snap, cur_q = None, None, 0.0
                if v_type == 'ambulance' and tr.get('misses', 0) == 0:
                    bx1, by1, bx2, by2 = tr['bbox']
                    cur_area = max(1, (bx2 - bx1) * (by2 - by1))
                    cur_q = float(cur_area) * (0.55 if tr.get('last_edge_clipped', False) else 1.0)
                    if not tr.get('vc_photo_saved'):
                        want_amb_photo = True
                    elif int(tr.get('vc_photo_upgrades', 0)) < 3 and cur_q >= float(tr.get('vc_photo_q', 0.0)) * 1.45:
                        want_amb_photo = True
                    if want_amb_photo:
                        vbox_snap = list(tr['bbox'])
                        pbox_snap = self._live_plate_bbox(tr)
                if not tr['counted']:
                    tr['counted'] = True
                    tr['saved_type'] = v_type
                    tr['saved_plate'] = tr['plate']
                    pre_vc_id = uuid.uuid4().hex
                    tr['db_id'] = pre_vc_id
                    if want_amb_photo:
                        tr['vc_photo_saved'] = True
                        tr['vc_photo_q'] = cur_q
                        db_ops.append(('insert', tid, direction, v_type, tr['plate'], tr['best_score'], tr['first_ts'], coactive, vbox_snap, pbox_snap))
                    else:
                        db_ops.append(('insert', tid, direction, v_type, tr['plate'], tr['best_score'], tr['first_ts'], coactive))
                elif tr['db_id'] and (v_type != tr['saved_type'] or (tr['plate'] and tr['plate'] != tr['saved_plate'])):
                    tr['saved_type'] = v_type
                    if tr['plate']:
                        tr['saved_plate'] = tr['plate']
                    if want_amb_photo:
                        if tr.get('vc_photo_saved'):
                            tr['vc_photo_upgrades'] = int(tr.get('vc_photo_upgrades', 0)) + 1
                        tr['vc_photo_saved'] = True
                        tr['vc_photo_q'] = cur_q
                        db_ops.append(('update', tid, tr['db_id'], v_type, tr['plate'], tr['best_score'], coactive, vbox_snap, pbox_snap))
                    else:
                        db_ops.append(('update', tid, tr['db_id'], v_type, tr['plate'], tr['best_score'], coactive))
                elif want_amb_photo and tr.get('db_id'):
                    if tr.get('vc_photo_saved'):
                        tr['vc_photo_upgrades'] = int(tr.get('vc_photo_upgrades', 0)) + 1
                    tr['vc_photo_saved'] = True
                    tr['vc_photo_q'] = cur_q
                    db_ops.append(('photo_upgrade', tid, tr['db_id'], tr['first_ts'], vbox_snap, pbox_snap))
        else:
            # Remaining cameras (or gate cameras with count_enabled=False): update live-only session counts without DB writes
            sess = live['session']
            for tid, tr in tracks.items():
                avg_score = tr.get('score_sum', tr['best_score']) / max(1, tr['hits'])
                is_confirmed = (
                    tr['hits'] >= 3
                    or (tr['hits'] >= 2 and not tr.get('last_edge_clipped', False) and avg_score >= 0.45)
                    or (tr['hits'] >= 2 and (tr.get('plate_confirmed') or tr['best_score'] >= 0.55))
                )
                if not is_confirmed:
                    continue
                tr['type_confirmed'] = True
                v_type = self._resolve_track_type_from_track(tr)
                if not tr['counted']:
                    tr['counted'] = True
                    tr['saved_type'] = v_type
                    sess[v_type] += 1
                    sess['total'] += 1
                elif v_type != tr['saved_type']:
                    old_t = tr['saved_type']
                    if old_t and sess.get(old_t, 0) > 0:
                        sess[old_t] -= 1
                        sess[v_type] += 1
                    tr['saved_type'] = v_type

        # Flush any retired un-saved gate tracks that had a valid plate or high-confidence detection
        if retired_out and direction in GATE_DIRECTIONS:
            for r_tid, rtr in retired_out:
                if rtr.get('counted'):
                    continue
                if rtr['hits'] >= 1 and (rtr.get('plate_confirmed') or rtr.get('best_score', 0) >= 0.55):
                    rtr['counted'] = True
                    v_type_r = self._resolve_track_type_from_track(rtr)
                    p_r = rtr.get('plate')
                    if not p_r and rtr.get('best_plate_candidate'):
                        bdet_r = rtr.get('best_plate_det') or {}
                        if float(bdet_r.get('ocr_conf', 0.0)) >= 0.80 and STRICT_RE.match(str(rtr['best_plate_candidate']).lower()):
                            p_r = rtr['best_plate_candidate']
                    rtr['saved_type'] = v_type_r
                    rtr['saved_plate'] = p_r
                    pre_vc_r = uuid.uuid4().hex
                    rtr['db_id'] = pre_vc_r
                    db_ops.append(('insert', r_tid, direction, v_type_r, p_r, rtr['best_score'], rtr['first_ts'], ()))

        return db_ops

    @staticmethod
    def _evaluate_overcrowding(worker, in_frame, crowd_enabled, max_vehicles, min_seconds, now_mono, now_ms):
        """Edge-triggered episode latch with count hysteresis and optional accumulation-time gate."""
        st = worker.setdefault('crowd_state', {
            'active': False, 'over_hits': 0, 'under_hits': 0,
            'over_start_mono': None, 'started_ms': 0, 'last_db_sync_ms': 0,
            'event_id': None, 'peak_count': 0, 'last_count': 0,
        })
        total = int((in_frame or {}).get('total', 0))
        breakdown = {k: int((in_frame or {}).get(k, 0)) for k in VEHICLE_TYPES}
        breakdown['total'] = total

        if not crowd_enabled:
            op = None
            if st['active'] and st.get('event_id'):
                dur_s = max(0.0, (now_ms - st.get('started_ms', now_ms)) / 1000.0)
                op = ('resolve', st['event_id'], total, st['peak_count'], dur_s, breakdown, now_ms)
            st.update(active=False, over_hits=0, under_hits=0, over_start_mono=None,
                      started_ms=0, last_db_sync_ms=0, event_id=None, peak_count=0, last_count=0)
            worker['crowd_alert'] = None
            return op, False

        if total > max_vehicles:
            mc_ts = float(st.get('manual_clear_mono') or 0.0)
            if not st['active'] and mc_ts > 0.0:
                if (now_mono - mc_ts) < 60.0 and total <= (int(st.get('manual_clear_peak') or 0) + 1):
                    worker['crowd_alert'] = None
                    return None, False
                st['manual_clear_mono'] = 0.0
                st['manual_clear_peak'] = 0
            st['under_hits'] = 0
            st['over_hits'] += 1
            if st['over_start_mono'] is None:
                st['over_start_mono'] = now_mono
            elapsed_s = max(0.0, now_mono - st['over_start_mono'])

            if st['over_hits'] >= 2 and elapsed_s >= min_seconds:
                if not st['active']:
                    st['active'] = True
                    st['started_ms'] = now_ms
                    st['last_db_sync_ms'] = now_ms
                    st['peak_count'] = total
                    st['last_count'] = total
                    worker['crowd_alert'] = {'count': total, 'threshold': max_vehicles}
                    return ('insert', total, max_vehicles, elapsed_s, breakdown, now_ms), True

                new_peak = total > st['peak_count']
                if new_peak:
                    st['peak_count'] = total
                worker['crowd_alert'] = {'count': total, 'threshold': max_vehicles}
                if st.get('event_id') and (new_peak or (total != st['last_count'] and (now_ms - st['last_db_sync_ms']) >= 3000)):
                    st['last_count'] = total
                    st['last_db_sync_ms'] = now_ms
                    dur_s = max(elapsed_s, (now_ms - st.get('started_ms', now_ms)) / 1000.0)
                    return ('update', st['event_id'], total, st['peak_count'], dur_s, breakdown, new_peak), True
                return None, True
        else:
            st['under_hits'] += 1
            if st['active']:
                # Hysteresis: resolve immediately after 3 frames below threshold-1, or 4 frames at/below threshold
                below_band = total <= max(0, max_vehicles - 1)
                if (below_band and st['under_hits'] >= 3) or st['under_hits'] >= 4:
                    dur_s = max(0.0, (now_ms - st.get('started_ms', now_ms)) / 1000.0)
                    op = None
                    if st.get('event_id'):
                        op = ('resolve', st['event_id'], total, st['peak_count'], dur_s, breakdown, now_ms)
                    st.update(active=False, over_hits=0, under_hits=0, over_start_mono=None,
                              started_ms=0, last_db_sync_ms=0, event_id=None, peak_count=0, last_count=0)
                    worker['crowd_alert'] = None
                    return op, False
                worker['crowd_alert'] = {'count': total, 'threshold': max_vehicles}
                return None, True
            elif st['under_hits'] >= 2:
                st['manual_clear_mono'] = 0.0
                st['manual_clear_peak'] = 0
                if st['under_hits'] >= 3:
                    st['over_hits'] = 0
                    st['over_start_mono'] = None

        worker['crowd_alert'] = None
        return None, False

    def _apply_det_to_track(self, tr, dv, fh, fw, now_mono):
        dt = now_mono - tr['last_mono']
        if 0.05 < dt < 2.5:
            inst_vx = (dv['center'][0] - tr['center'][0]) / dt
            inst_vy = (dv['center'][1] - tr['center'][1]) / dt
            ovx, ovy = tr.get('vel', (0.0, 0.0))
            tr['vel'] = (0.6 * ovx + 0.4 * inst_vx, 0.6 * ovy + 0.4 * inst_vy)
        tr['bbox'] = dv['bbox']
        tr['center'] = dv['center']
        tr['last_mono'] = now_mono
        tr['hits'] += 1
        tr['misses'] = 0
        tr['best_score'] = max(tr['best_score'], dv['score'])
        tr['score_sum'] = tr.get('score_sum', 0.0) + dv['score']
        self._update_track_type_votes(tr, dv, fw, fh)
        self._resolve_track_type_from_track(tr)
        for det in dv['matched_dets']:
            self._add_track_plate_vote(tr, det, now_mono)

    def _try_stitch_retired(self, dv, retired, active_plates, now_mono):
        if not retired:
            return None
        dv_plates = [d['plate'] for d in dv.get('matched_dets', ()) if d.get('plate')]
        best_tid, best_rank = None, -1.0
        for tid, rtr in retired.items():
            dt = now_mono - rtr['last_mono']
            if dt > 12.0:
                continue
            r_plate = rtr.get('plate')
            if dv_plates and r_plate and r_plate not in active_plates:
                if any(are_plates_similar_vc(dp, r_plate, allow_single_edit=True) for dp in dv_plates):
                    rank = 10.0 - dt * 0.2
                    if rank > best_rank:
                        best_rank, best_tid = rank, tid
                    continue
            if dt <= 5.0 and Store._are_vtypes_compatible(rtr.get('resolved_type', dv['vtype']), dv['vtype']):
                rx1, ry1, rx2, ry2 = rtr['bbox']
                r_area = max(1.0, (rx2 - rx1) * (ry2 - ry1))
                ratio = dv['area'] / r_area
                if 0.45 <= ratio <= 2.2:
                    vx, vy = rtr.get('vel', (0.0, 0.0))
                    pred_cx = rtr['center'][0] + vx * min(2.0, dt)
                    pred_cy = rtr['center'][1] + vy * min(2.0, dt)
                    rdiag = float(np.hypot(rx2 - rx1, ry2 - ry1))
                    dist = float(np.hypot(pred_cx - dv['center'][0], pred_cy - dv['center'][1]))
                    max_d = max(rdiag, dv['diag'], 1.0)
                    if dist <= 0.70 * max_d:
                        rank = 2.0 - dist / max_d
                        if rank > best_rank:
                            best_rank, best_tid = rank, tid
        return best_tid

    def remaining_cameras_live(self):
        """Return live in-memory vehicle counts for non-gate cameras or gate cameras with counting disabled (not saved to DB)."""
        devices = [d for d in self.store.devices() if d.get('role') not in COUNTABLE_ROLE_DIRECTION or not d.get('count_enabled', True)]
        out = []
        with self.lock:
            for d in devices:
                s = d['stream']
                w = self.workers.get(s)
                live = (w or {}).get('live_counts') or {}
                meta = (w or {}).get('meta') or {}
                in_frame = dict(live.get('in_frame') or Store._empty_vtype_bucket())
                session = dict(live.get('session') or Store._empty_vtype_bucket())
                online = bool(w and (w.get('jpeg') is not None or w.get('raw_jpeg') is not None) and not meta.get('error'))
                out.append({
                    'stream': s,
                    'name': d.get('name', s),
                    'role': d.get('role', 'checkpoint'),
                    'count_enabled': bool(d.get('count_enabled', True)),
                    'gate_group': d.get('gate_group', ''),
                    'online': online,
                    'error': meta.get('error'),
                    'updated_at': live.get('updated_at'),
                    'in_frame': in_frame,
                    'session': session
                })
        return out

    @staticmethod
    def _encode_sighting_crops(image, vbox, pbox):
        ih, iw = image.shape[:2]
        x, y, pw, ph = pbox
        crop = None
        if vbox:
            vx1, vy1, vx2, vy2 = vbox
            crop = image[max(0, vy1 - 15):min(ih, vy2 + 15), max(0, vx1 - 15):min(iw, vx2 + 15)]
        if crop is None or crop.size == 0:
            margin = int(max(pw, ph) * 1.4)
            crop = image[max(0, y - margin):min(ih, y + ph + margin), max(0, x - margin):min(iw, x + pw + margin)]
        if crop is None or crop.size == 0:
            return None, None
        ok, photo = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return None, None
        plate_crop = image[max(0, y - 8):min(ih, y + ph + 8), max(0, x - 8):min(iw, x + pw + 8)]
        plate_img = None
        if plate_crop is not None and plate_crop.size > 0:
            ok2, enc_p = cv2.imencode('.jpg', plate_crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if ok2:
                plate_img = enc_p.tobytes()
        return photo.tobytes(), plate_img

    @staticmethod
    def _encode_alert_crops(image, vbox, pbox=None):
        """Encode vehicle snapshot (and optional plate crop) for standing/overspeed alerts even if unplated."""
        if image is None or image.size == 0:
            return None, None
        ih, iw = image.shape[:2]
        crop = None
        if vbox:
            vx1, vy1, vx2, vy2 = vbox
            crop = image[max(0, int(vy1) - 18):min(ih, int(vy2) + 18), max(0, int(vx1) - 18):min(iw, int(vx2) + 18)]
        if crop is None or crop.size == 0:
            crop = image
        ok, photo = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return None, None
        plate_img = None
        if pbox:
            x, y, pw, ph = pbox
            pc = image[max(0, int(y) - 8):min(ih, int(y + ph) + 8), max(0, int(x) - 8):min(iw, int(x + pw) + 8)]
            if pc is not None and pc.size > 0:
                ok2, enc_p = cv2.imencode('.jpg', pc, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if ok2:
                    plate_img = enc_p.tobytes()
        return photo.tobytes(), plate_img

    @staticmethod
    def _build_speed_homography(calib_obj, fw, fh):
        """Build perspective homography from normalized 4-corner road quad to real-world meters."""
        pts = calib_obj.get('points') or []
        if len(pts) != 4 or fw < 10 or fh < 10:
            return None, None
        src = np.float32([[p[0] * fw, p[1] * fh] for p in pts])
        w_m = float(calib_obj.get('width_m', 4.0) or 4.0)
        l_m = float(calib_obj.get('length_m', 10.0) or 10.0)
        dst = np.float32([[0.0, 0.0], [w_m, 0.0], [w_m, l_m], [0.0, l_m]])
        H = cv2.getPerspectiveTransform(src, dst)
        poly = np.round(src).astype(np.int32)
        return H, poly

    def _dispatch_violation_email_async(self, alert_row, dev_cfg, rules_cfg):
        """Send SES auto-email advisory asynchronously with cooldown deduplication."""
        atype = str(alert_row.get('alert_type', 'standing')).lower()
        det = alert_row.get('details') if isinstance(alert_row.get('details'), dict) else {}
        dev_email_map = {
            'standing': 'standing_email_to',
            'overspeed': 'speed_email_to',
            'crowd': 'crowd_email_to',
            'overcrowding': 'crowd_email_to',
        }
        raw_custom = str(det.get('email_to') or (dev_cfg or {}).get(dev_email_map.get(atype, ''), '') or '').strip()
        to_list = _parse_email_list(raw_custom)
        if not to_list and rules_cfg and rules_cfg.get('alert_email_enabled'):
            to_list = _parse_email_list(rules_cfg.get('alert_email_to'))
        if not to_list:
            return
        cooldown_s = int((rules_cfg or {}).get('alert_email_cooldown_min', 30) or 30) * 60.0
        key_id = alert_row.get('plate') or alert_row.get('track_key') or alert_row.get('id')
        zone_tag = str(det.get('zone_id') or '') if atype == 'zone_violation' else ''
        ckey = (atype, alert_row.get('stream', ''), zone_tag, str(key_id))
        now_m = time.monotonic()
        lock = getattr(self, '_email_lock', None)
        cdict = getattr(self, '_email_cooldowns', None)
        if lock is not None and cdict is not None:
            with lock:
                prev_m = cdict.get(ckey)
                if prev_m is not None and (now_m - prev_m) < cooldown_s:
                    return
                cdict[ckey] = now_m
                if len(cdict) > 500:
                    cutoff = now_m - cooldown_s
                    for k in [kk for kk, tv in cdict.items() if tv < cutoff]:
                        cdict.pop(k, None)

        def _send():
            try:
                aid = alert_row.get('id')
                ph = self.store.alert_photo(aid, 'photo') if aid else None
                pl = self.store.alert_photo(aid, 'plate') if aid else None
                veh_b64 = base64.b64encode(ph).decode('ascii') if ph else None
                plate_b64 = base64.b64encode(pl).decode('ascii') if pl else None
                subj, title, summary, meta = build_violation_email_content(alert_row, dev_cfg)
                custom_html = build_violation_email_html(
                    subj, atype, title, summary, meta,
                    has_plate_crop=bool(plate_b64), has_vehicle_photo=bool(veh_b64)
                )
                resp = relay_email_dispatch({
                    'to': to_list,
                    'subject': subj,
                    'alert_type': 'general_alert',
                    'title': title,
                    'summary': summary,
                    'metadata': meta,
                    'face_crop_base64': plate_b64,
                    'body_crop_base64': veh_b64,
                    'custom_html': custom_html,
                })
                if aid and hasattr(self.store, 'mark_alert_dispatched'):
                    self.store.mark_alert_dispatched(aid, to_list, str((resp or {}).get('message_id') or ''))
            except Exception as exc:
                print(f"[Alert Email note] {atype}: {exc}", flush=True)

        threading.Thread(target=_send, daemon=True).start()

    def _dispatch_crowd_email_async(self, eid, cam_name, stream, cnt, thr, dur_s, bd, ts_ms, snap_b, dev_cfg, rules_cfg):
        """Send automatic SES overcrowding advisory email to per-camera or global recipients."""
        to_list = _parse_email_list((dev_cfg or {}).get('crowd_email_to'))
        if not to_list and rules_cfg and rules_cfg.get('alert_email_enabled'):
            to_list = _parse_email_list(rules_cfg.get('alert_email_to'))
        if not to_list:
            return
        cooldown_s = int((rules_cfg or {}).get('alert_email_cooldown_min', 30) or 30) * 60.0
        ckey = ('overcrowding', str(stream or ''), '', str(stream or eid))
        now_m = time.monotonic()
        lock = getattr(self, '_email_lock', None)
        cdict = getattr(self, '_email_cooldowns', None)
        if lock is not None and cdict is not None:
            with lock:
                prev_m = cdict.get(ckey)
                if prev_m is not None and (now_m - prev_m) < cooldown_s:
                    return
                cdict[ckey] = now_m

        def _send_crowd():
            try:
                veh_b64 = base64.b64encode(snap_b).decode('ascii') if snap_b else None
                bd_dict = bd if isinstance(bd, dict) else {}
                bd_str = ', '.join(
                    f"{k.title()}: {int(v)}" for k, v in bd_dict.items()
                    if k != 'total' and int(v or 0) > 0
                ) or f"Total: {cnt}"
                subj = f"🚨 Overcrowding Alert ({cnt}/{thr} vehicles) — {cam_name}"
                title = f"🚨 Vehicle Overcrowding Advisory — {cam_name}"
                summary = (
                    f"{cnt} vehicles detected simultaneously on {cam_name} "
                    f"(configured threshold: >{thr} vehicles). Automatic dispatch triggered."
                )
                meta = {
                    'Camera': cam_name,
                    'Vehicles In Frame': f"{cnt} (Limit: {thr})",
                    'Breakdown': bd_str,
                    'Trigger Duration': f"{round(float(dur_s or 0), 1)}s",
                    'Detected At (IST)': to_ist_strftime((ts_ms or int(time.time() * 1000)) / 1000.0),
                }
                custom_html = build_overcrowding_email_html(
                    subject=subj, title=title, summary=summary, metadata=meta,
                    status_tag='active', has_vehicle_photo=bool(veh_b64),
                )
                resp = relay_email_dispatch({
                    'to': to_list,
                    'subject': subj,
                    'alert_type': 'general_alert',
                    'title': title,
                    'summary': summary,
                    'metadata': meta,
                    'face_crop_base64': None,
                    'body_crop_base64': veh_b64,
                    'custom_html': custom_html,
                })
                record_crowd_dispatch(
                    self.store,
                    ref_id=str(eid or ''),
                    stream=str(stream or ''),
                    recipients=to_list,
                    subject=subj,
                    note='Auto-Email Dispatch on Overcrowding Alert',
                    message_id=str((resp or {}).get('message_id') or ''),
                )
            except Exception as exc:
                print(f"[Crowd Email note] {stream}: {exc}", flush=True)

        threading.Thread(target=_send_crowd, daemon=True).start()

    def _step_capture_speed(self, frame, now, active_v, cur_scan_seq, last_scan_seq_seen,
                            prev_gray, prev_gray_ts, nom_dt, is_file,
                            H, poly, speed_tracks, stream, cam_name, limit_kmh, buffer_kmh,
                            speed_email_to=''):
        """Measure smoothed real-world vehicle speeds (km/h) in capture thread without disturbing ONNX."""
        fh, fw = frame.shape[:2]
        scale = 0.5 if fw > 800 else 1.0
        gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (max(1, int(fw * scale)), max(1, int(fh * scale))))

        if cur_scan_seq != last_scan_seq_seen:
            last_scan_seq_seen = cur_scan_seq
            active_tids = set()
            for v in active_v:
                tid = v.get('tid')
                if tid is None:
                    continue
                active_tids.add(tid)
                st = speed_tracks.get(tid)
                if st is None:
                    speed_tracks[tid] = {
                        'bbox': list(v['bbox']),
                        'vtype': v.get('name', 'car'),
                        'plate': v.get('plate') or '',
                        'pbox': v.get('pbox'),
                        'samples': collections.deque(maxlen=15),
                        'last_kmh': 0.0,
                        'peak_kmh': 0.0,
                        'over_hits': 0,
                        'alert_saved': False,
                        'alert_plate': '',
                        'alert_key': f"spd:{stream}:{tid}:{int(time.time()*1000)//1000}",
                        'last_db_mono': 0.0,
                        'started_ms': int(time.time() * 1000),
                    }
                else:
                    st['bbox'] = list(v['bbox'])
                    st['vtype'] = v.get('name', 'car')
                    if v.get('plate'):
                        st['plate'] = v['plate']
                    if v.get('pbox'):
                        st['pbox'] = v['pbox']
            for old_tid in [k for k in speed_tracks if k not in active_tids]:
                speed_tracks.pop(old_tid, None)

        if prev_gray is None:
            return gray, now, last_scan_seq_seen

        dt = now - prev_gray_ts
        min_dt = max(0.025, nom_dt * 0.45) if is_file else max(0.025, nom_dt * 0.45)
        if dt < min_dt:
            return prev_gray, prev_gray_ts, last_scan_seq_seen
        if dt > 0.45:
            # Drop burst/stall gap rather than creating artificial speed spike
            return gray, now, last_scan_seq_seen

        for tid, st in list(speed_tracks.items()):
            bx1, by1, bx2, by2 = st['bbox']
            bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
            gx0 = 0.5 * (bx1 + bx2)
            gy0 = by2 - 0.06 * bh

            # KLT sparse optical flow in lower 50% of vehicle bbox at downscaled gray resolution
            sx1 = max(0, int(bx1 * scale))
            sy1 = max(0, int((by1 + 0.42 * bh) * scale))
            sx2 = min(prev_gray.shape[1], int(bx2 * scale))
            sy2 = min(prev_gray.shape[0], int(by2 * scale))
            if (sx2 - sx1) < 12 or (sy2 - sy1) < 10:
                continue

            roi_prev = prev_gray[sy1:sy2, sx1:sx2]
            pts = cv2.goodFeaturesToTrack(roi_prev, maxCorners=12, qualityLevel=0.05, minDistance=4)
            if pts is None or len(pts) < 3:
                # Fallback coarse 3x2 grid in vehicle region
                xs_g = np.linspace(sx1 + 3, max(sx1 + 4, sx2 - 3), 3)
                ys_g = np.linspace(sy1 + 3, max(sy1 + 4, sy2 - 3), 2)
                pts = np.array([[[x, y]] for y in ys_g for x in xs_g], dtype=np.float32)
            else:
                pts = pts.astype(np.float32)
                pts[:, 0, 0] += sx1
                pts[:, 0, 1] += sy1

            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None, winSize=(15, 15), maxLevel=2)
            if next_pts is None or status is None:
                continue
            good = (status.reshape(-1) == 1)
            if int(np.sum(good)) < 2:
                continue
            deltas = (next_pts[good].reshape(-1, 2) - pts[good].reshape(-1, 2)) / max(1e-6, scale)
            med_dx = float(np.median(deltas[:, 0]))
            med_dy = float(np.median(deltas[:, 1]))
            # Propagate smoothed box cleanly between ONNX inference frames
            st['bbox'] = [
                max(0, min(fw - 2, bx1 + med_dx)),
                max(0, min(fh - 2, by1 + med_dy)),
                max(2, min(fw, bx2 + med_dx)),
                max(2, min(fh, by2 + med_dy)),
            ]

            if poly is not None and cv2.pointPolygonTest(poly, (float(gx0), float(gy0)), False) < 0:
                continue
            if np.hypot(med_dx, med_dy) < 1.1:
                st['samples'].append((0.0, 0.0, dt))
            else:
                pts_pair = np.array([[[gx0, gy0]], [[gx0 + med_dx, gy0 + med_dy]]], dtype=np.float32)
                m_pts = cv2.perspectiveTransform(pts_pair, H).reshape(2, 2)
                dx_m = float(m_pts[1, 0] - m_pts[0, 0])
                dy_m = float(m_pts[1, 1] - m_pts[0, 1])
                step_m = float(np.hypot(dx_m, dy_m))
                # Reject impossible jump > 65 m/s
                if (step_m / dt) > 65.0:
                    continue
                st['samples'].append((dx_m, dy_m, dt))

            if len(st['samples']) < 4:
                continue
            sum_dx = sum(s[0] for s in st['samples'])
            sum_dy = sum(s[1] for s in st['samples'])
            sum_dt = sum(s[2] for s in st['samples'])
            if sum_dt < 0.12:
                continue
            path_dist_m = float(np.hypot(sum_dx, sum_dy))
            if path_dist_m < 1.2:
                st['last_kmh'] = 0.0
                continue
            inst_kmh = min(160.0, (path_dist_m / sum_dt) * 3.6)
            smoothed_kmh = inst_kmh if st['last_kmh'] <= 0.1 else (0.60 * st['last_kmh'] + 0.40 * inst_kmh)
            st['last_kmh'] = round(smoothed_kmh, 1)
            st['peak_kmh'] = max(st['peak_kmh'], st['last_kmh'])

            if st['last_kmh'] >= (limit_kmh + buffer_kmh):
                st['over_hits'] += 1
            else:
                st['over_hits'] = max(0, st['over_hits'] - 1)

            plate_now = st.get('plate') or ''
            need_save = (st['over_hits'] >= 3 and (not st['alert_saved'] or (plate_now and plate_now != st['alert_plate']) or (now - st['last_db_mono'] >= 2.0 and st['last_kmh'] >= st['peak_kmh'] - 0.1)))
            if need_save:
                snap_copy = frame.copy()
                vbox_i = [int(x) for x in st['bbox']]
                pbox_i = list(st['pbox']) if st.get('pbox') else None
                val_kmh = float(st['peak_kmh'])
                tkey = st['alert_key']
                vtype_s = st['vtype']
                started_ms = st['started_ms']
                samples_cnt = len(st['samples'])
                st['alert_saved'] = True
                st['alert_plate'] = plate_now
                st['last_db_mono'] = now
                rules_snap = self.store.rules()

                def _save_speed():
                    try:
                        ph_b, pl_b = self._encode_alert_crops(snap_copy, vbox_i, pbox_i)
                        now_ms = int(time.time() * 1000)
                        ar = self.store.upsert_vehicle_alert(
                            alert_type='overspeed',
                            stream=stream,
                            camera_name=cam_name,
                            plate=plate_now,
                            vehicle_type=vtype_s,
                            track_key=tkey,
                            status='active',
                            measured_val=val_kmh,
                            limit_val=limit_kmh,
                            peak_val=val_kmh,
                            started_at=started_ms,
                            triggered_at=now_ms,
                            updated_at=now_ms,
                            details={'calibrated': True, 'samples': samples_cnt, 'buffer_kmh': buffer_kmh, 'email_to': speed_email_to},
                            photo=ph_b,
                            plate_photo=pl_b,
                        )
                        if ar.get('is_new'):
                            self._dispatch_violation_email_async(
                                ar, {'name': cam_name, 'stream': stream, 'speed_email_to': speed_email_to}, rules_snap
                            )
                    except Exception as exc:
                        print(f"[Speed Alert error] {stream}: {exc}", flush=True)

                threading.Thread(target=_save_speed, daemon=True).start()

        return gray, now, last_scan_seq_seen

    def _update_standing_alerts(self, worker, stream, dev_cfg, tracks, frame_shape, now_mono, now_ms, rules_cfg):
        """Monitor stationary vehicles (plated or unplated) standing in frame > configured minutes."""
        if not dev_cfg or not dev_cfg.get('standing_enabled'):
            for tr in tracks.values():
                tr['standing_sec'] = None
                tr['standing_min'] = None
                tr['standing_exceeded'] = False
            return []
        fh, fw = frame_shape[:2]
        frame_area = max(1.0, float(fw * fh))
        limit_min = float(dev_cfg.get('standing_limit_min') or rules_cfg.get('standing_limit_min', 10))
        limit_ms = limit_min * 60000.0
        zone_poly = parse_zone_polygon(dev_cfg.get('standing_zone'))
        mz_pts = parse_master_zone(dev_cfg.get('master_zone')) if dev_cfg.get('master_zone_enabled') else None
        slots = worker.setdefault('stationary_slots', {})
        ops = []

        # Expire orphaned slots unseen beyond occlusion grace (45s once settled/triggered, 35s otherwise)
        for sk in [
            k for k, sl in slots.items()
            if (now_mono - sl.get('last_seen_mono', 0)) > (45.0 if (sl.get('triggered') or (sl.get('last_seen_mono', 0) - sl.get('first_seen_mono', sl.get('last_seen_mono', 0))) >= 20.0) else 35.0)
        ]:
            sl = slots.pop(sk, None)
            if sl and sl.get('triggered') and sl.get('alert_key'):
                ops.append(('clear', sl['alert_key'], now_ms))

        used_slots = set()
        for tid, tr in tracks.items():
            if mz_pts and not _bbox_in_master_zone(tr['bbox'], fw, fh, mz_pts):
                if tr.get('stand_triggered') and tr.get('stand_key'):
                    ops.append(('clear', tr['stand_key'], now_ms))
                    slots.pop(tr['stand_key'], None)
                    tr['stand_triggered'] = False
                tr['stand_since_ms'] = None
                tr['standing_sec'] = None
                tr['standing_min'] = None
                tr['standing_exceeded'] = False
                continue
            if tr.get('misses', 0) > 0:
                continue
            bx1, by1, bx2, by2 = tr['bbox']
            b_area = max(1.0, (bx2 - bx1) * (by2 - by1))
            if (b_area / frame_area) < 0.0012:
                continue
            cx, cy = tr['center']
            if zone_poly is not None:
                nx, ny = cx / max(1.0, fw), cy / max(1.0, fh)
                if not _point_in_polygon(nx, ny, zone_poly):
                    if tr.get('stand_triggered') and tr.get('stand_key'):
                        ops.append(('clear', tr['stand_key'], now_ms))
                        tr['stand_triggered'] = False
                    tr['stand_since_ms'] = None
                    tr['standing_sec'] = None
                    tr['standing_min'] = None
                    tr['standing_exceeded'] = False
                    continue

            diag = float(np.hypot(bx2 - bx1, by2 - by1))
            cur_vtype = tr.get('resolved_type', 'car')
            cur_plate = tr.get('plate') or tr.get('best_plate_candidate') or ''
            # Inherit stationary slot across track stitch / occlusion if newly seen (same class & no plate mismatch)
            if not tr.get('stand_since_ms'):
                best_sk, best_iou = None, 0.45
                for sk, sl in slots.items():
                    if sk in used_slots:
                        continue
                    if not Store._are_vtypes_compatible(cur_vtype, sl.get('vtype', 'car')):
                        continue
                    sl_plate = sl.get('last_plate') or ''
                    if cur_plate and sl_plate and not are_plates_similar_vc(cur_plate, sl_plate, allow_single_edit=True):
                        continue
                    iou_s = self._bbox_iou(tr['bbox'], sl['anchor_bbox'])
                    if iou_s >= best_iou:
                        best_iou, best_sk = iou_s, sk
                if best_sk is not None:
                    sl = slots[best_sk]
                    tr['stand_since_ms'] = sl['since_ms']
                    tr['stand_anchor_bbox'] = list(sl['anchor_bbox'])
                    tr['stand_anchor_center'] = list(sl['anchor_center'])
                    tr['stand_key'] = best_sk
                    tr['stand_triggered'] = bool(sl.get('triggered'))
                    tr['stand_last_db_mono'] = sl.get('last_db_mono', 0.0)
                    tr['stand_last_plate'] = sl.get('last_plate', '')
                else:
                    uid = f"stand:{stream}:{tid}:{int(now_ms)}"
                    tr['stand_since_ms'] = tr.get('first_ts', now_ms)
                    tr['stand_anchor_bbox'] = list(tr['bbox'])
                    tr['stand_anchor_center'] = list(tr['center'])
                    tr['stand_key'] = uid
                    tr['stand_triggered'] = False
                    tr['stand_last_db_mono'] = 0.0
                    tr['stand_last_plate'] = ''

            ax, ay = tr['stand_anchor_center']
            dist = float(np.hypot(cx - ax, cy - ay))
            iou_a = self._bbox_iou(tr['bbox'], tr['stand_anchor_bbox'])
            moved = (dist > max(26.0, 0.42 * diag)) and (iou_a < 0.32)
            if moved:
                if tr.get('stand_triggered') and tr.get('stand_key'):
                    ops.append(('clear', tr['stand_key'], now_ms))
                    slots.pop(tr['stand_key'], None)
                uid = f"stand:{stream}:{tid}:{int(now_ms)}"
                tr['stand_since_ms'] = now_ms
                tr['stand_anchor_bbox'] = list(tr['bbox'])
                tr['stand_anchor_center'] = list(tr['center'])
                tr['stand_key'] = uid
                tr['stand_triggered'] = False
                tr['stand_last_db_mono'] = 0.0
                tr['stand_last_plate'] = ''
                tr['standing_sec'] = 0.0
                tr['standing_min'] = 0.0
                tr['standing_exceeded'] = False
                continue

            # Update stationary slot anchor cleanly across occlusions
            skey = tr['stand_key']
            used_slots.add(skey)
            elapsed_ms = max(0, now_ms - tr['stand_since_ms'])
            elapsed_sec = round(elapsed_ms / 1000.0, 1)
            elapsed_min = round(elapsed_ms / 60000.0, 1)
            plate_now = cur_plate
            is_over = (tr.get('hits', 0) >= 2 and elapsed_ms >= limit_ms)
            tr['standing_sec'] = elapsed_sec
            tr['standing_min'] = elapsed_min
            tr['standing_exceeded'] = is_over

            prev_sl = slots.get(skey) or {}
            slots[skey] = {
                'anchor_bbox': list(tr['stand_anchor_bbox']),
                'anchor_center': list(tr['stand_anchor_center']),
                'since_ms': tr['stand_since_ms'],
                'first_seen_mono': prev_sl.get('first_seen_mono', now_mono),
                'last_seen_mono': now_mono,
                'triggered': is_over or tr.get('stand_triggered'),
                'alert_key': skey,
                'last_db_mono': tr.get('stand_last_db_mono', 0.0),
                'last_plate': plate_now or tr.get('stand_last_plate', ''),
                'vtype': cur_vtype,
                'tid': tid,
            }

            if is_over:
                need_upsert = (
                    (not tr.get('stand_triggered'))
                    or (plate_now and plate_now != tr.get('stand_last_plate'))
                    or (now_mono - tr.get('stand_last_db_mono', 0.0) >= 15.0)
                )
                if need_upsert:
                    tr['stand_triggered'] = True
                    tr['stand_last_db_mono'] = now_mono
                    tr['stand_last_plate'] = plate_now
                    slots[skey]['triggered'] = True
                    slots[skey]['last_db_mono'] = now_mono
                    slots[skey]['last_plate'] = plate_now
                    pdet = tr.get('best_plate_det') or {}
                    pbox_live = None
                    if plate_now:
                        if tr.get('best_plate_offset') is not None:
                            q_live = tr['best_plate_offset'] + np.array([bx1, by1], dtype=np.float64)
                            px_l, py_l, pw_l, ph_l = cv2.boundingRect(q_live.astype(np.int32))
                            if pw_l >= 10 and ph_l >= 6:
                                pbox_live = [px_l, py_l, pw_l, ph_l]
                        if pbox_live is None and pdet.get('bbox'):
                            pbox_live = list(pdet.get('bbox'))
                    ops.append((
                        'upsert', tid, skey, plate_now, cur_vtype,
                        elapsed_min, limit_min, tr['stand_since_ms'], now_ms,
                        list(tr['bbox']), pbox_live, tr.get('stand_best_plate_jpeg')
                    ))

        return ops

    @staticmethod
    def _live_plate_bbox(tr):
        """Return projected [x, y, w, h] plate box from track's cached offset or best_plate_det."""
        pdet = tr.get('best_plate_det') or {}
        if tr.get('best_plate_offset') is not None:
            bx1, by1 = tr['bbox'][0], tr['bbox'][1]
            q_live = tr['best_plate_offset'] + np.array([bx1, by1], dtype=np.float64)
            px_l, py_l, pw_l, ph_l = cv2.boundingRect(q_live.astype(np.int32))
            if pw_l >= 10 and ph_l >= 6:
                return [px_l, py_l, pw_l, ph_l]
        return list(pdet['bbox']) if pdet.get('bbox') else None

    def _update_reserved_zone_alerts(self, worker, stream, dev_cfg, tracks, frame_shape, now_mono, now_ms):
        """Detect wrong vehicle types parked inside configured reserved parking zones."""
        zones = [z for z in parse_reserved_zones((dev_cfg or {}).get('reserved_zones')) if z.get('enabled', True)]
        slots = worker.setdefault('reserved_slots', {})
        ops = []
        if not zones:
            for tr in tracks.values():
                tr['rz_violations'] = []
                for rz_st in (tr.get('rz_map') or {}).values():
                    if rz_st.get('triggered') and rz_st.get('alert_key'):
                        ops.append(('clear', rz_st['alert_key'], now_ms))
                tr['rz_map'] = {}
            for sk in list(slots.keys()):
                sl = slots.pop(sk, None)
                if sl and sl.get('triggered') and sl.get('alert_key'):
                    ops.append(('clear', sl['alert_key'], now_ms))
            return ops

        active_zids = {z['id'] for z in zones}
        fh, fw = frame_shape[:2]
        frame_area = max(1.0, float(fw * fh))

        # Expire orphaned zone slots past occlusion grace (150s if settled/triggered, 90s otherwise) or deleted zones
        for sk in [
            k for k, sl in slots.items()
            if (sl.get('zone_id') not in active_zids)
            or (now_mono - sl.get('last_seen_mono', 0)) > (150.0 if (sl.get('triggered') or (sl.get('last_seen_mono', 0) - sl.get('first_seen_mono', sl.get('last_seen_mono', 0))) >= 20.0) else 90.0)
        ]:
            sl = slots.pop(sk, None)
            if sl and sl.get('triggered') and sl.get('alert_key'):
                ops.append(('clear', sl['alert_key'], now_ms))

        used_slots = set()
        mz_pts = parse_master_zone((dev_cfg or {}).get('master_zone')) if (dev_cfg or {}).get('master_zone_enabled') else None
        for tid, tr in tracks.items():
            if mz_pts and not _bbox_in_master_zone(tr['bbox'], fw, fh, mz_pts):
                tr['rz_violations'] = []
                for rz_st in (tr.get('rz_map') or {}).values():
                    if rz_st.get('triggered') and rz_st.get('alert_key'):
                        ops.append(('clear', rz_st['alert_key'], now_ms))
                tr['rz_map'] = {}
                continue
            if tr.get('misses', 0) > 0:
                continue
            bx1, by1, bx2, by2 = tr['bbox']
            b_area = max(1.0, (bx2 - bx1) * (by2 - by1))
            if (b_area / frame_area) < 0.0012:
                tr['rz_violations'] = []
                continue
            cx, cy = tr['center']
            # Lower-chassis ground anchor reduces false triggers from overhead perspective box overhang
            nx = cx / max(1.0, fw)
            ny = (0.40 * cy + 0.60 * by2) / max(1.0, fh)
            diag = float(np.hypot(bx2 - bx1, by2 - by1))
            cur_vtype = tr.get('resolved_type', 'car')
            cur_plate = tr.get('plate') or tr.get('best_plate_candidate') or ''
            rz_map = tr.setdefault('rz_map', {})
            violations_hud = []

            # Clear deleted zones on existing tracks
            for stale_zid in [k for k in rz_map if k not in active_zids]:
                st_old = rz_map.pop(stale_zid, None)
                if st_old and st_old.get('triggered') and st_old.get('alert_key'):
                    ops.append(('clear', st_old['alert_key'], now_ms))

            for z in zones:
                zid = z['id']
                rz_poly = z.get('points') or _rect_to_poly(z['rect'])
                inside = _point_in_polygon(nx, ny, rz_poly)
                allowed_set = set(z['allowed_types'])

                if not inside or cur_vtype in allowed_set:
                    st_old = rz_map.pop(zid, None)
                    if st_old and st_old.get('triggered') and st_old.get('alert_key'):
                        ops.append(('clear', st_old['alert_key'], now_ms))
                        slots.pop(st_old['alert_key'], None)
                    continue

                # Vehicle type inside zone is NOT allowed
                st = rz_map.get(zid)
                if st is None:
                    best_sk, best_iou = None, 0.45
                    for sk, sl in slots.items():
                        if sk in used_slots or sl.get('zone_id') != zid:
                            continue
                        if not Store._are_vtypes_compatible(cur_vtype, sl.get('vtype', 'car')):
                            continue
                        sl_plate = sl.get('last_plate') or ''
                        if cur_plate and sl_plate and not are_plates_similar_vc(cur_plate, sl_plate, allow_single_edit=True):
                            continue
                        iou_s = self._bbox_iou(tr['bbox'], sl['anchor_bbox'])
                        if iou_s >= best_iou:
                            best_iou, best_sk = iou_s, sk
                    if best_sk is not None:
                        sl = slots[best_sk]
                        st = {
                            'since_ms': sl['since_ms'],
                            'anchor_bbox': list(sl['anchor_bbox']),
                            'anchor_center': list(sl['anchor_center']),
                            'alert_key': best_sk,
                            'triggered': bool(sl.get('triggered')),
                            'last_db_mono': sl.get('last_db_mono', 0.0),
                            'last_plate': sl.get('last_plate', ''),
                        }
                    else:
                        uid = f"rz:{stream}:{zid}:{tid}:{int(now_ms)}"
                        init_since = tr.get('first_ts', now_ms) if tr.get('hits', 0) <= 3 else now_ms
                        st = {
                            'since_ms': init_since,
                            'anchor_bbox': list(tr['bbox']),
                            'anchor_center': [cx, cy],
                            'alert_key': uid,
                            'triggered': False,
                            'last_db_mono': 0.0,
                            'last_plate': '',
                        }
                    rz_map[zid] = st

                ax, ay = st['anchor_center']
                dist = float(np.hypot(cx - ax, cy - ay))
                iou_a = self._bbox_iou(tr['bbox'], st['anchor_bbox'])
                moved = (dist > max(28.0, 0.45 * diag)) and (iou_a < 0.32)
                if moved:
                    if st.get('triggered') and st.get('alert_key'):
                        ops.append(('clear', st['alert_key'], now_ms))
                        slots.pop(st['alert_key'], None)
                    st['since_ms'] = now_ms
                    st['anchor_bbox'] = list(tr['bbox'])
                    st['anchor_center'] = [cx, cy]
                    st['alert_key'] = f"rz:{stream}:{zid}:{tid}:{int(now_ms)}"
                    st['triggered'] = False
                    st['last_db_mono'] = 0.0
                    st['last_plate'] = ''
                    continue

                skey = st['alert_key']
                used_slots.add(skey)
                elapsed_ms = max(0, now_ms - st['since_ms'])
                elapsed_sec = round(elapsed_ms / 1000.0, 1)
                grace_sec = int(z.get('grace_sec', 15) or 15)
                is_viol = (tr.get('hits', 0) >= 3 and elapsed_sec >= grace_sec)
                violations_hud.append({
                    'zone_id': zid,
                    'zone_name': z['name'],
                    'allowed_types': z['allowed_types'],
                    'violating': is_viol,
                    'elapsed_sec': elapsed_sec,
                })

                prev_sl = slots.get(skey) or {}
                slots[skey] = {
                    'zone_id': zid,
                    'anchor_bbox': list(st['anchor_bbox']),
                    'anchor_center': list(st['anchor_center']),
                    'since_ms': st['since_ms'],
                    'first_seen_mono': prev_sl.get('first_seen_mono', now_mono),
                    'last_seen_mono': now_mono,
                    'triggered': is_viol or st.get('triggered'),
                    'alert_key': skey,
                    'last_db_mono': st.get('last_db_mono', 0.0),
                    'last_plate': cur_plate or st.get('last_plate', ''),
                    'vtype': cur_vtype,
                    'tid': tid,
                }

                if is_viol:
                    need_upsert = (
                        (not st.get('triggered'))
                        or (cur_plate and cur_plate != st.get('last_plate'))
                        or (now_mono - st.get('last_db_mono', 0.0) >= 15.0)
                    )
                    if need_upsert:
                        st['triggered'] = True
                        st['last_db_mono'] = now_mono
                        st['last_plate'] = cur_plate
                        slots[skey]['triggered'] = True
                        slots[skey]['last_db_mono'] = now_mono
                        slots[skey]['last_plate'] = cur_plate
                        pbox_live = self._live_plate_bbox(tr) if cur_plate else None
                        ops.append((
                            'upsert', tid, skey, cur_plate, cur_vtype, z,
                            round(elapsed_sec / 60.0, 2), elapsed_sec,
                            st['since_ms'], now_ms, list(tr['bbox']), pbox_live,
                            tr.get('stand_best_plate_jpeg'),
                        ))

            tr['rz_violations'] = violations_hud

        return ops

    def alerts_sync_loop(self):
        """Periodically sync active multi-day long-stay alerts automatically across all cameras."""
        time.sleep(25.0)
        while True:
            try:
                cur_store = self.store
                if cur_store is not None:
                    rules_cfg = cur_store.rules()
                    dev_map = {d['stream']: d for d in cur_store.devices()}
                    with cur_store.lock:
                        existing_ls = {
                            r[0]: (int(r[1] or 0), bool(r[2]), bool(r[3]))
                            for r in cur_store.db.execute(
                                "SELECT track_key, updated_at, (photo IS NOT NULL), (plate_photo IS NOT NULL) "
                                "FROM vehicle_alerts WHERE alert_type='long_stay' AND status='active' AND track_key!=''"
                            ).fetchall()
                        }
                    res_breach = build_long_stay_vehicles(cur_store, lookback_days=30, status_filter='on_site', limit=100, sort_by='recent_breach')
                    res_dwell = build_long_stay_vehicles(cur_store, lookback_days=30, status_filter='on_site', limit=100, sort_by='dwell')
                    sync_items = {}
                    for it_ls in (res_breach.get('items', []) + res_dwell.get('items', [])):
                        if it_ls['track_key'] not in sync_items:
                            sync_items[it_ls['track_key']] = it_ls
                    now_sync_ms = int(time.time() * 1000)
                    for item in sync_items.values():
                        tkey = item['track_key']
                        prev_info = existing_ls.get(tkey)
                        if prev_info and (now_sync_ms - prev_info[0]) < 300000:
                            continue
                        st = item['entry_stream']
                        d_cfg = dev_map.get(st, {})
                        sid = item.get('entry_sighting_id')
                        ph = None if (prev_info and prev_info[1]) else (cur_store.sighting_photo(sid, 'photo') if sid else None)
                        pl = None if (prev_info and prev_info[2]) else (cur_store.sighting_photo(sid, 'plate') if sid else None)
                        lim_ls = item.get('limit_min', rules_cfg.get('long_stay_campus_min', 2880))
                        breach_ms = min(now_sync_ms, int(item.get('breach_at') or ((item.get('entry_at') or now_sync_ms) + float(lim_ls) * 60000)))
                        ar = cur_store.upsert_vehicle_alert(
                            alert_type='long_stay',
                            stream=st,
                            camera_name=item.get('entry_camera', st),
                            plate=item.get('plate', ''),
                            vehicle_type=item.get('vehicle_type', 'car'),
                            track_key=tkey,
                            status='active',
                            measured_val=item.get('dwell_min', 0.0),
                            limit_val=lim_ls,
                            peak_val=item.get('dwell_min', 0.0),
                            started_at=item.get('entry_at'),
                            triggered_at=breach_ms,
                            updated_at=now_sync_ms,
                            details={'dwell_text': item.get('dwell_text', ''), 'over_2_days': item.get('over_2_days', False)},
                            photo=ph,
                            plate_photo=pl,
                        )
                        if ar.get('is_new'):
                            self._dispatch_violation_email_async(ar, d_cfg, rules_cfg)
            except Exception as exc:
                print(f"[Long-Stay sync note] {exc}", flush=True)
            time.sleep(60.0)

    def _db_writer_loop(self):
        """Background worker that encodes JPEGs and commits SQLite writes without blocking camera inference."""
        while True:
            job = self._db_queue.get()
            try:
                self._execute_db_job(job)
            except Exception as err:
                print(f"[DB writer error] {job.get('stream', '?')}: {err}", flush=True)
            finally:
                self._db_queue.task_done()

    def _check_watchlist_sighting(self, plate, v_type, stream, dev_cfg, rules_cfg, ts_ms, ph_b, pl_b, sid=''):
        """Match a saved sighting plate against VIP Notify / Blocked watchlist with 5-minute per-camera cooldown."""
        if not plate or self.store is None:
            return
        dev_role = str((dev_cfg or {}).get('role') or '').lower()
        wl = self.store.match_watchlist_plate(plate, dev_role=dev_role)
        if not wl:
            return
        cooldown_s = 300.0  # 5-minute cooldown per watchlist entry + camera stream
        ckey = (wl['id'], str(stream or ''))
        now_m = time.monotonic()
        with self._watchlist_lock:
            prev_m = self._watchlist_cooldowns.get(ckey)
            if prev_m is not None and (now_m - prev_m) < cooldown_s:
                return
            self._watchlist_cooldowns[ckey] = now_m
            if len(self._watchlist_cooldowns) > 1000:
                cutoff_m = now_m - cooldown_s
                for kk in [k for k, tv in self._watchlist_cooldowns.items() if tv < cutoff_m]:
                    self._watchlist_cooldowns.pop(kk, None)

        cam_name = (dev_cfg or {}).get('name') or stream
        is_blk = (wl.get('list_type') == 'blocked')
        atype = 'watchlist_blocked' if is_blk else 'watchlist_notify'
        ts_val = int(ts_ms or time.time() * 1000)
        tkey = f"wl:{wl['id']}:{stream}:{ts_val}"
        self.store.record_watchlist_hit(wl['id'], ts_val, cam_name)
        ar = self.store.upsert_vehicle_alert(
            alert_type=atype,
            stream=stream,
            camera_name=cam_name,
            plate=plate,
            vehicle_type=v_type or 'car',
            track_key=tkey,
            status='active',
            measured_val=1.0,
            limit_val=1.0,
            peak_val=1.0,
            started_at=ts_val,
            triggered_at=ts_val,
            updated_at=ts_val,
            details={
                'watchlist_id': wl['id'],
                'list_type': wl['list_type'],
                'registered_plate': wl['plate'],
                'person_name': wl.get('person_name', ''),
                'reason': wl.get('reason', ''),
                'camera_scope': wl.get('camera_scope', 'all'),
                'email_to': wl.get('email_to', ''),
                'sighting_id': sid or '',
                'camera_role': dev_role,
            },
            photo=ph_b,
            plate_photo=pl_b,
        )
        self.store._bump_version('watchlist')
        if ar.get('is_new'):
            self._dispatch_violation_email_async(ar, dev_cfg, rules_cfg)

    def _execute_db_job(self, job):
        """Encode sighting/alert/crowd crops and persist all DB ops from a single scan job."""
        stream = job['stream']
        original = job['original']
        dev_cfg = job['dev_cfg']
        rules_cfg = job['rules_cfg']
        dev_name = job['dev_name']
        dev_gate_group = job['dev_gate_group']
        dedup_gap_ms = job['dedup_gap_ms']
        gate_dedup_ms = job['gate_dedup_ms']
        crowd_max_vehicles = job['crowd_max_vehicles']

        cached_jpegs = {}
        for tid, vbox, pbox in job['stale_crops']:
            ph_b, pl_b = self._encode_sighting_crops(original, vbox, pbox)
            if ph_b:
                cached_jpegs[tid] = (ph_b, pl_b)
        if cached_jpegs:
            with self.lock:
                tmap = self.workers.get(stream, {}).get('tracks', {})
                for tid, (ph_b, pl_b) in cached_jpegs.items():
                    if tid in tmap:
                        if pl_b:
                            tmap[tid]['stand_best_plate_jpeg'] = pl_b
                        if not tmap[tid].get('sighting_id'):
                            tmap[tid]['best_photo_jpeg'] = ph_b
                            tmap[tid]['best_plate_jpeg'] = pl_b

        awiros_plate_by_tid = {}
        dev_role_job = str((dev_cfg or {}).get('role') or '').lower()
        for sop in job['sighting_ops']:
            if sop[0] == 'insert':
                _, tid, plate, conf, ts_ms, vbox, pbox, ph_b, pl_b, v_type, pre_sid = sop
                if tid in cached_jpegs:
                    ph_b, pl_b = cached_jpegs[tid]
                elif ph_b is None and pbox is not None and original is not None:
                    ph_b, pl_b = self._encode_sighting_crops(original, vbox, pbox)
                if ph_b:
                    aw_changed = False
                    if pl_b and self.detector is not None and getattr(self.detector, 'awiros_ort', None) is not None:
                        aw_p, aw_c = self.detector.verify_indian_plate(pl_b, plate, conf)
                        if aw_p and aw_p != plate:
                            plate, conf = aw_p, aw_c
                            aw_changed = True
                            awiros_plate_by_tid[tid] = plate
                            v_type = self._reconcile_plate_vtype(
                                plate, v_type, dev_role=dev_role_job,
                                amb_has_text=False, amb_verified=(v_type == 'ambulance')
                            )
                        elif aw_p:
                            conf = max(float(conf or 0.0), float(aw_c or 0.0))
                            awiros_plate_by_tid[tid] = plate
                    sid = self.store.save_sighting(stream, plate, conf, ts_ms, ph_b, pl_b, v_type, sid=pre_sid)
                    try:
                        self._check_watchlist_sighting(plate, v_type, stream, dev_cfg, rules_cfg, ts_ms, ph_b, pl_b, sid=sid)
                    except Exception as wl_err:
                        print(f"[Watchlist check error] {stream}/{plate}: {wl_err}", flush=True)
                    with self.lock:
                        self.stats['sightings'] += 1
                        w_cur = self.workers.get(stream, {})
                        if aw_changed:
                            w_cur.setdefault('seen', {})[plate] = time.monotonic()
                        tr_cur = w_cur.get('tracks', {}).get(tid)
                        if tr_cur:
                            tr_cur['sighting_id'] = sid
                            if tid in awiros_plate_by_tid:
                                tr_cur['awiros_verified'] = True
                                if aw_changed:
                                    tr_cur['plate'] = plate
                                    tr_cur['sighting_plate'] = plate
                                    tr_cur['saved_plate'] = plate
                                    tr_cur['resolved_type'] = v_type
                                    tr_cur['sighting_vtype'] = v_type
                            if pl_b:
                                tr_cur['stand_best_plate_jpeg'] = pl_b
                            tr_cur['best_photo_jpeg'] = None
                            tr_cur['best_plate_jpeg'] = None
            elif sop[0] == 'update':
                _, tid, sid, plate, v_type, conf = sop
                with self.lock:
                    tr_u = self.workers.get(stream, {}).get('tracks', {}).get(tid)
                    aw_locked_plate = tr_u.get('sighting_plate') if (tr_u and tr_u.get('awiros_verified')) else None
                if aw_locked_plate:
                    plate = aw_locked_plate
                self.store.update_sighting(sid, plate=plate, vehicle_type=v_type, confidence=conf)
            elif sop[0] == 'insert_orphan':
                _, plate, conf, ts_ms, vbox, pbox, v_type, pre_sid = sop
                ph_b, pl_b = self._encode_sighting_crops(original, vbox, pbox)
                if ph_b:
                    if pl_b and self.detector is not None and getattr(self.detector, 'awiros_ort', None) is not None:
                        aw_p, aw_c = self.detector.verify_indian_plate(pl_b, plate, conf)
                        if aw_p and aw_p != plate:
                            plate, conf = aw_p, aw_c
                            v_type = self._reconcile_plate_vtype(
                                plate, v_type, dev_role=dev_role_job,
                                amb_has_text=False, amb_verified=(v_type == 'ambulance')
                            )
                        elif aw_p:
                            conf = max(float(conf or 0.0), float(aw_c or 0.0))
                    sid_o = self.store.save_sighting(stream, plate, conf, ts_ms, ph_b, pl_b, v_type, sid=pre_sid)
                    try:
                        self._check_watchlist_sighting(plate, v_type, stream, dev_cfg, rules_cfg, ts_ms, ph_b, pl_b, sid=sid_o)
                    except Exception as wl_err:
                        print(f"[Watchlist check error] {stream}/{plate}: {wl_err}", flush=True)
                    with self.lock:
                        self.stats['sightings'] += 1

        pre_vc_ids = job.get('pre_vc_ids') or {}
        for op in job['track_db_ops']:
            if op[0] == 'insert':
                _, tid, direction, v_type, plate, conf, first_ts, coactive = op[:8]
                if tid in awiros_plate_by_tid:
                    plate = awiros_plate_by_tid[tid]
                vbox_op, pbox_op = op[8:10] if len(op) >= 10 else (None, None)
                pre_vc_id = op[10] if len(op) >= 11 else pre_vc_ids.get(tid)
                ph_b, pl_b = self._encode_alert_crops(original, vbox_op, pbox_op) if vbox_op else (None, None)
                row_id, _ = self.store.record_vehicle_count(
                    stream, direction, v_type, plate, tid, conf, first_ts,
                    dedup_gap_ms=dedup_gap_ms, gate_group=dev_gate_group, gate_dedup_ms=gate_dedup_ms,
                    coactive_plates=coactive, photo=ph_b, plate_photo=pl_b, eid=pre_vc_id
                )
                if row_id and pre_vc_id and row_id != pre_vc_id:
                    if len(self._vc_alias) > 2000:
                        self._vc_alias.clear()
                    self._vc_alias[pre_vc_id] = row_id
                    with self.lock:
                        tr_m = self.workers.get(stream, {}).get('tracks', {}).get(tid)
                        if tr_m and tr_m.get('db_id') == pre_vc_id:
                            tr_m['db_id'] = row_id
            elif op[0] == 'update':
                _, tid, row_id, v_type, plate, conf, coactive = op[:7]
                if tid in awiros_plate_by_tid:
                    plate = awiros_plate_by_tid[tid]
                vbox_op, pbox_op = op[7:9] if len(op) >= 9 else (None, None)
                eff_id = self._vc_alias.get(row_id, row_id)
                ph_b, pl_b = self._encode_alert_crops(original, vbox_op, pbox_op) if vbox_op else (None, None)
                new_id = self.store.update_vehicle_count(
                    eff_id, v_type, plate, dedup_gap_ms=dedup_gap_ms, gate_dedup_ms=gate_dedup_ms,
                    confidence=conf, coactive_plates=coactive, photo=ph_b, plate_photo=pl_b
                )
                if new_id and new_id != eff_id:
                    self._vc_alias[row_id] = new_id
                    self._vc_alias[eff_id] = new_id
                    with self.lock:
                        tr_m = self.workers.get(stream, {}).get('tracks', {}).get(tid)
                        if tr_m:
                            tr_m['db_id'] = new_id
            elif op[0] == 'photo_upgrade':
                _, tid, row_id, first_ts, vbox_op, pbox_op = op
                eff_id = self._vc_alias.get(row_id, row_id)
                ph_b, pl_b = self._encode_alert_crops(original, vbox_op, pbox_op)
                if ph_b:
                    self.store.save_vehicle_count_photo(eff_id, first_ts, ph_b, pl_b)
            elif op[0] == 'insert_orphan_vc':
                _, direction, v_type, plate, conf, ts_ms, pre_vc_id = op
                self.store.record_vehicle_count(
                    stream, direction, v_type, plate, None, conf, ts_ms,
                    dedup_gap_ms=dedup_gap_ms, gate_group=dev_gate_group, gate_dedup_ms=gate_dedup_ms,
                    eid=pre_vc_id
                )

        for sop_st in job['standing_ops']:
            if sop_st[0] == 'clear':
                _, skey, end_ms = sop_st
                self.store.resolve_vehicle_alert(track_key=skey, alert_type='standing', status='cleared', ended_at=end_ms)
            elif sop_st[0] == 'upsert':
                _, tid_s, skey, plate_s, vtype_s, el_min, lim_min, st_ms, u_ms, vbox_s, pbox_s, pl_cached = sop_st
                ph_b, pl_b = self._encode_alert_crops(original, vbox_s, pbox_s)
                if pl_b is None and pl_cached:
                    pl_b = pl_cached
                cap_mode = 'plate_and_car' if (plate_s or pl_b) else 'car_only'
                ar = self.store.upsert_vehicle_alert(
                    alert_type='standing',
                    stream=stream,
                    camera_name=dev_cfg.get('name', stream),
                    plate=plate_s,
                    vehicle_type=vtype_s,
                    track_key=skey,
                    status='active',
                    measured_val=el_min,
                    limit_val=lim_min,
                    peak_val=el_min,
                    started_at=st_ms,
                    triggered_at=st_ms + int(lim_min * 60000),
                    updated_at=u_ms,
                    details={
                        'zone': dev_cfg.get('standing_zone') or 'full_frame',
                        'email_to': dev_cfg.get('standing_email_to', ''),
                        'track_id': tid_s,
                        'capture_mode': cap_mode,
                    },
                    photo=ph_b,
                    plate_photo=pl_b,
                )
                if ar.get('is_new'):
                    self._dispatch_violation_email_async(ar, dev_cfg, rules_cfg)

        for zop in job['zone_ops']:
            if zop[0] == 'clear':
                _, zkey, end_ms = zop
                self.store.resolve_vehicle_alert(track_key=zkey, alert_type='zone_violation', status='cleared', ended_at=end_ms)
            elif zop[0] == 'upsert':
                _, tid_z, zkey, plate_z, vtype_z, zcfg, el_min_z, el_sec_z, st_ms_z, u_ms_z, vbox_z, pbox_z, pl_cached_z = zop
                ph_b, pl_b = self._encode_alert_crops(original, vbox_z, pbox_z)
                if pl_b is None and pl_cached_z:
                    pl_b = pl_cached_z
                cap_mode = 'plate_and_car' if (plate_z or pl_b) else 'car_only'
                grace_s = int(zcfg.get('grace_sec', 15) or 15)
                ar_z = self.store.upsert_vehicle_alert(
                    alert_type='zone_violation',
                    stream=stream,
                    camera_name=dev_cfg.get('name', stream),
                    plate=plate_z,
                    vehicle_type=vtype_z,
                    track_key=zkey,
                    status='active',
                    measured_val=el_min_z,
                    limit_val=float(grace_s),
                    peak_val=el_sec_z,
                    started_at=st_ms_z,
                    triggered_at=st_ms_z + grace_s * 1000,
                    updated_at=u_ms_z,
                    details={
                        'zone_id': zcfg['id'],
                        'zone_name': zcfg['name'],
                        'allowed_types': list(zcfg['allowed_types']),
                        'detected_type': vtype_z,
                        'grace_sec': grace_s,
                        'elapsed_sec': el_sec_z,
                        'rect': list(zcfg['rect']),
                        'points': list(zcfg.get('points') or _rect_to_poly(zcfg['rect'])),
                        'email_to': zcfg.get('email_to', ''),
                        'track_id': tid_z,
                        'capture_mode': cap_mode,
                    },
                    photo=ph_b,
                    plate_photo=pl_b,
                )
                if ar_z.get('is_new'):
                    self._dispatch_violation_email_async(ar_z, dev_cfg, rules_cfg)

        crowd_op = job['crowd_op']
        if crowd_op:
            op_kind = crowd_op[0]
            if op_kind == 'insert':
                _, eid, cnt, thr, dur_s, bd, ts_ms = crowd_op
                snap_b = self._encode_crowd_snapshot(
                    original, job['hud_vehicles'], job['hud_detections'], {'count': cnt, 'threshold': thr}
                )
                self.store.save_overcrowding_event(
                    stream, dev_name, cnt, thr, dur_s, bd, ts_ms, snapshot=snap_b, eid=eid
                )
                self._dispatch_crowd_email_async(
                    eid, dev_name, stream, cnt, thr, dur_s, bd, ts_ms, snap_b, dev_cfg, rules_cfg
                )
            elif op_kind == 'update':
                _, eid, cnt, peak_c, dur_s, bd, is_peak = crowd_op
                snap_b = self._encode_crowd_snapshot(
                    original, job['hud_vehicles'], job['hud_detections'], {'count': cnt, 'threshold': crowd_max_vehicles}
                ) if is_peak else None
                self.store.update_overcrowding_event(
                    eid, vehicle_count=cnt, peak_count=peak_c, duration_sec=dur_s,
                    breakdown=bd, snapshot=snap_b
                )
            elif op_kind == 'resolve':
                _, eid, cnt, peak_c, dur_s, bd, res_ms = crowd_op
                self.store.update_overcrowding_event(
                    eid, vehicle_count=cnt, peak_count=peak_c, duration_sec=dur_s,
                    breakdown=bd, resolved_ts=res_ms, status='resolved'
                )

    def _pick_next_infer_item(self, dev_map):
        """Claim the highest-priority eligible camera stream (gate cameras ahead of checkpoints) atomically."""
        now = time.monotonic()
        def _needs_veh_scan(dc):
            return bool(
                dc.get('anpr', True)
                or dc.get('crowd_detection', False)
                or dc.get('standing_enabled', False)
                or dc.get('speed_enabled', False)
                or any(z.get('enabled', True) for z in parse_reserved_zones(dc.get('reserved_zones')))
            )

        with self.lock:
            candidates = [(stream, w.get('latest'), w) for stream, w in self.workers.items()]

        with self._infer_sched_lock:
            best = None
            best_key = None
            for stream, latest, w in candidates:
                if stream in self._in_flight_streams or not latest:
                    continue
                dc = dev_map.get(stream, {})
                if not _needs_veh_scan(dc):
                    continue
                if self._last_infer_frame.get(stream) == latest[1]:
                    continue
                role_s = str(dc.get('role') or 'checkpoint').lower()
                is_gate = role_s in COUNTABLE_ROLE_DIRECTION and bool(dc.get('anpr', True))
                min_gap = 0.12 if is_gate else 0.35
                last_t = self._last_infer_time.get(stream, 0.0)
                if (now - last_t) < min_gap:
                    continue
                prio = 0 if is_gate else 1
                sort_k = (prio, last_t)
                if best_key is None or sort_k < best_key:
                    best_key = sort_k
                    best = (stream, latest, w)
            if best is None:
                return None
            stream, latest, _ = best
            self._in_flight_streams.add(stream)
            self._last_infer_frame[stream] = latest[1]
            self._last_infer_time[stream] = now
            return best

    def infer_loop(self, worker_idx=0):
        while True:
            dev_map = {d['stream']: d for d in self.store.devices()}
            picked = self._pick_next_infer_item(dev_map)
            if picked is None:
                time.sleep(0.02)
                continue
            stream, (original, captured), worker = picked
            try:
                detector = self.ensure_detector()
                if detector is None:
                    time.sleep(1)
                    continue
                rules_cfg = self.store.rules()
                dedup_gap_ms = rules_cfg.get('visit_gap_min', 30) * 60000
                gate_dedup_ms = rules_cfg.get('gate_dedup_s', 15) * 1000
                crowd_max_vehicles = int(rules_cfg.get('crowd_max_vehicles', 5))
                crowd_min_seconds = int(rules_cfg.get('crowd_min_seconds', 0))

                frame = original.copy()
                dev_cfg = dev_map.get(stream, {})
                dev_anpr = bool(dev_cfg.get('anpr', True))
                dev_crowd = bool(dev_cfg.get('crowd_detection', False))
                dev_name = dev_cfg.get('name', stream)
                dev_master_zone_pts = parse_master_zone(dev_cfg.get('master_zone')) if dev_cfg.get('master_zone_enabled') else None
                with self.lock:
                    skip_bboxes = [
                        tr['bbox'] for tr in worker.get('tracks', {}).values()
                        if tr.get('plate_locked') and tr.get('misses', 0) == 0 and (tr.get('hits', 0) % 5 != 0)
                    ] if dev_anpr else None

                scan_start = time.monotonic()
                detections, vehicles = detector.scan(
                    frame,
                    skip_bboxes=skip_bboxes,
                    run_anpr=dev_anpr,
                    include_coco_vehicles=True,
                    master_zone_pts=dev_master_zone_pts,
                )
                scan_ms = (time.monotonic() - scan_start) * 1000
                scan_night = bool(getattr(getattr(detector, '_tls', None), 'last_scan_night', getattr(detector, 'last_scan_night', False)))

                now = time.monotonic()
                now_ms = int(time.time() * 1000)
                stale_crops = []
                sighting_ops = []
                hud_vehicles = []
                hud_detections = []
                retired_list = []

                with self.lock:
                    worker['seen'] = {p: ts for p, ts in worker['seen'].items() if now - ts < 45}
                    worker['pending'] = {p: i for p, i in worker['pending'].items() if now - i['last'] < 20}

                    dev_role = (dev_cfg.get('role') or 'checkpoint').lower()
                    dev_count_enabled = bool(dev_cfg.get('count_enabled', True))
                    dev_gate_group = dev_cfg.get('gate_group', '')
                    track_db_ops = self._update_tracks_and_collect_ops(
                        worker, stream, dev_role, dev_count_enabled,
                        vehicles, detections, frame.shape, now, now_ms,
                        night_mode=scan_night,
                        crowd_enabled=dev_crowd,
                        master_zone_pts=dev_master_zone_pts,
                        retired_out=retired_list,
                    )
                    in_frame = (worker.get('live_counts') or {}).get('in_frame') or Store._empty_vtype_bucket()
                    tracks = worker.get('tracks', {})
                    standing_ops = self._update_standing_alerts(
                        worker, stream, dev_cfg, tracks, frame.shape, now, now_ms, rules_cfg
                    )
                    zone_ops = self._update_reserved_zone_alerts(
                        worker, stream, dev_cfg, tracks, frame.shape, now, now_ms
                    )
                    crowd_op, crowd_active = self._evaluate_overcrowding(
                        worker, in_frame, dev_crowd, crowd_max_vehicles, crowd_min_seconds, now, now_ms
                    )
                    if crowd_op and crowd_op[0] == 'insert':
                        _, cnt_c, thr_c, dur_c, bd_c, ts_c = crowd_op
                        pre_cid = uuid.uuid4().hex
                        worker['crowd_state']['event_id'] = pre_cid
                        crowd_op = ('insert', pre_cid, cnt_c, thr_c, dur_c, bd_c, ts_c)

                    visible_plates = {
                        tid: tr['plate'] for tid, tr in tracks.items()
                        if tr.get('plate') and tr.get('misses', 0) == 0
                    }
                    fresh_plate_tids = {det['_tid'] for det in detections if '_tid' in det}

                    for tid, tr in tracks.items():
                        if dev_master_zone_pts and not _bbox_in_master_zone(tr['bbox'], frame.shape[1], frame.shape[0], dev_master_zone_pts):
                            continue
                        if dev_anpr and tr.get('best_crop_stale') and tr.get('best_plate_det') and not tr.get('sighting_id'):
                            stale_crops.append((tid, tr['bbox'], tr['best_plate_det']['bbox']))
                            tr['best_crop_stale'] = False
                        visible_hud = (tr['misses'] == 0) or (tr['misses'] == 1 and tr['hits'] >= 3 and not tr.get('last_edge_clipped', False))
                        if visible_hud and (tr['hits'] >= 2 or tr['best_score'] >= 0.42):
                            pdet_tr = tr.get('best_plate_det') or {}
                            hud_vehicles.append({
                                'tid': tid,
                                'bbox': tr['bbox'],
                                'name': tr.get('resolved_type', 'car'),
                                'score': tr['best_score'],
                                'plate': tr.get('plate') or tr.get('best_plate_candidate') or '',
                                'pbox': pdet_tr.get('bbox'),
                                'standing_sec': tr.get('standing_sec'),
                                'standing_min': tr.get('standing_min'),
                                'standing_exceeded': bool(tr.get('standing_exceeded')),
                                'rz_violations': list(tr.get('rz_violations') or ()),
                            })
                            if dev_anpr and tid not in fresh_plate_tids and tr.get('plate_locked') and tr.get('plate') and tr.get('best_plate_offset') is not None:
                                tx1, ty1 = tr['bbox'][0], tr['bbox'][1]
                                quad = tr['best_plate_offset'] + np.array([tx1, ty1], dtype=np.float64)
                                xb, yb, wb, hb = cv2.boundingRect(quad.astype(np.int32))
                                hud_detections.append({
                                    'plate': tr['plate'],
                                    'quad': quad,
                                    'bbox': [xb, yb, wb, hb]
                                })

                        can_save_miss = (tr['misses'] == 0) or (tr['misses'] == 1 and tr.get('best_photo_jpeg') is not None)
                        if dev_anpr and tr.get('plate_confirmed') and tr.get('plate') and can_save_miss:
                            plate = tr['plate']
                            v_type = self._reconcile_plate_vtype(
                                plate, tr.get('resolved_type', 'car'),
                                dev_role=dev_role,
                                amb_has_text=bool(tr.get('amb_has_text')),
                                amb_verified=bool(tr.get('amb_verified')),
                            )
                            tr['resolved_type'] = v_type
                            coactive = {p for o_tid, p in visible_plates.items() if o_tid != tid}
                            best_det = tr.get('best_plate_det') or {}
                            det_score = float(best_det.get('score', tr['best_score']))
                            best_ocr = float(best_det.get('ocr_conf', 0.0))
                            pb_d = best_det.get('bbox') or [0, 0, 0, 0]
                            pw_d = pb_d[2] if len(pb_d) >= 3 else 0
                            ready_for_sighting = (tr['hits'] >= 2) or (best_ocr >= 0.85 and pw_d >= 70)
                            if ready_for_sighting and not tr.get('sighting_id') and not tr.get('sighting_suppressed'):
                                seen_match = next(
                                    (sp for sp in worker['seen'] if sp not in coactive and are_plates_similar_vc(sp, plate, allow_single_edit=False)),
                                    None
                                )
                                if seen_match:
                                    worker['seen'][seen_match] = now
                                    tr['sighting_suppressed'] = True
                                else:
                                    pre_sid = uuid.uuid4().hex
                                    worker['seen'][plate] = now
                                    tr['sighting_id'] = pre_sid
                                    tr['sighting_plate'] = plate
                                    tr['sighting_vtype'] = v_type
                                    sighting_ops.append((
                                        'insert', tid, plate, det_score, now_ms,
                                        tr['bbox'], best_det.get('bbox'),
                                        tr.get('best_photo_jpeg'), tr.get('best_plate_jpeg'), v_type, pre_sid
                                    ))
                            elif tr.get('sighting_id') and (plate != tr.get('sighting_plate') or v_type != tr.get('sighting_vtype')):
                                worker['seen'][plate] = now
                                tr['sighting_plate'] = plate
                                tr['sighting_vtype'] = v_type
                                sighting_ops.append(('update', tid, tr['sighting_id'], plate, v_type, det_score))

                    # Flush sightings on retired tracks that exited before misses==0 / 2nd hit ran
                    if dev_anpr and retired_list:
                        for r_tid, rtr in retired_list:
                            if rtr.get('sighting_id') or rtr.get('sighting_suppressed'):
                                continue
                            r_plate = rtr.get('plate')
                            bdet_r = rtr.get('best_plate_det') or {}
                            if not r_plate and rtr.get('best_plate_candidate'):
                                if float(bdet_r.get('ocr_conf', 0.0)) >= 0.80 and STRICT_RE.match(str(rtr['best_plate_candidate']).lower()):
                                    r_plate = rtr['best_plate_candidate']
                            if not r_plate or not rtr.get('best_photo_jpeg'):
                                continue
                            seen_r = next(
                                (sp for sp in worker['seen'] if sp not in visible_plates.values() and are_plates_similar_vc(sp, r_plate, allow_single_edit=False)),
                                None
                            )
                            if seen_r:
                                worker['seen'][seen_r] = now
                                rtr['sighting_suppressed'] = True
                                continue
                            pre_sid_r = uuid.uuid4().hex
                            worker['seen'][r_plate] = now
                            rtr['sighting_id'] = pre_sid_r
                            v_type_r = self._reconcile_plate_vtype(
                                r_plate, rtr.get('resolved_type', 'car'),
                                dev_role=dev_role,
                                amb_has_text=bool(rtr.get('amb_has_text')),
                                amb_verified=bool(rtr.get('amb_verified')),
                            )
                            rtr['resolved_type'] = v_type_r
                            rtr['sighting_plate'] = r_plate
                            rtr['sighting_vtype'] = v_type_r
                            sighting_ops.append((
                                'insert', r_tid, r_plate, float(bdet_r.get('score', rtr['best_score'])), rtr.get('first_ts', now_ms),
                                rtr['bbox'], bdet_r.get('bbox'),
                                rtr.get('best_photo_jpeg'), rtr.get('best_plate_jpeg'), v_type_r, pre_sid_r
                            ))

                    # Display track consensus plate on live HUD detections + fallback for rare unboxed orphan plates
                    for det in (detections if dev_anpr else ()):
                        tid_m = det.get('_tid')
                        disp_plate = det['plate']
                        if tid_m in tracks and tracks[tid_m].get('plate'):
                            disp_plate = tracks[tid_m]['plate']
                        hud_detections.append({
                            'plate': disp_plate,
                            'quad': det['quad'],
                            'bbox': det['bbox']
                        })
                        if tid_m is not None:
                            continue

                        center = det['quad'].mean(axis=0)
                        can_plate = self.canonical(worker, det['plate'], det.get('ocr_conf', det['score']), center=center)
                        seen_orph = next(
                            (sp for sp in worker['seen'] if sp not in visible_plates.values() and are_plates_similar_vc(sp, can_plate, allow_single_edit=False)),
                            None
                        )
                        if seen_orph:
                            worker['seen'][seen_orph] = now
                            continue
                        pend_key = next(
                            (pk for pk in worker['pending'] if are_plates_similar_vc(pk, can_plate, allow_single_edit=True)),
                            can_plate
                        )
                        previous = worker['pending'].get(pend_key)
                        sightings = (previous['count'] if previous else 0) + 1
                        cands = (previous.get('candidates') if previous else {}) or {can_plate: det.get('ocr_conf', det['score'])}
                        cands[det['plate']] = cands.get(det['plate'], 0.0) + det.get('ocr_conf', det['score'])
                        worker['pending'][pend_key] = {'count': sightings, 'center': center, 'last': now, 'candidates': cands}
                        ocr_conf = det.get('ocr_conf', 0.0)
                        if sightings < 2 and ocr_conf < 0.85:
                            continue
                        worker['seen'][can_plate] = now
                        pre_sid_o = uuid.uuid4().hex
                        ov_type = self._reconcile_plate_vtype(
                            can_plate, det.get('vehicle_name'),
                            dev_role=dev_role,
                            amb_has_text=bool(det.get('amb_has_text')),
                            amb_verified=bool(det.get('amb_verified')),
                        )
                        sighting_ops.append((
                            'insert_orphan', can_plate, det['score'], now_ms,
                            det.get('vehicle_bbox'), det['bbox'], ov_type, pre_sid_o
                        ))
                        if dev_role in COUNTABLE_ROLE_DIRECTION and dev_count_enabled:
                            track_db_ops.append((
                                'insert_orphan_vc', COUNTABLE_ROLE_DIRECTION[dev_role],
                                ov_type, can_plate, det['score'], now_ms, uuid.uuid4().hex
                            ))

                    worker['meta'].update(
                        scan_ms=round(scan_ms, 1),
                        plates=len(hud_detections),
                        vehicles_in_frame=int(in_frame.get('total', 0)),
                        crowd_detection=dev_crowd,
                        crowd_active=bool(crowd_active),
                        crowd_threshold=crowd_max_vehicles,
                        frame_age_ms=round((time.monotonic() - captured) * 1000)
                    )
                    if stream in self.workers:
                        worker['active_boxes'] = (hud_vehicles, hud_detections)
                        worker['scan_seq'] = worker.get('scan_seq', 0) + 1
                    self.stats['scans'] += 1

                if stale_crops or sighting_ops or track_db_ops or standing_ops or zone_ops or crowd_op:
                    retired_map = worker.get('retired_tracks', {})
                    pre_vc_ids = {
                        op[1]: (tracks.get(op[1]) or retired_map.get(op[1]) or {}).get('db_id')
                        for op in track_db_ops if op[0] == 'insert'
                    }
                    db_job = {
                        'stream': stream,
                        'original': original,
                        'dev_cfg': dev_cfg,
                        'rules_cfg': rules_cfg,
                        'dev_name': dev_name,
                        'dev_gate_group': dev_gate_group,
                        'dedup_gap_ms': dedup_gap_ms,
                        'gate_dedup_ms': gate_dedup_ms,
                        'crowd_max_vehicles': crowd_max_vehicles,
                        'stale_crops': stale_crops,
                        'sighting_ops': sighting_ops,
                        'track_db_ops': track_db_ops,
                        'pre_vc_ids': pre_vc_ids,
                        'standing_ops': standing_ops,
                        'zone_ops': zone_ops,
                        'crowd_op': crowd_op,
                        'hud_vehicles': hud_vehicles if crowd_op else [],
                        'hud_detections': hud_detections if crowd_op else [],
                    }
                    try:
                        self._db_queue.put_nowait(db_job)
                    except queue.Full:
                        self._execute_db_job(db_job)
            except Exception as err:
                print(f"[ANPR error] {stream}: {err}", flush=True)
                with self.lock:
                    worker['meta']['error'] = 'ANPR inference error'
                time.sleep(0.5)
            finally:
                with self._infer_sched_lock:
                    self._in_flight_streams.discard(stream)
    def objects_loop(self):
        while True:
            try:
                for base in OBJECTS_URLS:
                    cursor = self.obj_cursors.get(base, 0)
                    result = http_json(f'{base}/events?after={cursor}', timeout=10)
                    for event in result.get('events', []):
                        self.obj_cursors[base] = max(cursor, event.get('id', 0))
                        counts = event.get('counts') or {}
                        if counts.get('vehicle', 0) > 0:
                            self.store.save_passage(event.get('stream', 'unknown'), counts['vehicle'], int(event.get('ts') or time.time() * 1000))
                            self.stats['passages'] += 1
                self.stats['error'] = None
            except Exception as error:
                self.stats['error'] = str(error)[:160]
            time.sleep(2)
    def state(self):
        with self.lock:
            workers = {s: {'jpeg': (w.get('jpeg') is not None or w.get('raw_jpeg') is not None), **w['meta']} for s, w in self.workers.items()}
        return {'running': True, 'model': 'PP-OCRv3 + CRNN' if self.detector else 'loading',
                'model_error': self.detector_error, 'workers': workers, 'objects_backends': len(OBJECTS_URLS), **self.stats}

    def get_feed_mode(self):
        global CURRENT_FEED_MODE
        return CURRENT_FEED_MODE

    def set_feed_mode(self, mode=None):
        global CURRENT_FEED_MODE, DB_PATH
        if not mode:
            mode = 'demo' if CURRENT_FEED_MODE == 'live' else 'live'
        mode = 'demo' if str(mode).lower() == 'demo' else 'live'
        
        if mode == CURRENT_FEED_MODE:
            return {'ok': True, 'mode': mode, 'active_db': os.path.basename(DB_PATH)}
            
        print(f"[VEHICLE TRACKER] Switching feed mode: {CURRENT_FEED_MODE} -> {mode}")
        CURRENT_FEED_MODE = mode
        
        try:
            with open(MODE_STATE_FILE, 'w') as f:
                json.dump({'mode': mode}, f)
        except Exception:
            pass
            
        old_store = self.store
        if mode == 'demo':
            DB_PATH = DEMO_DB_PATH
            new_store = Store(DEMO_DB_PATH)
            if len(new_store.devices()) == 0:
                for d in old_store.devices():
                    new_store.add_device(
                        d['stream'], d['name'], d['role'], d.get('anpr', 1), d.get('url', ''),
                        gate_group=d.get('gate_group', ''),
                        count_enabled=d.get('count_enabled', True),
                        crowd_detection=d.get('crowd_detection', False),
                        standing_enabled=d.get('standing_enabled', False),
                        standing_limit_min=d.get('standing_limit_min'),
                        standing_zone=d.get('standing_zone', ''),
                        speed_enabled=d.get('speed_enabled', False),
                        speed_limit_kmh=d.get('speed_limit_kmh'),
                        speed_calib=d.get('speed_calib', ''),
                        reserved_zones=d.get('reserved_zones', []),
                        master_zone_enabled=d.get('master_zone_enabled', False),
                        master_zone=d.get('master_zone', ''),
                    )
            self.store = new_store
            Handler.store = new_store
        else:
            DB_PATH = LIVE_DB_PATH
            new_store = Store(LIVE_DB_PATH)
            self.store = new_store
            Handler.store = new_store
        if old_store is not None and old_store is not new_store:
            old_store.close()

        with self.lock:
            self.generation += 1
            for s, w in self.workers.items():
                w['running'] = False
            self.workers.clear()
            self.lock.notify_all()

        time.sleep(0.15)
        self.sync()
        return {'ok': True, 'mode': mode, 'active_db': os.path.basename(DB_PATH)}
class Handler(BaseHTTPRequestHandler):
    store = None
    engine = None
    def log_message(self, *args):
        pass
    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS, PUT, DELETE, PATCH')
        self.send_header('Access-Control-Allow-Headers', '*')
        self.end_headers()
    def _send_json_bytes(self, status, raw_bytes, gz_bytes=None):
        accept_enc = self.headers.get('Accept-Encoding', '') if self.headers else ''
        use_gzip = ('gzip' in accept_enc.lower()) and (len(raw_bytes) >= 512)
        if use_gzip:
            body = gz_bytes if gz_bytes is not None else gzip.compress(raw_bytes, compresslevel=5)
        else:
            body = raw_bytes
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        if use_gzip:
            self.send_header('Content-Encoding', 'gzip')
        self.send_header('Vary', 'Accept-Encoding')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)
    def send_json(self, status, data):
        raw = json.dumps(data, separators=(',', ':')).encode('utf-8')
        return self._send_json_bytes(status, raw)
    def send_cached_json(self, cache_key, ver_keys, build_fn, is_heavy=False, fresh=False):
        bundle = self.store._cached_fetch(
            cache_key,
            ver_keys,
            build_fn,
            max_age_on_clean=15.0 if is_heavy else 3.0,
            min_fresh_on_dirty=12.0 if is_heavy else 2.0,
            swr_max_age=30.0 if is_heavy else 4.0,
            force_refresh=fresh,
        )
        return self._send_json_bytes(200, bundle['raw'], bundle.get('gz'))
    def authorized(self):
        if not KEY:
            return True
        header_key = self.headers.get('X-Local-Vision-Key', '')
        if header_key and hmac.compare_digest(header_key, KEY):
            return True
        # Allow requests from browser / same network / localhost
        origin = self.headers.get('Origin', '')
        referer = self.headers.get('Referer', '')
        sec_fetch = self.headers.get('Sec-Fetch-Mode', '')
        if sec_fetch in ('cors', 'navigate', 'no-cors', 'same-origin') or origin or referer or self.client_address[0] in ('127.0.0.1', '::1', '172.17.0.1'):
            return True
        return False
    def body(self):
        size = int(self.headers.get('Content-Length', '0'))
        if size > 1024 * 1024:
            raise ValueError('Request too large')
        return json.loads(self.rfile.read(size) or b'{}')
    def do_GET(self):
        parsed = urlparse(self.path)
        path_str = parsed.path
        if path_str.startswith('/api'):
            path_str = path_str[4:] or '/'
        query = parse_qs(parsed.query)
        try:
            if path_str == '/health':
                return self.send_json(200, {'ok': True})
            if path_str in ('/feed-source', '/api/feed-source'):
                return self.send_json(200, {
                    'mode': self.engine.get_feed_mode(),
                    'active_db': os.path.basename(DB_PATH)
                })
            if path_str == '/state':
                return self.send_json(200, {
                    'devices': self.store.devices(),
                    'rules': self.store.rules(),
                    'engine': self.engine.state(),
                    'feed_mode': self.engine.get_feed_mode()
                })
            if path_str == '/devices':
                return self.send_json(200, {'devices': self.store.devices()})
            if path_str == '/rules':
                return self.send_json(200, self.store.rules())
            if path_str == '/journeys':
                since_ms, to_ms, has_to, win_spec, is_heavy_win = _parse_window_with_key(query, default_hours='24', allow_all=False)
                plate = query.get('plate', [None])[0]
                vtype_filter = (query.get('type', [None])[0] or query.get('vehicle_type', [None])[0] or '').strip().lower()
                status_filter = (query.get('status', [None])[0] or '').strip().lower()
                camera_filter = (query.get('camera', [None])[0] or '').strip()
                page_raw = query.get('page', [None])[0]
                limit_raw = query.get('limit', [None])[0]
                page_q = max(1, int(page_raw)) if page_raw not in (None, '') else None
                if limit_raw not in (None, ''):
                    limit_q = min(50000, max(1, int(limit_raw)))
                elif page_q is not None:
                    limit_q = 25
                else:
                    limit_q = 50000
                fresh_j = query.get('fresh', ['0'])[0] == '1'
                def _build_journeys():
                    f_b, t_b, h_b = _resolve_win_spec(win_spec)
                    res_j = query_journeys(
                        self.store,
                        f_b,
                        to_ts=t_b if h_b else None,
                        plate_filter=plate,
                        vtype_filter=vtype_filter or None,
                        status_filter=status_filter if status_filter and status_filter != 'all' else None,
                        camera_filter=camera_filter if camera_filter and camera_filter != 'all' else None,
                        page=page_q,
                        limit=limit_q,
                    )
                    return _serialize_json_bundle(res_j, heavy=is_heavy_win)
                return self.send_cached_json(
                    ('http_journeys', win_spec, str(plate or ''), vtype_filter, status_filter, camera_filter, page_q, limit_q),
                    ('meta', 'sightings'),
                    _build_journeys,
                    is_heavy=is_heavy_win,
                    fresh=fresh_j,
                )
            if path_str in ('/journeys.csv', '/journeys/export'):
                since_ms, to_ms, has_to, win_spec, is_heavy_win = _parse_window_with_key(query, default_hours='24', allow_all=False)
                plate = query.get('plate', [None])[0]
                status_filter = (query.get('status', [None])[0] or '').strip().lower()
                camera_filter = (query.get('camera', [None])[0] or '').strip()
                vtype_filter = (query.get('type', [None])[0] or query.get('vehicle_type', [None])[0] or '').strip().lower()
                result = query_journeys(
                    self.store,
                    since_ms,
                    to_ts=to_ms if has_to else None,
                    plate_filter=plate,
                    vtype_filter=vtype_filter or None,
                    status_filter=status_filter if status_filter and status_filter != 'all' else None,
                    camera_filter=camera_filter if camera_filter and camera_filter != 'all' else None,
                    limit=50000,
                )['journeys']
                import csv, io
                out = io.StringIO()
                writer = csv.writer(out)
                writer.writerow(['S.No', 'License Plate', 'Vehicle Type', 'Status', 'Entry Camera', 'Entry Date & Time',
                                 'Exit Camera', 'Exit Date & Time', 'Dwell Duration', 'Dwell (Minutes)',
                                 'Cameras Visited', 'Total Reads', 'Entry Vehicle Photo URL', 'Exit Vehicle Photo URL'])
                host_header = self.headers.get('Host', '124.123.89.162:31016')
                base_url = f"http://{host_header}" if not host_header.startswith('http') else host_header
                for idx, j in enumerate(result, 1):
                    first_ts = to_ist_strftime(j['first_at'] / 1000) if j.get('first_at') else '—'
                    last_ts = to_ist_strftime(j['exit']['at'] / 1000) if j.get('exit') and j['exit'].get('at') else '—'
                    dwell_sec = int(j.get('dwell_ms', 0) / 1000)
                    dwell_str = f"{dwell_sec // 60}m {dwell_sec % 60}s" if dwell_sec >= 60 else f"{dwell_sec}s"
                    dwell_min = round(dwell_sec / 60.0, 1)
                    cams = ' -> '.join(c['name'] for c in j.get('cameras', [])) or j.get('entry', {}).get('device', '—')
                    entry_info = j.get('entry') or {}
                    exit_info = j.get('exit') or {}
                    entry_photo = f"{base_url}{entry_info['photo_url']}" if entry_info.get('photo_url') else ''
                    exit_photo = f"{base_url}{exit_info['photo_url']}" if exit_info.get('photo_url') else ''
                    writer.writerow([idx, j['plate'], normalize_vehicle_type(j.get('vehicle_type')).upper(), j['status'].upper(),
                                     entry_info.get('device', '—'), first_ts, exit_info.get('device', '—'),
                                     last_ts, dwell_str, dwell_min, cams, j.get('reads', 1), entry_photo, exit_photo])
                payload = out.getvalue().encode('utf-8-sig')
                self.send_response(200)
                self.send_header('Content-Type', 'text/csv; charset=utf-8')
                self.send_header('Content-Disposition', 'attachment; filename="Medanta_Vehicle_Journeys_' + to_ist_strftime(time.time(), '%Y%m%d_%H%M%S') + '.csv"')
                self.send_header('Content-Length', str(len(payload)))
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                return self.wfile.write(payload)
            if path_str == '/sightings':
                hours = min(720, max(1, float(query.get('hours', ['24'])[0])))
                plate = query.get('plate', [None])[0]
                limit = min(2000, max(1, int(query.get('limit', ['500'])[0])))
                return self.send_json(200, {'sightings': self.store.sightings(int(time.time() * 1000 - hours * 3600000), plate, limit)})
            if path_str == '/passages':
                hours = min(720, max(1, float(query.get('hours', ['24'])[0])))
                return self.send_json(200, {'passages': self.store.passages(int(time.time() * 1000 - hours * 3600000))})
            if path_str == '/ambulances':
                hours_q = str(query.get('hours', ['24'])[0]).lower()
                if hours_q == 'today':
                    win_spec = ('today',)
                    hrs = 24.0
                    is_heavy_amb = False
                else:
                    hrs = min(720.0, max(1.0, float(hours_q)))
                    win_spec = ('hours', round(hrs, 4))
                    is_heavy_amb = hrs >= 48.0
                limit_q = min(500, max(10, int(query.get('limit', ['200'])[0])))
                fresh = query.get('fresh', ['0'])[0] == '1'
                return self.send_cached_json(
                    ('http_ambulances', win_spec, limit_q),
                    ('meta', 'sightings', 'vc', 'amb'),
                    lambda: _serialize_json_bundle(build_ambulance_list(self.store, hours=hrs, limit=limit_q, win_spec=win_spec, fresh=fresh), heavy=is_heavy_amb),
                    is_heavy=is_heavy_amb,
                    fresh=fresh,
                )
            if path_str == '/vehicle-counts':
                granularity = query.get('granularity', ['auto'])[0]
                direction_q = query.get('direction', [None])[0]
                vtype_q = query.get('type', [None])[0]
                limit_q = min(20000, max(10, int(query.get('limit', ['60'])[0])))
                fresh = query.get('fresh', ['0'])[0] == '1'
                from_ts, to_ts, has_to, win_spec, is_heavy_vc = _parse_window_with_key(query, default_hours='24', allow_all=True)
                summary = self.store._cached_fetch(
                    ('vc_summary', win_spec, granularity, limit_q, direction_q, vtype_q),
                    ('meta', 'vc'),
                    lambda: (lambda bounds: self.store.vehicle_counts_summary(
                        from_ts=bounds[0], to_ts=bounds[1], granularity=granularity,
                        event_limit=limit_q, direction=direction_q, vehicle_type=vtype_q
                    ))(_resolve_win_spec(win_spec)),
                    max_age_on_clean=12.0 if is_heavy_vc else 3.0,
                    min_fresh_on_dirty=8.0 if is_heavy_vc else 0.5,
                    swr_max_age=25.0 if is_heavy_vc else 3.0,
                    force_refresh=fresh,
                )
                payload = dict(summary)
                payload['remaining_cameras_live'] = self.engine.remaining_cameras_live()
                return self.send_json(200, payload)
            if path_str in ('/vehicle-counts.csv', '/vehicle-counts/export'):
                direction = query.get('direction', [None])[0]
                vtype_q = query.get('type', [None])[0]
                from_ts, to_ts, _ = _parse_window_bounds(query, default_hours='all', allow_all=True)
                events = self.store.vehicle_counts_events(from_ts=from_ts, to_ts=to_ts, direction=direction, vehicle_type=vtype_q, limit=10000)
                import csv, io
                out = io.StringIO()
                writer = csv.writer(out)
                writer.writerow(['S.No', 'Date & Time (IST)', 'Direction', 'Gate / Camera', 'Gate Group', 'Matched Cameras', 'Vehicle Type', 'Plate (If Read)', 'Confidence'])
                for idx, ev in enumerate(events, 1):
                    writer.writerow([
                        idx,
                        to_ist_strftime(ev['ts'] / 1000),
                        ev['direction'].upper(),
                        ev['camera'],
                        ev.get('gate_group') or 'Default',
                        ', '.join(ev.get('merged_cameras') or [ev['camera']]),
                        ev['vehicle_type'].upper(),
                        ev['plate'] or '—',
                        f"{int(round((ev['confidence'] or 0) * 100))}%" if ev.get('confidence') is not None else '—'
                    ])
                payload = out.getvalue().encode('utf-8-sig')
                self.send_response(200)
                self.send_header('Content-Type', 'text/csv; charset=utf-8')
                self.send_header('Content-Disposition', 'attachment; filename="Medanta_Gate_Vehicle_Counts_' + to_ist_strftime(time.time(), '%Y%m%d_%H%M%S') + '.csv"')
                self.send_header('Content-Length', str(len(payload)))
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                return self.wfile.write(payload)
            if path_str == '/analytics':
                since, to_ms, has_to, win_spec, is_heavy_win = _parse_window_with_key(query, default_hours='24', allow_all=False)
                fresh = query.get('fresh', ['0'])[0] == '1'
                def _build_analytics():
                    return _serialize_json_bundle(_compute_analytics_sql(self.store, win_spec), heavy=is_heavy_win)
                return self.send_cached_json(
                    ('http_analytics', win_spec),
                    ('meta', 'sightings'),
                    _build_analytics,
                    is_heavy=is_heavy_win,
                    fresh=fresh,
                )
            if path_str == '/watchlist':
                ltype_q = (query.get('list_type', [None])[0] or '').strip().lower() or None
                fresh_w = query.get('fresh', ['0'])[0] == '1'
                def _build_wl():
                    all_items = self.store.watchlist_items()
                    items = [x for x in all_items if x['list_type'] == ltype_q] if ltype_q in ('notify', 'blocked') else all_items
                    n_cnt = sum(1 for x in all_items if x['list_type'] == 'notify')
                    b_cnt = sum(1 for x in all_items if x['list_type'] == 'blocked')
                    return _serialize_json_bundle({
                        'items': items,
                        'counts': {'notify': n_cnt, 'blocked': b_cnt, 'total': len(all_items)},
                    })
                return self.send_cached_json(
                    ('http_watchlist', ltype_q or 'all'),
                    ('watchlist',),
                    _build_wl,
                    fresh=fresh_w,
                )
            if path_str == '/watchlist/events':
                ltype_ev = str(query.get('list_type', ['all'])[0] or 'all').lower()
                if ltype_ev == 'notify':
                    atype_ev = 'watchlist_notify'
                elif ltype_ev == 'blocked':
                    atype_ev = 'watchlist_blocked'
                else:
                    atype_ev = 'watchlist_all'
                status_ev = query.get('status', ['all'])[0]
                stream_ev = query.get('stream', ['all'])[0]
                days_raw_ev = query.get('days', [None])[0]
                if days_raw_ev not in (None, ''):
                    days_ev = min(90.0, max(0.04, float(days_raw_ev)))
                    hours_ev = days_ev * 24.0
                else:
                    hours_ev = min(2160.0, max(0.25, float(query.get('hours', ['168'])[0] or 168)))
                    days_ev = round(hours_ev / 24.0, 2)
                limit_ev = min(500, max(1, int(query.get('limit', ['15'])[0] or 15)))
                page_ev = max(1, int(query.get('page', ['1'])[0] or 1))
                offset_ev = (page_ev - 1) * limit_ev
                search_ev = (query.get('q', [None])[0] or '').strip() or None
                fresh_ev = query.get('fresh', ['0'])[0] == '1'
                is_heavy_ev = bool(days_ev >= 14.0)
                def _build_wl_events():
                    since_ev = int(time.time() * 1000 - hours_ev * 3600000)
                    cnts = self.store.count_vehicle_alerts(
                        alert_type=atype_ev, status=status_ev, stream=stream_ev, since_ms=since_ev, search_q=search_ev
                    )
                    rows_ev = self.store.list_vehicle_alerts(
                        alert_type=atype_ev, status=status_ev, stream=stream_ev, since_ms=since_ev,
                        limit=limit_ev, offset=offset_ev, search_q=search_ev
                    )
                    tot_ev = cnts['total']
                    return _serialize_json_bundle({
                        'events': rows_ev,
                        'pagination': {
                            'page': page_ev,
                            'limit': limit_ev,
                            'offset': offset_ev,
                            'total': tot_ev,
                            'total_pages': max(1, math.ceil(tot_ev / max(1, limit_ev))),
                            'days': days_ev,
                        },
                    }, heavy=is_heavy_ev)
                return self.send_cached_json(
                    ('http_wl_events', atype_ev, status_ev, stream_ev, round(hours_ev, 2), limit_ev, offset_ev, search_ev or ''),
                    ('alerts', 'watchlist'),
                    _build_wl_events,
                    is_heavy=is_heavy_ev,
                    fresh=fresh_ev,
                )
            if path_str == '/alerts':
                atype = query.get('type', ['all'])[0]
                status_q = query.get('status', ['all'])[0]
                stream_q = query.get('stream', ['all'])[0]
                days_raw = query.get('days', [None])[0]
                if days_raw not in (None, ''):
                    days_q = min(90.0, max(0.04, float(days_raw)))
                    hours_q = days_q * 24.0
                else:
                    hours_q = min(2160.0, max(0.25, float(query.get('hours', ['168'])[0] or 168)))
                    days_q = round(hours_q / 24.0, 2)
                limit_q = min(2000, max(1, int(query.get('limit', ['300'])[0] or 300)))
                offset_raw = query.get('offset', [None])[0]
                page_raw = query.get('page', [None])[0]
                if offset_raw not in (None, ''):
                    offset_q = max(0, int(offset_raw))
                elif page_raw not in (None, ''):
                    offset_q = max(0, (max(1, int(page_raw)) - 1) * limit_q)
                else:
                    offset_q = 0
                search_q = (query.get('q', [None])[0] or '').strip() or None
                fresh_a = query.get('fresh', ['0'])[0] == '1'
                is_heavy_al = bool(days_q >= 7.0)
                def _build_alerts():
                    since_ms_cur = int(time.time() * 1000 - hours_q * 3600000)
                    counts = self.store.count_vehicle_alerts(
                        alert_type=atype, status=status_q, stream=stream_q, since_ms=since_ms_cur, search_q=search_q
                    )
                    items = self.store.list_vehicle_alerts(
                        alert_type=atype, status=status_q, stream=stream_q, since_ms=since_ms_cur,
                        limit=limit_q, offset=offset_q, search_q=search_q
                    )
                    total_cnt = counts['total']
                    return _serialize_json_bundle({
                        'alerts': items,
                        'summary': {
                            'total': total_cnt,
                            'standing_active': counts['standing_active'],
                            'overspeed_active': counts['overspeed_active'],
                            'zone_active': counts['zone_active'],
                        },
                        'pagination': {
                            'page': (offset_q // limit_q) + 1,
                            'limit': limit_q,
                            'offset': offset_q,
                            'total': total_cnt,
                            'total_pages': max(1, math.ceil(total_cnt / max(1, limit_q))),
                            'days': days_q,
                        },
                    }, heavy=is_heavy_al)
                return self.send_cached_json(
                    ('http_alerts', atype, status_q, stream_q, round(hours_q, 2), limit_q, offset_q, search_q or ''),
                    ('meta', 'alerts'),
                    _build_alerts,
                    is_heavy=is_heavy_al,
                    fresh=fresh_a,
                )
            if path_str == '/long-stay':
                lookback_days = min(30.0, max(0.04, float(query.get('days', ['30'])[0] or 30)))
                from_ts_raw = query.get('from_ts', [None])[0]
                to_ts_raw = query.get('to_ts', [None])[0]
                try:
                    from_ts_q = max(0, int(float(from_ts_raw))) if from_ts_raw not in (None, '') else None
                except (TypeError, ValueError):
                    from_ts_q = None
                try:
                    to_ts_q = max(0, int(float(to_ts_raw))) if to_ts_raw not in (None, '') else None
                except (TypeError, ValueError):
                    to_ts_q = None
                min_min_raw = query.get('min_minutes', [None])[0]
                status_q = query.get('status', ['all'])[0]
                vtype_q = query.get('vtype', ['all'])[0]
                plate_q = query.get('plate', [None])[0]
                search_q = query.get('q', [None])[0]
                try:
                    limit_q = min(20000, max(1, int(query.get('limit', ['500'])[0] or 500)))
                except (TypeError, ValueError):
                    limit_q = 500
                offset_raw = query.get('offset', [None])[0]
                page_raw = query.get('page', [None])[0]
                try:
                    if offset_raw not in (None, ''):
                        offset_q = max(0, int(offset_raw))
                    elif page_raw not in (None, ''):
                        offset_q = max(0, (max(1, int(page_raw)) - 1) * limit_q)
                    else:
                        offset_q = 0
                except (TypeError, ValueError):
                    offset_q = 0
                fresh_q = query.get('fresh', ['0'])[0] == '1'
                res = build_long_stay_vehicles(
                    self.store,
                    lookback_days=lookback_days,
                    min_minutes=min_min_raw,
                    status_filter=status_q,
                    vtype_filter=vtype_q,
                    plate_filter=plate_q,
                    search_q=search_q,
                    limit=limit_q,
                    offset=offset_q,
                    fresh=fresh_q,
                    from_ts=from_ts_q,
                    to_ts=to_ts_q,
                )
                return self.send_json(200, res)
            match_alert = re.match(r'^/alerts/([a-f0-9]+)/(photo|plate)$', path_str)
            if match_alert:
                blob = self.store.alert_photo(match_alert.group(1), match_alert.group(2))
                if not blob:
                    return self.send_json(404, {'error': 'No image'})
                self.send_response(200)
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', str(len(blob)))
                self.send_header('Access-Control-Allow-Origin', '*')
                self.send_header('Cache-Control', 'private, max-age=3600')
                self.end_headers()
                return self.wfile.write(blob)
            match_vc = re.match(r'^/vehicle-counts/([a-f0-9]+)/(photo|plate)$', path_str)
            if match_vc:
                blob = self.store.vehicle_count_photo(match_vc.group(1), match_vc.group(2))
                if not blob:
                    return self.send_json(404, {'error': 'No image'})
                self.send_response(200)
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', str(len(blob)))
                self.send_header('Access-Control-Allow-Origin', '*')
                self.send_header('Cache-Control', 'private, max-age=300')
                self.end_headers()
                return self.wfile.write(blob)
            match = re.match(r'^/sightings/([a-f0-9]+)/(photo|plate)$', path_str)
            if match:
                blob = self.store.sighting_photo(match.group(1), match.group(2))
                if not blob:
                    return self.send_json(404, {'error': 'No image'})
                self.send_response(200)
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', str(len(blob)))
                self.send_header('Access-Control-Allow-Origin', '*')
                self.send_header('Cache-Control', 'private, max-age=3600')
                self.end_headers()
                return self.wfile.write(blob)
            if path_str == '/overcrowding':
                from_ts_c, to_ts_c, has_to_c, win_spec_c, _ = _parse_window_with_key(query, default_hours='24', allow_all=True)
                stream_q = query.get('stream', [None])[0]
                status_q = query.get('status', [None])[0]
                limit_q = min(1000, max(1, int(query.get('limit', ['200'])[0])))
                fresh_c = query.get('fresh', ['0'])[0] == '1'
                def _build_overcrowding():
                    f_c, t_c, h_c = _resolve_win_spec(win_spec_c)
                    events = self.store.overcrowding_events(
                        since=f_c,
                        to_ts=t_c if h_c else None,
                        stream=stream_q,
                        status=status_q,
                        limit=limit_q,
                    )
                    active_count = sum(1 for ev in events if ev.get('status') == 'active')
                    return _serialize_json_bundle({
                        'events': events,
                        'count': len(events),
                        'active_count': active_count,
                        'rules': self.store.rules(),
                    }, heavy=False)
                return self.send_cached_json(
                    ('http_overcrowding', win_spec_c, stream_q or '', status_q or '', limit_q),
                    ('meta', 'crowd'),
                    _build_overcrowding,
                    is_heavy=False,
                    fresh=fresh_c,
                )
            match = re.match(r'^/overcrowding/([a-f0-9]+)/photo$', path_str)
            if match:
                blob = self.store.overcrowding_photo(match.group(1))
                if not blob:
                    return self.send_json(404, {'error': 'No snapshot'})
                self.send_response(200)
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', str(len(blob)))
                self.send_header('Access-Control-Allow-Origin', '*')
                self.send_header('Cache-Control', 'private, max-age=3600')
                self.end_headers()
                return self.wfile.write(blob)
            match = re.match(r'^/devices/([A-Za-z0-9_-]+)/frame.jpg$', path_str)
            if match:
                want_hud = str(query.get('hud', ['1'])[0]).strip().lower() not in ('0', 'false', 'off', 'no')
                now_m = time.monotonic()
                with self.engine.lock:
                    worker = self.engine.workers.get(match.group(1))
                    if worker:
                        worker['last_view_mono'] = now_m
                        if want_hud:
                            worker['last_hud_view_mono'] = now_m
                        else:
                            worker['last_raw_view_mono'] = now_m
                    if worker:
                        blob = (worker.get('jpeg') or worker.get('raw_jpeg')) if want_hud else (worker.get('raw_jpeg') or worker.get('jpeg'))
                    else:
                        blob = None
                if not blob:
                    return self.send_json(404, {'error': 'No frame yet'})
                self.send_response(200)
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', str(len(blob)))
                self.send_header('Access-Control-Allow-Origin', '*')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                return self.wfile.write(blob)
            match = re.match(r'^/devices/([A-Za-z0-9_-]+)/stream.mjpg$', path_str)
            if match:
                stream = match.group(1)
                req_mode = query.get('mode', [None])[0]
                want_hud = str(query.get('hud', ['1'])[0]).strip().lower() not in ('0', 'false', 'off', 'no')
                if req_mode and req_mode != self.engine.get_feed_mode():
                    return self.send_json(409, {'error': f'Mode mismatch: requested {req_mode}, active is {self.engine.get_feed_mode()}'})

                with self.engine.lock:
                    worker = self.engine.workers.get(stream)
                    if worker:
                        if want_hud:
                            worker['hud_viewers'] = worker.get('hud_viewers', 0) + 1
                        else:
                            worker['raw_viewers'] = worker.get('raw_viewers', 0) + 1
                        worker['viewers'] = worker.get('hud_viewers', 0) + worker.get('raw_viewers', 0)
                if not worker:
                    return self.send_json(404, {'error': 'No stream worker on this device'})
                stream_cond = worker.get('stream_cond') or self.engine.lock
                try:
                    self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    self.request.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65536)
                except Exception:
                    pass
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate')
                self.send_header('Pragma', 'no-cache')
                self.end_headers()
                sequence = -1
                stream_gen = worker.get('gen', 0)
                try:
                    while True:
                        if req_mode and req_mode != self.engine.get_feed_mode():
                            return
                        frame = None
                        with stream_cond:
                            cur_blob = (worker.get('jpeg') or worker.get('raw_jpeg')) if want_hud else (worker.get('raw_jpeg') or worker.get('jpeg'))
                            if worker.get('running', True) and worker.get('gen', 0) == stream_gen and (cur_blob is None or worker['sequence'] == sequence):
                                stream_cond.wait(timeout=0.5)
                            if not worker.get('running', True) or worker.get('gen', 0) != stream_gen:
                                return
                            cur_blob = (worker.get('jpeg') or worker.get('raw_jpeg')) if want_hud else (worker.get('raw_jpeg') or worker.get('jpeg'))
                            if cur_blob is not None and worker['sequence'] != sequence:
                                sequence = worker['sequence']
                                frame = cur_blob
                        if frame is not None:
                            self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ' + str(len(frame)).encode() + b'\r\n\r\n' + frame + b'\r\n')
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError, socket.error):
                    return
                finally:
                    with self.engine.lock:
                        if want_hud:
                            worker['hud_viewers'] = max(0, worker.get('hud_viewers', 1) - 1)
                        else:
                            worker['raw_viewers'] = max(0, worker.get('raw_viewers', 1) - 1)
                        worker['viewers'] = worker.get('hud_viewers', 0) + worker.get('raw_viewers', 0)
            # Serve static UI files from DIST_DIR
            if DIST_DIR.exists():
                rel = path_str.lstrip('/')
                target = (DIST_DIR / rel).resolve()
                if not target.is_relative_to(DIST_DIR.resolve()) or not target.exists() or target.is_dir():
                    target = DIST_DIR / 'index.html'
                if target.is_file():
                    ext = target.suffix.lower()
                    mime = MIME_TYPES.get(ext, 'application/octet-stream')
                    content = target.read_bytes()
                    self.send_response(200)
                    self.send_header('Content-Type', mime)
                    self.send_header('Content-Length', str(len(content)))
                    self.send_header('Access-Control-Allow-Origin', '*')
                    if ext in ('.js', '.css', '.woff2'):
                        self.send_header('Cache-Control', 'public, max-age=86400')
                    else:
                        self.send_header('Cache-Control', 'no-cache')
                    self.end_headers()
                    return self.wfile.write(content)
            return self.send_json(404, {'error': 'Not found'})
        except Exception as error:
            return self.send_json(400, {'error': str(error)[:200]})
    def do_POST(self):
        if not self.authorized():
            return self.send_json(401, {'error': 'Authorization required'})
        parsed = urlparse(self.path)
        path_str = parsed.path
        if path_str.startswith('/api'):
             path_str = path_str[4:] or '/'
        try:
            data = self.body()
            if path_str in ('/feed-source', '/api/feed-source', '/feed-source/toggle', '/api/feed-source/toggle'):
                mode = data.get('mode')
                res = self.engine.set_feed_mode(mode)
                return self.send_json(200, res)
            if path_str == '/devices':
                prev = next((d for d in self.store.devices() if d['stream'] == data.get('stream', '')), None)
                device = self.store.add_device(
                    stream=data.get('stream', ''),
                    name=data.get('name'),
                    role=data.get('role', 'checkpoint'),
                    anpr=data.get('anpr', True),
                    url=data.get('url', ''),
                    masks=data.get('masks'),
                    enabled=bool(data['enabled']) if 'enabled' in data else (bool(prev.get('enabled', True)) if prev else False),
                    gate_group=data.get('gate_group', ''),
                    count_enabled=data.get('count_enabled', True),
                    crowd_detection=bool(data.get('crowd_detection', False)),
                    crowd_email_to=data.get('crowd_email_to', prev.get('crowd_email_to', '') if prev else ''),
                    long_stay_enabled=data.get('long_stay_enabled', prev.get('long_stay_enabled', False) if prev else False),
                    long_stay_limit_min=data.get('long_stay_limit_min', prev.get('long_stay_limit_min') if prev else None),
                    standing_enabled=data.get('standing_enabled', False),
                    standing_limit_min=data.get('standing_limit_min'),
                    standing_zone=data.get('standing_zone', ''),
                    standing_email_to=data.get('standing_email_to', prev.get('standing_email_to', '') if prev else ''),
                    speed_enabled=data.get('speed_enabled', False),
                    speed_limit_kmh=data.get('speed_limit_kmh'),
                    speed_calib=data.get('speed_calib', ''),
                    speed_email_to=data.get('speed_email_to', prev.get('speed_email_to', '') if prev else ''),
                    reserved_zones=data.get('reserved_zones', prev.get('reserved_zones', []) if prev else []),
                    master_zone_enabled=data.get('master_zone_enabled', prev.get('master_zone_enabled', False) if prev else False),
                    master_zone=data.get('master_zone', prev.get('master_zone', '') if prev else ''),
                )
                need_restart = (
                    prev is None
                    or str(prev.get('url') or '') != str(device.get('url') or '')
                    or bool(prev.get('anpr', True)) != bool(device.get('anpr', True))
                    or bool(prev.get('crowd_detection', False)) != bool(device.get('crowd_detection', False))
                    or bool(prev.get('enabled', True)) != bool(device.get('enabled', True))
                )
                if need_restart:
                    self.engine.drop(device['stream'])
                    self.engine.sync()
                return self.send_json(200, {'device': device, 'devices': self.store.devices()})
            if path_str == '/overcrowding/clear':
                stream_clr = data.get('stream')
                self.store.clear_overcrowding_events(stream_clr)
                self.engine.clear_worker_crowd_state(None if (not stream_clr or stream_clr == 'all') else stream_clr)
                return self.send_json(200, {'ok': True})
            if path_str == '/overcrowding/resolve':
                changed, affected = self.store.resolve_overcrowding_event(
                    eid=data.get('id') or data.get('event_id'),
                    stream=data.get('stream'),
                    status=data.get('status', 'resolved'),
                )
                for s_aff in affected:
                    self.engine.clear_worker_crowd_state(s_aff)
                if not affected and data.get('stream'):
                    self.engine.clear_worker_crowd_state(data.get('stream'))
                return self.send_json(200, {'ok': changed > 0, 'resolved': changed})
            if path_str == '/devices/toggle':
                devices = self.store.set_device_enabled(data.get('stream', ''), bool(data.get('enabled', True)))
                self.engine.sync()
                return self.send_json(200, {'devices': devices})
            if path_str == '/devices/delete':
                self.store.remove_device(data.get('stream', ''))
                self.engine.sync()
                return self.send_json(200, {'devices': self.store.devices()})
            if path_str == '/watchlist':
                saved = self.store.save_watchlist_vehicle(data)
                all_items = self.store.watchlist_items()
                return self.send_json(200, {
                    'item': saved,
                    'items': all_items,
                    'counts': {
                        'notify': sum(1 for x in all_items if x['list_type'] == 'notify'),
                        'blocked': sum(1 for x in all_items if x['list_type'] == 'blocked'),
                        'total': len(all_items),
                    },
                })
            if path_str == '/watchlist/toggle':
                all_items = self.store.toggle_watchlist_vehicle(data.get('id'), bool(data.get('enabled', True)))
                return self.send_json(200, {
                    'items': all_items,
                    'counts': {
                        'notify': sum(1 for x in all_items if x['list_type'] == 'notify'),
                        'blocked': sum(1 for x in all_items if x['list_type'] == 'blocked'),
                        'total': len(all_items),
                    },
                })
            if path_str == '/watchlist/delete':
                all_items = self.store.delete_watchlist_vehicle(data.get('id'))
                return self.send_json(200, {
                    'items': all_items,
                    'counts': {
                        'notify': sum(1 for x in all_items if x['list_type'] == 'notify'),
                        'blocked': sum(1 for x in all_items if x['list_type'] == 'blocked'),
                        'total': len(all_items),
                    },
                })
            if path_str == '/rules':
                return self.send_json(200, self.store.save_rules(data))
            if path_str == '/sightings':  # manual import (e.g. from anpr-gpu events replay)
                stream, plate = data.get('stream', ''), str(data.get('plate', '')).upper()
                if not STREAM_RE.match(stream) or not re.match(r'^[A-Z0-9]{4,12}$', plate):
                    raise ValueError('Valid stream and plate required')
                photo = base64.b64decode(data['photo_b64']) if data.get('photo_b64') else None
                plate_photo = base64.b64decode(data['plate_b64']) if data.get('plate_b64') else None
                sid = self.store.save_sighting(stream, plate, data.get('confidence'), int(data.get('ts') or time.time() * 1000), photo, plate_photo)
                return self.send_json(200, {'id': sid})
            if path_str == '/ambulances/dispatch-email':
                sids = [s for s in (data.get('exit_sighting_id'), data.get('entry_sighting_id'), data.get('sighting_id')) if s]
                veh_b64 = data.get('photo_b64') or data.get('body_crop_base64') or None
                plate_b64 = data.get('plate_b64') or data.get('face_crop_base64') or None
                for sid in sids:
                    if not veh_b64:
                        blob = self.store.sighting_photo(sid, 'photo')
                        if blob:
                            veh_b64 = base64.b64encode(blob).decode('ascii')
                    if not plate_b64:
                        pblob = self.store.sighting_photo(sid, 'plate')
                        if pblob:
                            plate_b64 = base64.b64encode(pblob).decode('ascii')
                ref_vc_id = str(data.get('ref_id') or '').strip()
                if ref_vc_id:
                    if not veh_b64:
                        vblob = self.store.vehicle_count_photo(ref_vc_id, 'photo')
                        if vblob:
                            veh_b64 = base64.b64encode(vblob).decode('ascii')
                    if not plate_b64:
                        vpblob = self.store.vehicle_count_photo(ref_vc_id, 'plate')
                        if vpblob:
                            plate_b64 = base64.b64encode(vpblob).decode('ascii')
                return self._dispatch_alert_email(
                    data=data,
                    default_subject='Medanta Ambulance Alert',
                    default_title='🚑 Ambulance Movement Advisory',
                    default_status='on_site',
                    veh_b64=veh_b64,
                    plate_b64=plate_b64,
                    html_builder=lambda subject, title, summary, metadata, status_tag, has_plate, has_veh: build_ambulance_email_html(
                        subject=subject, title=title, summary=summary, metadata=metadata,
                        status_tag=status_tag, has_plate_crop=has_plate, has_vehicle_photo=has_veh,
                    ),
                    save_dispatch=lambda to_list, subject, note, message_id: record_ambulance_dispatch(
                        self.store,
                        ref_id=str(data.get('ref_id') or ''),
                        plate=str(data.get('plate') or ''),
                        recipients=to_list,
                        subject=subject,
                        note=note,
                        message_id=message_id,
                    ),
                )
            if path_str == '/alerts/dispatch-email':
                to_list = _parse_email_list(data.get('to'))
                if not to_list:
                    return self.send_json(400, {'error': "At least one valid recipient email ('to') is required."})
                cc_list = _parse_email_list(data.get('cc'))
                aid = str(data.get('alert_id') or data.get('id') or '').strip()
                ar = self.store.get_vehicle_alert(aid) if aid else None
                if aid and not ar:
                    return self.send_json(404, {'error': 'Alert record not found'})
                if ar is None:
                    ar = {
                        'id': '',
                        'alert_type': str(data.get('alert_type') or 'zone_violation'),
                        'stream': str(data.get('stream') or ''),
                        'camera_name': str(data.get('camera_name') or ''),
                        'plate': str(data.get('plate') or ''),
                        'vehicle_type': str(data.get('vehicle_type') or 'car'),
                        'measured_val': float(data.get('measured_val') or 0.0),
                        'limit_val': float(data.get('limit_val') or 15.0),
                        'started_at': data.get('started_at') or int(time.time() * 1000),
                        'triggered_at': data.get('triggered_at') or int(time.time() * 1000),
                        'updated_at': data.get('updated_at') or int(time.time() * 1000),
                        'details': dict(data.get('details') or {}),
                    }
                note = str(data.get('note') or '').strip()
                subj, title, summary, meta = build_violation_email_content(ar, note=note)
                if data.get('subject') and str(data.get('subject')).strip():
                    subj = str(data.get('subject')).strip()
                if data.get('metadata') and isinstance(data.get('metadata'), dict):
                    for mk, mv in data['metadata'].items():
                        if mv is not None and str(mv).strip():
                            meta[str(mk)] = str(mv)
                ph = self.store.alert_photo(aid, 'photo') if aid else None
                pl = self.store.alert_photo(aid, 'plate') if aid else None
                veh_b64 = base64.b64encode(ph).decode('ascii') if ph else (data.get('photo_b64') or None)
                plate_b64 = base64.b64encode(pl).decode('ascii') if pl else (data.get('plate_b64') or None)
                custom_html = build_violation_email_html(
                    subj, ar['alert_type'], title, summary, meta,
                    has_plate_crop=bool(plate_b64), has_vehicle_photo=bool(veh_b64),
                )
                try:
                    resp = relay_email_dispatch({
                        'to': to_list,
                        'cc': cc_list,
                        'subject': subj,
                        'alert_type': 'general_alert',
                        'title': title,
                        'summary': summary,
                        'metadata': meta,
                        'face_crop_base64': plate_b64,
                        'body_crop_base64': veh_b64,
                        'custom_html': custom_html,
                    })
                except RuntimeError as err:
                    return self.send_json(502, {'error': str(err)[:300]})
                msg_id = str((resp or {}).get('message_id') or '')
                if aid:
                    self.store.mark_alert_dispatched(aid, to_list, msg_id)
                return self.send_json(200, {
                    'success': True,
                    'message_id': msg_id,
                    'to': to_list,
                    'cc': cc_list,
                    'images_attached': {'plate_crop': bool(plate_b64), 'vehicle_photo': bool(veh_b64)},
                })
            if path_str == '/alerts/resolve':
                if str(data.get('alert_type') or '').lower() == 'overcrowding':
                    changed, affected = self.store.resolve_overcrowding_event(
                        eid=data.get('id') or data.get('event_id'),
                        stream=data.get('stream'),
                        status=data.get('status', 'resolved'),
                    )
                    for s_aff in affected:
                        self.engine.clear_worker_crowd_state(s_aff)
                    if not affected and data.get('stream'):
                        self.engine.clear_worker_crowd_state(data.get('stream'))
                    return self.send_json(200, {'ok': changed > 0})
                ok = self.store.resolve_vehicle_alert(
                    alert_id=data.get('id'),
                    track_key=data.get('track_key'),
                    alert_type=data.get('alert_type'),
                    status=data.get('status', 'resolved'),
                    stream=data.get('stream', ''),
                    camera_name=data.get('camera_name', ''),
                    plate=data.get('plate', ''),
                    vehicle_type=data.get('vehicle_type', 'car'),
                    started_at=data.get('started_at'),
                )
                return self.send_json(200, {'ok': ok})
            if path_str == '/overcrowding/dispatch-email':
                eid = str(data.get('event_id') or data.get('ref_id') or '').strip()
                veh_b64 = data.get('photo_b64') or data.get('body_crop_base64') or None
                if not veh_b64 and eid:
                    blob = self.store.overcrowding_photo(eid)
                    if blob:
                        veh_b64 = base64.b64encode(blob).decode('ascii')
                return self._dispatch_alert_email(
                    data=data,
                    default_subject='Medanta Overcrowding Alert',
                    default_title='🚨 Vehicle Overcrowding Advisory',
                    default_status='active',
                    veh_b64=veh_b64,
                    plate_b64=None,
                    html_builder=lambda subject, title, summary, metadata, status_tag, has_plate, has_veh: build_overcrowding_email_html(
                        subject=subject, title=title, summary=summary, metadata=metadata,
                        status_tag=status_tag, has_vehicle_photo=has_veh,
                    ),
                    save_dispatch=lambda to_list, subject, note, message_id: record_crowd_dispatch(
                        self.store,
                        ref_id=eid,
                        stream=str(data.get('stream') or ''),
                        recipients=to_list,
                        subject=subject,
                        note=note,
                        message_id=message_id,
                    ),
                )
            return self.send_json(404, {'error': 'Not found'})
        except Exception as error:
            return self.send_json(400, {'error': str(error)[:200]})
    def _dispatch_alert_email(self, data, default_subject, default_title, default_status, veh_b64, plate_b64, html_builder, save_dispatch):
        """Validate recipients, render alert HTML, relay to port 31040, and record audit log."""
        to_list = _parse_email_list(data.get('to'))
        if not to_list:
            return self.send_json(400, {'error': "At least one valid recipient email ('to') is required."})
        cc_list = _parse_email_list(data.get('cc'))
        subject = str(data.get('subject') or default_subject).strip()
        title = str(data.get('title') or default_title).strip()
        summary = str(data.get('summary') or '').strip()
        status_tag = str(data.get('status') or default_status).strip()
        metadata = dict(data.get('metadata') or {})
        note = str(data.get('note') or '').strip()
        if note:
            metadata['Dispatcher Note'] = note

        custom_html = html_builder(subject, title, summary, metadata, status_tag, bool(plate_b64), bool(veh_b64))
        dispatch_payload = {
            'to': to_list,
            'cc': cc_list,
            'subject': subject,
            'alert_type': 'general_alert',
            'title': title,
            'summary': summary,
            'metadata': metadata,
            'face_crop_base64': plate_b64,
            'body_crop_base64': veh_b64,
            'custom_html': custom_html,
        }
        try:
            resp = relay_email_dispatch(dispatch_payload)
        except RuntimeError as err:
            return self.send_json(502, {'error': str(err)[:300]})
        saved = save_dispatch(to_list, subject, note, str(resp.get('message_id') or ''))
        return self.send_json(200, {
            'success': True,
            'message_id': resp.get('message_id'),
            'to': to_list,
            'cc': cc_list,
            'images_attached': {'plate_crop': bool(plate_b64), 'vehicle_photo': bool(veh_b64)},
            'dispatch': saved,
        })
def _start_cache_warmer():
    """Keep heavy analytics/gate caches hot and run periodic 30-day DB retention pruning."""
    def _loop():
        time.sleep(2.0)
        while True:
            try:
                cur_store = Handler.store
                if cur_store is not None:
                    cur_store.maybe_prune_retention()
                    for win_spec, heavy in ((('hours', 168.0), True), (('hours', 24.0), False)):
                        cur_store._cached_fetch(
                            ('http_analytics', win_spec),
                            ('meta', 'sightings'),
                            lambda ws=win_spec, h=heavy: _serialize_json_bundle(_compute_analytics_sql(cur_store, ws), heavy=h),
                            max_age_on_clean=15.0 if heavy else 3.0,
                            min_fresh_on_dirty=12.0 if heavy else 2.0,
                            swr_max_age=30.0 if heavy else 4.0,
                        )
                        if heavy:
                            bounds = _resolve_win_spec(win_spec)
                            cur_store._cached_fetch(
                                ('vc_summary', win_spec, 'auto', 60, None, None),
                                ('meta', 'vc'),
                                lambda b=bounds: cur_store.vehicle_counts_summary(from_ts=b[0], to_ts=b[1], granularity='auto', event_limit=60),
                                max_age_on_clean=12.0,
                                min_fresh_on_dirty=8.0,
                                swr_max_age=25.0,
                            )
            except Exception:
                pass
            time.sleep(15.0)
    threading.Thread(target=_loop, daemon=True).start()

def main():
    store = Store(DB_PATH)
    engine = Engine(store)
    Handler.store = store
    Handler.engine = engine
    engine.sync()
    _start_cache_warmer()
    bind = os.environ.get('TRACKER_BIND', '0.0.0.0')
    port = int(os.environ.get('TRACKER_PORT', '8176'))
    print(f'Vehicle tracker ready on {bind}:{port}', flush=True)
    ThreadingHTTPServer((bind, port), Handler).serve_forever()
if __name__ == '__main__':
    main()