/* Vehicle Journey Tracker — full React SPA
   Features:
   - Dynamic Camera Grid: 1 feed (focus), 2 feeds (entry + exit), or all 4 feeds, with add/remove slot controls and auto-enlarge
   - Full-screen mode for any camera stream
   - Continuous background GPU inference across all cameras
   - Vehicle Journeys table with smart camera-wise filtering, status filtering, and pagination (eliminates vertical stretching)
   - Clickable Plate Sightings lightbox modal showing vehicle crop, plate crop, timestamp, and confidence
   - Live KPI cards, engine status, and journey rules
*/
import React, { useState, useEffect, useRef, useCallback, useMemo } from 'react';
import ReactDOM from 'react-dom/client';
import './theme.css';
import * as XLSX from 'xlsx';

const API = '/api';
const POLL_INTERVAL = 4000;

/* ── Helpers ─────────────────────────────────────────────── */

function ts(ms) {
  if (!ms) return '—';
  const d = new Date(ms);
  return d.toLocaleTimeString('en-IN', { timeZone: 'Asia/Kolkata', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: true });
}

function tsDate(ms) {
  if (!ms) return '—';
  const d = new Date(ms);
  return d.toLocaleDateString('en-IN', { timeZone: 'Asia/Kolkata', day: '2-digit', month: 'short', year: 'numeric' }) + ' ' + ts(ms);
}

function dwell(ms) {
  if (!ms && ms !== 0) return '—';
  const s = Math.floor(ms / 1000);
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${s % 60}s`;
  const h = Math.floor(m / 60);
  if (h < 24) return `${h}h ${m % 60}m`;
  const d = Math.floor(h / 24);
  return `${d}d ${h % 24}h ${m % 60}m`;
}

function formatMinsLabel(mins) {
  const m = Number(mins || 0);
  if (!Number.isFinite(m) || m <= 0) return '—';
  if (m < 60) return `${Math.round(m)}m`;
  if (m < 1440) {
    const h = Math.floor(m / 60);
    const rem = Math.round(m % 60);
    return rem ? `${h}h ${rem}m` : `${h}h`;
  }
  const d = Math.floor(m / 1440);
  const remH = Math.floor((m % 1440) / 60);
  return remH ? `${d}d ${remH}h` : `${d}d`;
}

function rectToPolyPts(rect) {
  if (!Array.isArray(rect) || rect.length !== 4) return null;
  const x1 = Number(Math.max(0, Math.min(1, Number(rect[0]) || 0)).toFixed(4));
  const y1 = Number(Math.max(0, Math.min(1, Number(rect[1]) || 0)).toFixed(4));
  const x2 = Number(Math.max(0, Math.min(1, Number(rect[2]) || 0)).toFixed(4));
  const y2 = Number(Math.max(0, Math.min(1, Number(rect[3]) || 0)).toFixed(4));
  const lx1 = Math.min(x1, x2), lx2 = Math.max(x1, x2);
  const ly1 = Math.min(y1, y2), ly2 = Math.max(y1, y2);
  if (lx2 - lx1 < 0.02 || ly2 - ly1 < 0.02) return null;
  return [[lx1, ly1], [lx2, ly1], [lx2, ly2], [lx1, ly2]];
}

function polyBoundsRect(pts) {
  if (!Array.isArray(pts) || pts.length < 3) return [0.16, 0.34, 0.72, 0.88];
  const xs = pts.map(p => p[0]);
  const ys = pts.map(p => p[1]);
  return [
    Number(Math.min(...xs).toFixed(4)),
    Number(Math.min(...ys).toFixed(4)),
    Number(Math.max(...xs).toFixed(4)),
    Number(Math.max(...ys).toFixed(4)),
  ];
}

function pointInPoly(px, py, pts) {
  if (!Array.isArray(pts) || pts.length < 3) return false;
  let inside = false;
  let [x1, y1] = pts[pts.length - 1];
  for (const [x2, y2] of pts) {
    if ((y2 > py) !== (y1 > py)) {
      const xi = ((x1 - x2) * (py - y2)) / (Math.abs(y1 - y2) > 1e-12 ? (y1 - y2) : 1e-12) + x2;
      if (px <= xi) inside = !inside;
    }
    x1 = x2;
    y1 = y2;
  }
  return inside;
}

const DEFAULT_MASTER_ZONE_PTS = [[0.14, 0.26], [0.86, 0.26], [0.90, 0.92], [0.10, 0.92]];
const DEFAULT_STANDING_ZONE_PTS = [[0.15, 0.32], [0.85, 0.32], [0.88, 0.90], [0.12, 0.90]];

function parseZonePolygonSafe(raw) {
  if (!raw) return null;
  try {
    const arr = typeof raw === 'string' ? JSON.parse(raw) : raw;
    if (!Array.isArray(arr)) return null;
    if (arr.length === 4 && arr.every(v => typeof v === 'number')) {
      return rectToPolyPts(arr);
    }
    if (arr.length < 3) return null;
    const pts = [];
    for (const p of arr.slice(0, 20)) {
      const px = Array.isArray(p) ? p[0] : p?.x;
      const py = Array.isArray(p) ? p[1] : p?.y;
      const nx = Number(px);
      const ny = Number(py);
      if (!Number.isFinite(nx) || !Number.isFinite(ny)) return null;
      pts.push([
        Number(Math.max(0, Math.min(1, nx)).toFixed(4)),
        Number(Math.max(0, Math.min(1, ny)).toFixed(4)),
      ]);
    }
    return pts.length >= 3 ? pts : null;
  } catch { }
  return null;
}

function parseMasterZoneSafe(raw) {
  return parseZonePolygonSafe(raw);
}

const ZONE_VEHICLE_CHOICES = [
  { key: 'ambulance', icon: '🚑', label: 'Ambulance' },
  { key: 'car', icon: '🚗', label: 'Car' },
  { key: 'bike', icon: '🏍️', label: 'Bike / 2W' },
  { key: 'auto', icon: '🛺', label: 'Auto' },
];

const ZONE_COLORS = ['#10b981', '#0284c7', '#8b5cf6', '#f59e0b', '#ec4899', '#14b8a6'];

function parseReservedZonesSafe(raw) {
  if (!raw) return [];
  try {
    const arr = typeof raw === 'string' ? JSON.parse(raw) : raw;
    if (!Array.isArray(arr)) return [];
    const validKeys = new Set(ZONE_VEHICLE_CHOICES.map(v => v.key));
    const out = [];
    for (let idx = 0; idx < arr.slice(0, 12).length; idx++) {
      const it = arr[idx];
      if (!it || typeof it !== 'object') continue;
      const pts = parseZonePolygonSafe(Array.isArray(it.points) && it.points.length >= 3 ? it.points : it.rect);
      if (!pts) continue;
      const rawAllowed = Array.isArray(it.allowed_types)
        ? it.allowed_types
        : (it.allowed_type ? [it.allowed_type] : ['ambulance']);
      const allowed = [...new Set(rawAllowed.map(v => String(v || '').toLowerCase()).filter(v => validKeys.has(v)))];
      if (allowed.length === 0) allowed.push('ambulance');
      const gSec = Number(it.grace_sec);
      out.push({
        id: String(it.id || `rz_${idx + 1}`).replace(/[^A-Za-z0-9_-]/g, '') || `rz_${idx + 1}`,
        name: String(it.name || `Zone ${idx + 1}`).trim().slice(0, 48) || `Zone ${idx + 1}`,
        points: pts,
        rect: polyBoundsRect(pts),
        allowed_types: allowed,
        grace_sec: Number.isFinite(gSec) ? Math.max(3, Math.min(600, Math.round(gSec))) : 15,
        enabled: it.enabled !== false,
        email_to: String(it.email_to || '').trim().slice(0, 240),
      });
    }
    return out;
  } catch {
    return [];
  }
}

function formatDurationSecs(secVal, minsFallback = 0) {
  const s = Math.max(0, Math.round(secVal != null ? Number(secVal) : (Number(minsFallback || 0) * 60)));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  const remS = s % 60;
  if (m < 60) return remS ? `${m}m ${remS}s` : `${m}m`;
  const h = Math.floor(m / 60);
  const remM = m % 60;
  return remM ? `${h}h ${remM}m` : `${h}h`;
}

function roleColor(role) {
  if (role === 'entry') return 'var(--teal)';
  if (role === 'exit') return 'var(--gold)';
  if (role === 'basement_entry' || role === 'basement') return '#ea580c';
  if (role === 'basement_exit') return '#d97706';
  return 'var(--purple)';
}

const CAMERA_ROLE_OPTIONS = [
  { value: 'entry', label: '🟢 Entry Gate' },
  { value: 'exit', label: '🔵 Exit Gate' },
  { value: 'porch', label: '🟣 Main Porch / Drop-off' },
  { value: 'basement_entry', label: '🟠 Basement Entry' },
  { value: 'basement_exit', label: '🟡 Basement Exit' },
  { value: 'emergency', label: '🔴 Emergency Drop-off' },
  { value: 'checkpoint', label: '📍 General Checkpoint' },
];

const COUNTABLE_CAMERA_ROLES = new Set(['entry', 'exit', 'basement_entry', 'basement_exit', 'basement']);

function normalizeCameraRole(role) {
  const r = String(role || 'checkpoint').toLowerCase();
  return r === 'basement' ? 'basement_entry' : r;
}

function formatRoleLabel(role) {
  if (role === 'basement_entry' || role === 'basement') return 'basement entry';
  if (role === 'basement_exit') return 'basement exit';
  return role || 'checkpoint';
}

function getDirectionMeta(dir) {
  if (dir === 'incoming') return { label: 'INCOMING', pill: 'in' };
  if (dir === 'outgoing') return { label: 'OUTGOING', pill: 'out' };
  if (dir === 'basement_incoming') return { label: 'BASEMENT ENTRY', pill: 'base-in' };
  if (dir === 'basement_outgoing') return { label: 'BASEMENT EXIT', pill: 'base-out' };
  return { label: String(dir || '').toUpperCase(), pill: 'out' };
}

function GateCountingFields({ role, gateGroup, setGateGroup, countEnabled, setCountEnabled }) {
  if (!COUNTABLE_CAMERA_ROLES.has(role)) return null;
  const isBasement = role === 'basement_entry' || role === 'basement_exit' || role === 'basement';
  return (
    <div style={{ padding: '10px 12px', background: '#f8fafd', border: '1px solid #e1e7f0', borderRadius: 8, marginBottom: 12 }}>
      <div className="field" style={{ marginBottom: 8 }}>
        <span>Gate / Location Group (Optional)</span>
        <input
          placeholder={isBasement ? 'e.g. Basement Gate (blank = auto-dedup same-direction)' : 'e.g. Main Gate (blank = auto-dedup all same-role cameras)'}
          value={gateGroup}
          onChange={e => setGateGroup(e.target.value)}
        />
        <small style={{ color: '#64748b', fontSize: 10 }}>
          Cameras with the same Role &amp; Group merge into 1 physical vehicle count.
        </small>
      </div>
      <label className="check">
        <input type="checkbox" checked={countEnabled} onChange={e => setCountEnabled(e.target.checked)} />
        Save counts to Gate History DB (uncheck for Live-Only ANPR)
      </label>
    </div>
  );
}

function PolygonZoneModal({
  open,
  mode = 'master',
  stream,
  initialZone,
  masterZoneEnabled = false,
  masterZone = '',
  onSave,
  onClose,
}) {
  const isMaster = mode === 'master';
  const defaultPts = isMaster ? DEFAULT_MASTER_ZONE_PTS : DEFAULT_STANDING_ZONE_PTS;
  const accent = isMaster ? '#14b8a6' : '#f59e0b';
  const accentDark = isMaster ? '#0d9488' : '#d97706';
  const fillRgba = isMaster ? 'rgba(20, 184, 166, 0.14)' : 'rgba(245, 158, 11, 0.18)';
  const mzRefPts = useMemo(() => (!isMaster && masterZoneEnabled ? parseMasterZoneSafe(masterZone) : null), [isMaster, masterZoneEnabled, masterZone]);

  const [pts, setPts] = useState(() => parseZonePolygonSafe(initialZone) || defaultPts);
  const [activeIdx, setActiveIdx] = useState(0);
  const [dragIdx, setDragIdx] = useState(null);
  const [snapVer, setSnapVer] = useState(() => Date.now());
  const [snapFailed, setSnapFailed] = useState(false);
  const imgBoxRef = useRef(null);
  const wasOpenRef = useRef(false);

  const getRel = useCallback((clientX, clientY) => {
    const rect = imgBoxRef.current?.getBoundingClientRect();
    if (!rect || !rect.width || !rect.height) return [0.5, 0.5];
    const x = Math.max(0.01, Math.min(0.99, (clientX - rect.left) / rect.width));
    const y = Math.max(0.01, Math.min(0.99, (clientY - rect.top) / rect.height));
    return [Number(x.toFixed(4)), Number(y.toFixed(4))];
  }, []);

  useEffect(() => {
    if (!open) {
      wasOpenRef.current = false;
      setDragIdx(null);
      return;
    }
    if (wasOpenRef.current) return;
    wasOpenRef.current = true;
    const parsed = parseZonePolygonSafe(initialZone) || defaultPts;
    setPts(parsed);
    setActiveIdx(0);
    setDragIdx(null);
    setSnapVer(Date.now());
    setSnapFailed(false);
  }, [open, initialZone, defaultPts]);

  useEffect(() => {
    if (dragIdx === null) return undefined;
    const onMove = (e) => {
      const [nx, ny] = getRel(e.clientX, e.clientY);
      setPts(prev => prev.map((p, i) => (i === dragIdx ? [nx, ny] : p)));
    };
    const onUp = () => setDragIdx(null);
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
  }, [dragIdx, getRel]);

  if (!open) return null;

  const handleCanvasClick = (e) => {
    if (dragIdx !== null) return;
    const [nx, ny] = getRel(e.clientX, e.clientY);
    setPts(prev => prev.map((p, i) => (i === activeIdx ? [nx, ny] : p)));
    setActiveIdx(i => (i + 1) % pts.length);
  };

  const handleAddCorner = () => {
    if (pts.length >= 20) return;
    const idx = Math.min(activeIdx, pts.length - 1);
    const nextIdx = (idx + 1) % pts.length;
    const mid = [
      Number(((pts[idx][0] + pts[nextIdx][0]) * 0.5).toFixed(4)),
      Number(((pts[idx][1] + pts[nextIdx][1]) * 0.5).toFixed(4)),
    ];
    const nextPts = [...pts.slice(0, idx + 1), mid, ...pts.slice(idx + 1)];
    setPts(nextPts);
    setActiveIdx(idx + 1);
  };

  const handleRemoveCorner = () => {
    if (pts.length <= 3) return;
    const rmIdx = Math.min(activeIdx, pts.length - 1);
    const nextPts = pts.filter((_, i) => i !== rmIdx);
    setPts(nextPts);
    setActiveIdx(Math.max(0, rmIdx % nextPts.length));
  };

  const polyStr = pts.map(p => `${(p[0] * 100).toFixed(2)},${(p[1] * 100).toFixed(2)}`).join(' ');
  const mzPolyStr = mzRefPts ? mzRefPts.map(p => `${(p[0] * 100).toFixed(2)},${(p[1] * 100).toFixed(2)}`).join(' ') : '';
  const snapUrl = stream ? `${API}/devices/${stream}/frame.jpg?t=${snapVer}` : null;
  const serializedZone = JSON.stringify(pts.map(p => [Number(p[0].toFixed(4)), Number(p[1].toFixed(4))]));

  return (
    <div className="modal-overlay" style={{ zIndex: 10025 }} onClick={onClose}>
      <div className="card modal-box" style={{ width: 700, maxWidth: '95vw' }} onClick={e => e.stopPropagation()}>
        <div className="head">
          <div>
            <h3>{isMaster ? `🔲 Draw Master Detection Zone (${pts.length}-Point Polygon)` : `⏸️ Draw Standing Detection Zone (${pts.length}-Point Polygon)`}</h3>
            <small>
              {isMaster
                ? `Drag corners P1–P${pts.length} or click image to set the selected point. Vehicles outside the bright area are ignored across counting, ANPR, overcrowding, standing, speed & zones.`
                : `Drag corners P1–P${pts.length} or add corners to shape the exact parking/standing polygon. If Master Zone is active, Standing operates inside Master Zone ∩ this polygon.`}
            </small>
          </div>
          <button type="button" className="btn sm" onClick={onClose}>✕</button>
        </div>

        <div style={{ padding: 14, display: 'grid', gap: 12 }}>
          <div
            ref={imgBoxRef}
            onClick={handleCanvasClick}
            style={{
              position: 'relative', width: '100%', aspectRatio: '16 / 9',
              background: '#0b1220', borderRadius: 10, overflow: 'hidden',
              cursor: dragIdx !== null ? 'grabbing' : 'crosshair', userSelect: 'none', border: '1px solid #cbd5e1'
            }}
          >
            {snapUrl && !snapFailed ? (
              <img
                src={snapUrl}
                alt="Camera snapshot"
                style={{ width: '100%', height: '100%', objectFit: 'fill', display: 'block', pointerEvents: 'none' }}
                onError={() => setSnapFailed(true)}
              />
            ) : (
              <div style={{ position: 'absolute', inset: 0, display: 'grid', placeItems: 'center', color: '#94a3b8', fontSize: 12 }}>
                Live snapshot available after camera starts streaming — adjust polygon corners below.
              </div>
            )}
            <svg viewBox="0 0 100 100" preserveAspectRatio="none" style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', pointerEvents: 'none' }}>
              <defs>
                <mask id={`pz-cutout-${mode}`}>
                  <rect x="0" y="0" width="100" height="100" fill="white" />
                  <polygon points={polyStr} fill="black" />
                </mask>
              </defs>
              <rect x="0" y="0" width="100" height="100" fill="rgba(2, 6, 23, 0.50)" mask={`url(#pz-cutout-${mode})`} />
              {mzPolyStr && (
                <polygon points={mzPolyStr} fill="none" stroke="#14b8a6" strokeWidth="0.6" strokeDasharray="2 1.2" />
              )}
              <polygon points={polyStr} fill={fillRgba} stroke={accent} strokeWidth="0.75" />
            </svg>
            {pts.map((p, idx) => (
              <button
                key={idx}
                type="button"
                title={`Drag P${idx + 1}`}
                onMouseDown={(e) => {
                  e.stopPropagation();
                  setActiveIdx(idx);
                  setDragIdx(idx);
                }}
                onClick={(e) => {
                  e.stopPropagation();
                  setActiveIdx(idx);
                }}
                style={{
                  position: 'absolute',
                  left: `${p[0] * 100}%`,
                  top: `${p[1] * 100}%`,
                  transform: 'translate(-50%, -50%)',
                  width: activeIdx === idx ? 20 : 16,
                  height: activeIdx === idx ? 20 : 16,
                  borderRadius: '999px',
                  border: '2px solid #ffffff',
                  background: activeIdx === idx ? '#ef4444' : accentDark,
                  color: '#fff',
                  fontSize: 9,
                  fontWeight: 800,
                  cursor: 'grab',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  boxShadow: '0 1px 4px rgba(0,0,0,0.45)',
                  padding: 0,
                }}
              >
                {idx + 1}
              </button>
            ))}
          </div>

          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap', background: '#f8fafd', padding: '10px 12px', borderRadius: 8, border: '1px solid #e2e8f0' }}>
            <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap', alignItems: 'center' }}>
              {pts.map((_, idx) => (
                <button
                  key={idx}
                  type="button"
                  className={`vc-range-btn ${activeIdx === idx ? 'active' : ''}`}
                  onClick={() => setActiveIdx(idx)}
                >
                  P{idx + 1}
                </button>
              ))}
            </div>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              <button type="button" className="btn sm" onClick={handleAddCorner} disabled={pts.length >= 20}>+ Add Corner</button>
              <button type="button" className="btn sm" onClick={handleRemoveCorner} disabled={pts.length <= 3}>− Remove Corner</button>
              <button type="button" className="btn sm" onClick={() => { setPts(defaultPts); setActiveIdx(0); }}>Reset 4 Corners</button>
              {stream && <button type="button" className="btn sm" onClick={() => { setSnapFailed(false); setSnapVer(Date.now()); }}>↻ Refresh Snapshot</button>}
            </div>
          </div>

          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
            {isMaster ? (
              <button
                type="button"
                className="btn sm"
                onClick={() => onSave({ enabled: false, zone: serializedZone })}
                title="Keep polygon saved and switch camera back to Full Frame"
              >
                🌐 Switch to Full Frame (Keep Polygon)
              </button>
            ) : (
              <button
                type="button"
                className="btn sm"
                onClick={() => onSave({ enabled: false, zone: '' })}
                title="Clear Standing polygon and monitor entire active scope"
              >
                🌐 Use Active Scope (No Sub-Zone)
              </button>
            )}
            <div style={{ display: 'flex', gap: 8 }}>
              <button type="button" className="btn" onClick={onClose}>Cancel</button>
              <button
                type="button"
                className="btn primary"
                onClick={() => onSave({ enabled: true, zone: serializedZone })}
              >
                {isMaster ? '✓ Enable & Apply Master Zone' : `✓ Apply Standing Polygon (${pts.length} pts)`}
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

function ReservedZonesModal({ open, stream, initialZones, rules, masterZoneEnabled = false, masterZone = '', onSave, onClose }) {
  const [zones, setZones] = useState([]);
  const [selIdx, setSelIdx] = useState(0);
  const [activePtIdx, setActivePtIdx] = useState(0);
  const [dragOp, setDragOp] = useState(null); // { mode: 'move'|'vertex'|'draw', idx, ptIdx, startPt, startPts }
  const [snapVer, setSnapVer] = useState(() => Date.now());
  const [snapFailed, setSnapFailed] = useState(false);
  const imgBoxRef = useRef(null);
  const wasOpenRef = useRef(false);
  const mzRefPts = useMemo(() => (masterZoneEnabled ? parseMasterZoneSafe(masterZone) : null), [masterZoneEnabled, masterZone]);

  const makeDefaultZone = (idx) => {
    const off = (idx % 4) * 0.05;
    const x1 = Number(Math.min(0.58, 0.16 + off).toFixed(4));
    const y1 = Number(Math.min(0.54, 0.30 + off).toFixed(4));
    const x2 = Number(Math.min(0.94, 0.62 + off).toFixed(4));
    const y2 = Number(Math.min(0.92, 0.84 + off).toFixed(4));
    const pts = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]];
    return {
      id: `rz_${Date.now().toString(36).slice(-4)}_${idx + 1}`,
      name: `Reserved Zone ${idx + 1}`,
      points: pts,
      rect: polyBoundsRect(pts),
      allowed_types: ['ambulance'],
      grace_sec: 15,
      enabled: true,
      email_to: '',
    };
  };

  useEffect(() => {
    if (!open) {
      wasOpenRef.current = false;
      setDragOp(null);
      return;
    }
    if (wasOpenRef.current) return;
    wasOpenRef.current = true;
    const parsed = parseReservedZonesSafe(initialZones);
    setZones(parsed.length > 0 ? parsed : [makeDefaultZone(0)]);
    setSelIdx(0);
    setActivePtIdx(0);
    setDragOp(null);
    setSnapFailed(false);
    setSnapVer(Date.now());
  }, [open, initialZones]);

  const getRel = useCallback((clientX, clientY) => {
    const rect = imgBoxRef.current?.getBoundingClientRect();
    if (!rect || !rect.width || !rect.height) return [0.5, 0.5];
    return [
      Number(Math.max(0.01, Math.min(0.99, (clientX - rect.left) / rect.width)).toFixed(4)),
      Number(Math.max(0.01, Math.min(0.99, (clientY - rect.top) / rect.height)).toFixed(4)),
    ];
  }, []);

  useEffect(() => {
    if (!dragOp) return undefined;
    const onMove = (e) => {
      const [nx, ny] = getRel(e.clientX, e.clientY);
      const { mode, idx, ptIdx, startPt, startPts } = dragOp;
      const [sx, sy] = startPt || [nx, ny];
      setZones(prev => prev.map((z, i) => {
        if (i !== idx) return z;
        let nextPts = z.points || rectToPolyPts(z.rect) || DEFAULT_MASTER_ZONE_PTS;
        if (mode === 'vertex') {
          nextPts = nextPts.map((p, pi) => (pi === ptIdx ? [nx, ny] : p));
        } else if (mode === 'move' && Array.isArray(startPts)) {
          const xs = startPts.map(p => p[0]);
          const ys = startPts.map(p => p[1]);
          const dx = Math.max(0.01 - Math.min(...xs), Math.min(0.99 - Math.max(...xs), nx - sx));
          const dy = Math.max(0.01 - Math.min(...ys), Math.min(0.99 - Math.max(...ys), ny - sy));
          nextPts = startPts.map(p => [Number((p[0] + dx).toFixed(4)), Number((p[1] + dy).toFixed(4))]);
        } else if (mode === 'draw') {
          const x1 = Number(Math.min(sx, nx).toFixed(4));
          const y1 = Number(Math.min(sy, ny).toFixed(4));
          const x2 = Number(Math.max(sx, nx).toFixed(4));
          const y2 = Number(Math.max(sy, ny).toFixed(4));
          nextPts = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]];
        }
        return { ...z, points: nextPts, rect: polyBoundsRect(nextPts) };
      }));
    };
    const onUp = () => setDragOp(null);
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
  }, [dragOp, getRel]);

  if (!open) return null;
  const activeZone = zones[selIdx] || zones[0] || null;
  const activePts = activeZone ? (activeZone.points || rectToPolyPts(activeZone.rect) || DEFAULT_MASTER_ZONE_PTS) : [];

  const updateActive = (patch) => {
    setZones(prev => prev.map((z, i) => (i === selIdx ? { ...z, ...patch } : z)));
  };

  const updateActivePoints = (nextPts) => {
    const clean = nextPts.map(p => [Number(Math.max(0.01, Math.min(0.99, p[0])).toFixed(4)), Number(Math.max(0.01, Math.min(0.99, p[1])).toFixed(4))]);
    updateActive({ points: clean, rect: polyBoundsRect(clean) });
  };

  const handleMouseDown = (e) => {
    if (e.button !== 0 || zones.length === 0) return;
    e.preventDefault();
    const [nx, ny] = getRel(e.clientX, e.clientY);

    // 1. Check if pointer is inside any existing polygon (selected first) -> move whole polygon
    const order = [selIdx, ...zones.map((_, i) => i).filter(i => i !== selIdx)];
    for (const zi of order) {
      const z = zones[zi];
      if (!z) continue;
      const zPts = z.points || rectToPolyPts(z.rect) || [];
      if (pointInPoly(nx, ny, zPts)) {
        setSelIdx(zi);
        setActivePtIdx(0);
        setDragOp({ mode: 'move', idx: zi, startPt: [nx, ny], startPts: zPts.map(p => [...p]) });
        return;
      }
    }

    // 2. Empty canvas -> draw fresh 4-corner polygon for currently selected zone
    const x2 = Math.min(0.99, Number((nx + 0.04).toFixed(4)));
    const y2 = Math.min(0.99, Number((ny + 0.04).toFixed(4)));
    updateActivePoints([[nx, ny], [x2, ny], [x2, y2], [nx, y2]]);
    setActivePtIdx(0);
    setDragOp({ mode: 'draw', idx: selIdx, startPt: [nx, ny] });
  };

  const handleAddCorner = () => {
    if (!activeZone || activePts.length >= 20) return;
    const idx = Math.min(activePtIdx, activePts.length - 1);
    const nextIdx = (idx + 1) % activePts.length;
    const mid = [
      Number(((activePts[idx][0] + activePts[nextIdx][0]) * 0.5).toFixed(4)),
      Number(((activePts[idx][1] + activePts[nextIdx][1]) * 0.5).toFixed(4)),
    ];
    const nextPts = [...activePts.slice(0, idx + 1), mid, ...activePts.slice(idx + 1)];
    updateActivePoints(nextPts);
    setActivePtIdx(idx + 1);
  };

  const handleRemoveCorner = () => {
    if (!activeZone || activePts.length <= 3) return;
    const rmIdx = Math.min(activePtIdx, activePts.length - 1);
    const nextPts = activePts.filter((_, i) => i !== rmIdx);
    updateActivePoints(nextPts);
    setActivePtIdx(Math.max(0, rmIdx % nextPts.length));
  };

  const handleResetZoneCorners = () => {
    if (!activeZone) return;
    const b = polyBoundsRect(activePts);
    const wOk = (b[2] - b[0]) >= 0.08 && (b[3] - b[1]) >= 0.08;
    const rectPts = wOk ? rectToPolyPts(b) : [[0.16, 0.34], [0.72, 0.34], [0.72, 0.88], [0.16, 0.88]];
    updateActivePoints(rectPts);
    setActivePtIdx(0);
  };

  const toggleAllowedType = (tKey) => {
    if (!activeZone) return;
    const cur = activeZone.allowed_types || [];
    if (cur.includes(tKey)) {
      if (cur.length <= 1) return;
      updateActive({ allowed_types: cur.filter(x => x !== tKey) });
    } else {
      updateActive({ allowed_types: [...cur, tKey] });
    }
  };

  const addZone = () => {
    const nextIdx = zones.length;
    setZones(prev => [...prev, makeDefaultZone(nextIdx)]);
    setSelIdx(nextIdx);
    setActivePtIdx(0);
  };

  const removeActiveZone = () => {
    const nextLen = Math.max(0, zones.length - 1);
    setZones(prev => prev.filter((_, i) => i !== selIdx));
    setSelIdx(Math.max(0, Math.min(selIdx, nextLen - 1)));
    setActivePtIdx(0);
  };

  const snapUrl = stream ? `${API}/devices/${stream}/frame.jpg?t=${snapVer}` : null;
  const mzPolyStr = mzRefPts ? mzRefPts.map(p => `${(p[0] * 100).toFixed(2)},${(p[1] * 100).toFixed(2)}`).join(' ') : '';

  return (
    <div className="modal-overlay" style={{ zIndex: 10030 }} onClick={onClose}>
      <div className="card modal-box modal-flex" style={{ width: 980, maxWidth: '96vw' }} onClick={e => e.stopPropagation()}>
        <div className="head">
          <div>
            <h3>🚧 Configure Reserved Vehicle-Type Parking Zones (Flexible Polygon)</h3>
            <small>Drag numbered corners P1–PN to fit any bay angle, drag inside a polygon to move it, or add/remove corners below. Active Master Zone perimeter shows as a dashed teal guide when enabled.</small>
          </div>
          <button type="button" className="btn sm" onClick={onClose}>✕</button>
        </div>
        <div className="modal-scroll-body" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          {/* Zone selector pills */}
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap', flexShrink: 0 }}>
            {zones.map((z, idx) => {
              const col = ZONE_COLORS[idx % ZONE_COLORS.length];
              const isSel = idx === selIdx;
              return (
                <button
                  key={z.id}
                  type="button"
                  onClick={() => { setSelIdx(idx); setActivePtIdx(0); }}
                  className="btn sm"
                  style={{
                    borderColor: col,
                    background: isSel ? col : '#fff',
                    color: isSel ? '#fff' : '#0f172a',
                    fontWeight: 700,
                    fontSize: 11,
                  }}
                >
                  {z.name} ({z.allowed_types.map(t => t.toUpperCase()).join('/')}) • {(z.points || []).length} pts
                </button>
              );
            })}
            {zones.length < 12 && (
              <button type="button" className="btn sm primary" onClick={addZone}>+ Add Zone</button>
            )}
            {stream && (
              <button type="button" className="btn sm" style={{ marginLeft: 'auto' }} onClick={() => { setSnapFailed(false); setSnapVer(Date.now()); }}>
                ↻ Refresh Snapshot
              </button>
            )}
          </div>

          <div className="rz-editor-grid">
            {/* Left: Interactive polygon canvas */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              <div
                ref={imgBoxRef}
                onMouseDown={handleMouseDown}
                style={{
                  position: 'relative', width: '100%', aspectRatio: '16 / 9',
                  background: '#0b1220', borderRadius: 10, overflow: 'hidden',
                  cursor: dragOp?.mode === 'move' ? 'grabbing' : (activeZone ? 'crosshair' : 'default'),
                  userSelect: 'none', touchAction: 'none', border: '1px solid #cbd5e1',
                }}
              >
                {snapUrl && !snapFailed ? (
                  <img
                    src={snapUrl}
                    alt="Camera snapshot"
                    draggable={false}
                    style={{ width: '100%', height: '100%', objectFit: 'fill', display: 'block', pointerEvents: 'none' }}
                    onLoad={() => setSnapFailed(false)}
                    onError={() => setSnapFailed(true)}
                  />
                ) : (
                  <div style={{ position: 'absolute', inset: 0, display: 'grid', placeItems: 'center', color: '#94a3b8', fontSize: 12, padding: 16, textAlign: 'center' }}>
                    {snapUrl
                      ? 'Live snapshot unavailable — draw polygon corners here or edit zone settings on the right.'
                      : 'Live snapshot available once camera connects — draw polygon corners or adjust zone properties.'}
                  </div>
                )}
                <svg viewBox="0 0 100 100" preserveAspectRatio="none" style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', pointerEvents: 'none' }}>
                  {mzPolyStr && (
                    <polygon points={mzPolyStr} fill="none" stroke="#14b8a6" strokeWidth="0.6" strokeDasharray="2 1.2" />
                  )}
                  {zones.map((z, idx) => {
                    const col = ZONE_COLORS[idx % ZONE_COLORS.length];
                    const isSel = idx === selIdx;
                    const zPts = z.points || rectToPolyPts(z.rect) || DEFAULT_MASTER_ZONE_PTS;
                    const zPolyStr = zPts.map(p => `${(p[0] * 100).toFixed(2)},${(p[1] * 100).toFixed(2)}`).join(' ');
                    const minX = Math.min(...zPts.map(p => p[0]));
                    const minY = Math.min(...zPts.map(p => p[1]));
                    return (
                      <g key={z.id}>
                        <polygon
                          points={zPolyStr}
                          fill={isSel ? `${col}44` : `${col}22`}
                          stroke={col}
                          strokeWidth={isSel ? '0.9' : '0.5'}
                          strokeDasharray={z.enabled ? undefined : '2 1'}
                        />
                        <text x={minX * 100 + 1} y={Math.max(4, minY * 100 + 4)} fill="#fff" fontSize="3.2" fontWeight="bold">
                          {z.name}: {z.allowed_types.map(t => t.toUpperCase()).join('/')} ONLY
                        </text>
                      </g>
                    );
                  })}
                </svg>
                {activeZone && activePts.map((pt, pIdx) => {
                  const col = ZONE_COLORS[selIdx % ZONE_COLORS.length];
                  const isAct = pIdx === activePtIdx;
                  return (
                    <button
                      key={pIdx}
                      type="button"
                      title={`Drag P${pIdx + 1}`}
                      onMouseDown={(e) => {
                        e.stopPropagation();
                        e.preventDefault();
                        setActivePtIdx(pIdx);
                        setDragOp({ mode: 'vertex', idx: selIdx, ptIdx: pIdx, startPt: [pt[0], pt[1]] });
                      }}
                      onClick={(e) => {
                        e.stopPropagation();
                        setActivePtIdx(pIdx);
                      }}
                      style={{
                        position: 'absolute',
                        left: `${pt[0] * 100}%`,
                        top: `${pt[1] * 100}%`,
                        transform: 'translate(-50%, -50%)',
                        width: isAct ? 20 : 16,
                        height: isAct ? 20 : 16,
                        borderRadius: '999px',
                        border: '2px solid #ffffff',
                        background: isAct ? '#ef4444' : col,
                        color: '#fff',
                        fontSize: 9,
                        fontWeight: 800,
                        cursor: 'grab',
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                        boxShadow: '0 1px 4px rgba(0,0,0,0.45)',
                        padding: 0,
                      }}
                    >
                      {pIdx + 1}
                    </button>
                  );
                })}
              </div>

              {activeZone && (
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6, flexWrap: 'wrap', background: '#f8fafd', padding: '7px 10px', borderRadius: 8, border: '1px solid #e2e8f0' }}>
                  <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap', alignItems: 'center' }}>
                    {activePts.map((_, pIdx) => (
                      <button
                        key={pIdx}
                        type="button"
                        className={`vc-range-btn ${activePtIdx === pIdx ? 'active' : ''}`}
                        onClick={() => setActivePtIdx(pIdx)}
                      >
                        P{pIdx + 1}
                      </button>
                    ))}
                  </div>
                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                    <button type="button" className="btn sm" onClick={handleAddCorner} disabled={activePts.length >= 20}>+ Add Corner</button>
                    <button type="button" className="btn sm" onClick={handleRemoveCorner} disabled={activePts.length <= 3}>− Remove Corner</button>
                    <button type="button" className="btn sm" onClick={handleResetZoneCorners}>Reset 4 Corners</button>
                  </div>
                </div>
              )}
            </div>

            {/* Right: Zone Name, Grace, Allowed Vehicle Types, Email Recipients */}
            {activeZone ? (
              <div style={{ background: '#f8fafd', border: '1px solid #dbe4f0', borderRadius: 10, padding: 12, display: 'flex', flexDirection: 'column', gap: 10 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                  <div className="field" style={{ flex: 2, minWidth: 140, margin: 0 }}>
                    <span>Zone Name</span>
                    <input
                      value={activeZone.name}
                      placeholder="e.g. Ambulance Bay"
                      onChange={e => updateActive({ name: e.target.value.slice(0, 48) })}
                    />
                  </div>
                  <div className="field" style={{ width: 112, margin: 0 }}>
                    <span>Parked Grace (sec)</span>
                    <input
                      type="number"
                      min={3}
                      max={600}
                      value={activeZone.grace_sec}
                      onChange={e => updateActive({ grace_sec: Math.max(3, Math.min(600, Number(e.target.value) || 15)) })}
                    />
                  </div>
                </div>

                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
                  <label className="check" style={{ margin: 0 }}>
                    <input type="checkbox" checked={activeZone.enabled} onChange={e => updateActive({ enabled: e.target.checked })} />
                    <span>Zone Active</span>
                  </label>
                  <button type="button" className="btn sm danger" onClick={removeActiveZone}>
                    🗑 Remove Zone
                  </button>
                </div>

                <div>
                  <div style={{ fontSize: 10, fontWeight: 800, color: '#475569', textTransform: 'uppercase', marginBottom: 6 }}>
                    Allowed Vehicle Type(s) — any other parked type alerts!
                  </div>
                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                    {ZONE_VEHICLE_CHOICES.map(ch => {
                      const allowed = (activeZone.allowed_types || []).includes(ch.key);
                      return (
                        <button
                          key={ch.key}
                          type="button"
                          onClick={() => toggleAllowedType(ch.key)}
                          className="btn sm"
                          style={{
                            padding: '6px 10px',
                            background: allowed ? '#ecfdf5' : '#fff',
                            borderColor: allowed ? '#10b981' : '#cbd5e1',
                            color: allowed ? '#047857' : '#64748b',
                            fontWeight: 700,
                          }}
                        >
                          {allowed ? '✓ ' : ''}{ch.icon} {ch.label}
                        </button>
                      );
                    })}
                  </div>
                </div>

                <AutoEmailRecipientsField
                  value={activeZone.email_to || ''}
                  onChange={val => updateActive({ email_to: val })}
                />
              </div>
            ) : (
              <div className="notice" style={{ background: '#f8fafc', borderColor: '#e2e8f0', color: '#475569' }}>
                All reserved zones cleared. Click <b>+ Add Zone</b> above to create a bay or save to disable zone checks on this camera.
              </div>
            )}
          </div>
        </div>
        <div className="modal-foot" style={{ justifyContent: 'flex-end', gap: 8 }}>
          <button type="button" className="btn" onClick={onClose}>Cancel</button>
          <button type="button" className="btn primary" onClick={() => onSave(zones)}>
            ✓ Save Reserved Zones ({zones.length})
          </button>
        </div>
      </div>
    </div>
  );
}

const QUICK_EMAIL_PRESETS = [
  { label: '+ Emergency Desk', email: 'emergency.desk@medanta.org' },
  { label: '+ Security Control', email: 'security.desk@medanta.org' },
  { label: '+ Operations Lead', email: 'ops.lead@medanta.org' },
  { label: '+ My Email', email: 'bellwetherinbox01@gmail.com' },
];

function AutoEmailRecipientsField({ value = '', onChange, label = 'Auto-Email Dispatch Recipients (comma-separated, optional)' }) {
  const addQuickEmail = (email) => {
    const existing = String(value || '').split(',').map(x => x.trim()).filter(Boolean);
    if (!existing.includes(email)) {
      onChange([...existing, email].join(', ').slice(0, 240));
    }
  };
  return (
    <div className="field" style={{ margin: 0, width: '100%' }}>
      <span>{label}</span>
      <input
        value={value || ''}
        placeholder="Leave blank to use Global Rules email, or add e.g. security.desk@medanta.org"
        onChange={e => onChange(e.target.value.slice(0, 240))}
      />
      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginTop: 4 }}>
        {QUICK_EMAIL_PRESETS.map(p => (
          <button key={p.email} type="button" className="btn sm" style={{ fontSize: 10, padding: '2px 8px' }} onClick={() => addQuickEmail(p.email)}>
            {p.label}
          </button>
        ))}
      </div>
    </div>
  );
}

function CameraComplianceFields({
  stream,
  masterZoneEnabled, setMasterZoneEnabled,
  masterZone, setMasterZone,
  anpr, setAnpr,
  crowdDetection, setCrowdDetection,
  crowdEmailTo = '', setCrowdEmailTo,
  standingEnabled, setStandingEnabled,
  standingLimitMin, setStandingLimitMin,
  standingZone, setStandingZone,
  standingEmailTo = '', setStandingEmailTo,
  speedEnabled, setSpeedEnabled,
  speedLimitKmh, setSpeedLimitKmh,
  speedCalib, setSpeedCalib,
  speedEmailTo = '', setSpeedEmailTo,
  reservedZones = [], setReservedZones,
  rules,
}) {
  const [standingModalOpen, setStandingModalOpen] = useState(false);
  const [rzModalOpen, setRzModalOpen] = useState(false);
  const [mzModalOpen, setMzModalOpen] = useState(false);
  const defStand = rules?.standing_limit_min ?? 10;
  const defSpeed = rules?.speed_limit_kmh ?? 20;
  const defCrowdMax = rules?.crowd_max_vehicles ?? 5;
  const defCrowdSec = rules?.crowd_min_seconds ?? 5;
  const mzPts = useMemo(() => parseMasterZoneSafe(masterZone), [masterZone]);
  const standingPts = useMemo(() => parseZonePolygonSafe(standingZone), [standingZone]);
  const rzList = useMemo(() => parseReservedZonesSafe(reservedZones), [reservedZones]);
  const rzActive = rzList.some(z => z.enabled !== false);
  const [rzExpanded, setRzExpanded] = useState(rzActive);
  useEffect(() => {
    setRzExpanded(rzActive);
  }, [stream, rzActive]);

  return (
    <div style={{ padding: '10px 12px', background: '#f8fafd', border: '1px solid #dbe4f0', borderRadius: 8, marginBottom: 12, display: 'grid', gap: 10 }}>
      <div style={{ fontSize: 10, fontWeight: 800, color: '#334155', textTransform: 'uppercase', letterSpacing: 0.4 }}>
        Smart Monitoring Features (Per Camera)
      </div>

      {/* 0. Switchable Master Detection Zone */}
      <div style={{ padding: '8px 10px', background: '#fff', border: masterZoneEnabled ? '1.5px solid #14b8a6' : '1px solid #e2e8f0', borderRadius: 7 }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <span style={{ fontSize: 12, fontWeight: 700, color: '#0f172a' }}>🔲 Master Detection Scope</span>
            {masterZoneEnabled && mzPts && (
              <span className="badge" style={{ background: '#ccfbf1', color: '#0f766e', fontSize: 9 }}>
                Active • {mzPts.length} pts
              </span>
            )}
          </div>
          <div style={{ display: 'flex', gap: 4 }}>
            <button
              type="button"
              className={`vc-range-btn ${!masterZoneEnabled ? 'active' : ''}`}
              onClick={() => setMasterZoneEnabled && setMasterZoneEnabled(false)}
            >
              Full Frame
            </button>
            <button
              type="button"
              className={`vc-range-btn ${masterZoneEnabled ? 'active' : ''}`}
              onClick={() => {
                if (!mzPts && setMasterZone) setMasterZone(JSON.stringify(DEFAULT_MASTER_ZONE_PTS));
                if (setMasterZoneEnabled) setMasterZoneEnabled(true);
              }}
            >
              Master Zone Only
            </button>
          </div>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap', marginTop: 6 }}>
          <small style={{ color: '#64748b', fontSize: 10, flex: 1 }}>
            {masterZoneEnabled
              ? 'All features below (ANPR, Crowd, Standing, Speed, Reserved Zones & Long-Stay entries) run strictly inside this Master Polygon.'
              : 'All features below scan the full camera frame. Switch to Master Zone Only to restrict every feature to your drawn polygon.'}
          </small>
          <button type="button" className="btn sm" onClick={() => setMzModalOpen(true)}>
            {mzPts ? `📐 Edit Polygon (${mzPts.length} pts)` : '📐 Draw Master Polygon'}
          </button>
        </div>
      </div>

      {/* Features governed by Master Zone / Detection Scope */}
      <div style={{
        display: 'grid',
        gap: 8,
        paddingLeft: 10,
        borderLeft: masterZoneEnabled ? '3px solid #14b8a6' : '3px solid #cbd5e1',
      }}>
        <div style={{ fontSize: 9, fontWeight: 700, color: masterZoneEnabled ? '#0f766e' : '#64748b', textTransform: 'uppercase', letterSpacing: 0.4 }}>
          {masterZoneEnabled ? '🔲 Active Features Inside Master Zone Only' : '🌐 Active Features Across Full Frame'}
        </div>

        {/* 1. ANPR Enabled */}
        <div style={{ padding: '8px 10px', background: '#fff', border: '1px solid #e2e8f0', borderRadius: 7 }}>
          <label className="check" style={{ paddingBottom: 2 }}>
            <input type="checkbox" checked={Boolean(anpr)} onChange={e => setAnpr && setAnpr(e.target.checked)} />
            <span>🪪 ANPR Enabled (License Plate Recognition, Gate Counts &amp; Journeys)</span>
          </label>
          <div style={{ paddingLeft: 24 }}>
            <small style={{ color: '#64748b', fontSize: 10 }}>
              Detects vehicles &amp; number plates, updates gate counts, and feeds Campus Long-Stay inside the active scope.
            </small>
          </div>
        </div>

        {/* 2. Crowd / Overcrowding Detection */}
        <div style={{ padding: '8px 10px', background: '#fff', border: '1px solid #e2e8f0', borderRadius: 7 }}>
          <label className="check" style={{ paddingBottom: crowdDetection ? 6 : 2 }}>
            <input type="checkbox" checked={Boolean(crowdDetection)} onChange={e => setCrowdDetection && setCrowdDetection(e.target.checked)} />
            <span>🚨 Crowd Detection (Frame Overcrowding Alert)</span>
          </label>
          <div style={{ paddingLeft: 24, display: 'grid', gap: 8 }}>
            <small style={{ color: '#64748b', fontSize: 10 }}>
              Triggers overcrowding alert when &gt; {defCrowdMax} vehicles remain inside active scope for {defCrowdSec}s.
            </small>
            {crowdDetection && (
              <AutoEmailRecipientsField
                value={crowdEmailTo}
                onChange={v => setCrowdEmailTo && setCrowdEmailTo(v)}
              />
            )}
          </div>
        </div>

        {/* 3. Single-Frame Standing Monitor */}
        <div style={{ padding: '8px 10px', background: '#fff', border: '1px solid #e2e8f0', borderRadius: 7 }}>
          <label className="check" style={{ paddingBottom: standingEnabled ? 6 : 0 }}>
            <input type="checkbox" checked={standingEnabled} onChange={e => setStandingEnabled(e.target.checked)} />
            <span>⏸️ Standing in Frame Alert (Vehicle parked in view &gt; time)</span>
          </label>
          {standingEnabled && (
            <div style={{ display: 'grid', gap: 8, paddingLeft: 24 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                <span style={{ fontSize: 10, color: '#64748b', fontWeight: 700 }}>Stand Limit (min):</span>
                <input
                  type="number"
                  min={1}
                  max={43200}
                  placeholder={`Default (${defStand}m)`}
                  value={standingLimitMin}
                  onChange={e => setStandingLimitMin(e.target.value)}
                  style={{ width: 112, padding: '4px 7px', border: '1px solid #cbd5e1', borderRadius: 6, fontSize: 11, fontWeight: 600 }}
                />
                <button type="button" className="btn sm" onClick={() => setStandingModalOpen(true)}>
                  {standingPts ? `📐 Edit Standing Polygon (${standingPts.length} pts)` : '📐 Draw Standing Polygon'}
                </button>
                {standingPts && (
                  <button type="button" className="btn sm" onClick={() => setStandingZone('')}>
                    Clear Sub-Zone
                  </button>
                )}
              </div>
              <AutoEmailRecipientsField
                value={standingEmailTo}
                onChange={v => setStandingEmailTo && setStandingEmailTo(v)}
              />
            </div>
          )}
        </div>

        {/* 4. Speed Limit Monitor (Auto Scope: Master Zone or Full Frame, no zone marking) */}
        <div style={{ padding: '8px 10px', background: '#fff', border: '1px solid #e2e8f0', borderRadius: 7 }}>
          <label className="check" style={{ paddingBottom: speedEnabled ? 6 : 0 }}>
            <input
              type="checkbox"
              checked={speedEnabled}
              onChange={e => setSpeedEnabled(e.target.checked)}
            />
            <span>⚡ Speed Limit Monitor (Auto {masterZoneEnabled ? 'Master Zone' : 'Full Frame'} tracking)</span>
          </label>
          {speedEnabled && (
            <div style={{ display: 'grid', gap: 8, paddingLeft: 24 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                <span style={{ fontSize: 10, color: '#64748b', fontWeight: 700 }}>Speed Limit (km/h):</span>
                <input
                  type="number"
                  min={5}
                  max={200}
                  step={1}
                  placeholder={`Default (${defSpeed} km/h)`}
                  value={speedLimitKmh}
                  onChange={e => setSpeedLimitKmh(e.target.value)}
                  style={{ width: 110, padding: '4px 7px', border: '1px solid #cbd5e1', borderRadius: 6, fontSize: 11, fontWeight: 600 }}
                />
                <small style={{ color: '#64748b', fontSize: 10 }}>
                  Automatically measures across {masterZoneEnabled ? 'Master Zone Only' : 'Full Frame'} — no speed zone marking required.
                </small>
              </div>
              <AutoEmailRecipientsField
                value={speedEmailTo}
                onChange={v => setSpeedEmailTo && setSpeedEmailTo(v)}
              />
            </div>
          )}
        </div>

        {/* 5. Reserved Vehicle-Type Parking Zones */}
        <div style={{ padding: '8px 10px', background: '#fff', border: '1px solid #e2e8f0', borderRadius: 7 }}>
          <label className="check" style={{ paddingBottom: rzExpanded ? 6 : 0 }}>
            <input
              type="checkbox"
              checked={rzExpanded}
              onChange={e => {
                const checked = e.target.checked;
                setRzExpanded(checked);
                if (setReservedZones && rzList.length > 0) {
                  setReservedZones(rzList.map(z => ({ ...z, enabled: checked })));
                }
              }}
            />
            <span>
              🚧 Reserved Vehicle-Type Zones ({rzList.length})
            </span>
          </label>
          {rzExpanded && (
            <div style={{ display: 'grid', gap: 6, paddingLeft: 24 }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap' }}>
                <small style={{ color: '#64748b', fontSize: 10 }}>
                  Draw reserved bays (e.g. Ambulance Only) inside active scope to alert &amp; email if any other vehicle type parks inside.
                </small>
                <button type="button" className="btn sm" onClick={() => setRzModalOpen(true)}>
                  {rzList.length > 0 ? `🎯 Edit Reserved Zones (${rzList.length})` : '+ Add Reserved Zone'}
                </button>
              </div>
              {rzList.length > 0 && (
                <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                  {rzList.map(z => (
                    <span
                      key={z.id}
                      className="badge"
                      style={{
                        background: z.enabled ? '#ecfdf5' : '#f1f5f9',
                        color: z.enabled ? '#047857' : '#64748b',
                        border: `1px solid ${z.enabled ? '#a7f3d0' : '#cbd5e1'}`,
                        fontSize: 9,
                      }}
                    >
                      {z.name}: {z.allowed_types.map(t => t.toUpperCase()).join('/')} ONLY ({(z.points || []).length} pts) • {z.grace_sec}s{z.email_to ? ' • ✉️' : ''}
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>

        {/* 6. Campus Long-Stay Note */}
        <div style={{ padding: '7px 10px', background: '#fff', border: '1px solid #e2e8f0', borderRadius: 7 }}>
          <small style={{ color: '#475569', fontSize: 10, lineHeight: 1.4, display: 'block' }}>
            🕒 <b>Campus Long-Stay (&gt;2d / 30+ days):</b> Tracked automatically from vehicles detected inside this camera&apos;s active scope until Exit Gate departure.
          </small>
        </div>
      </div>

      <PolygonZoneModal
        open={standingModalOpen}
        mode="standing"
        stream={stream}
        initialZone={standingZone}
        masterZoneEnabled={masterZoneEnabled}
        masterZone={masterZone}
        onSave={({ zone }) => {
          setStandingZone(zone || '');
          setStandingModalOpen(false);
        }}
        onClose={() => setStandingModalOpen(false)}
      />

      <ReservedZonesModal
        open={rzModalOpen}
        stream={stream}
        initialZones={rzList}
        rules={rules}
        masterZoneEnabled={masterZoneEnabled}
        masterZone={masterZone}
        onSave={(nextZones) => {
          if (setReservedZones) setReservedZones(nextZones);
          setRzModalOpen(false);
        }}
        onClose={() => setRzModalOpen(false)}
      />

      <PolygonZoneModal
        open={mzModalOpen}
        mode="master"
        stream={stream}
        initialZone={masterZone}
        onSave={({ enabled, zone }) => {
          if (setMasterZone) setMasterZone(zone);
          if (setMasterZoneEnabled) setMasterZoneEnabled(Boolean(enabled));
          setMzModalOpen(false);
        }}
        onClose={() => setMzModalOpen(false)}
      />
    </div>
  );
}

const _UI_CONFUSABLE = { O: '0', Q: '0', I: '1', L: '1', Z: '2', S: '5', G: '6', B: '8' };
function normConfusablePlate(val) {
  return String(val || '').toUpperCase().replace(/[^A-Z0-9]/g, '').replace(/[OQILZSGB]/g, ch => _UI_CONFUSABLE[ch] || ch);
}

const _apiQueue = [];
let _apiActiveCount = 0;
const MAX_CONCURRENT_API_BG = 2;
const MAX_CONCURRENT_API_HIGH = 3;

function buildJourneyWindowQs(timeFilter, customStart, customEnd) {
  if (timeFilter === '15m') return 'hours=0.25';
  if (timeFilter === '30m') return 'hours=0.5';
  if (timeFilter === '1h') return 'hours=1';
  if (timeFilter === '2h') return 'hours=2';
  if (timeFilter === '6h') return 'hours=6';
  if (timeFilter === '12h') return 'hours=12';
  if (timeFilter === '24h') return 'hours=24';
  if (timeFilter === 'today') return 'hours=today';
  if (timeFilter === '7d') return 'hours=168';
  if (timeFilter === 'custom') {
    const fMs = new Date(customStart).getTime() || 0;
    const tMs = new Date(customEnd).getTime() || Date.now();
    return `from_ts=${fMs}&to_ts=${tMs}`;
  }
  return 'hours=24';
}

function _pumpApiQueue() {
  while (_apiQueue.length > 0) {
    const next = _apiQueue[0];
    const limit = next.priority === 0 ? MAX_CONCURRENT_API_HIGH : MAX_CONCURRENT_API_BG;
    if (_apiActiveCount >= limit) break;
    _apiQueue.shift();
    _apiActiveCount++;
    Promise.resolve()
      .then(next.run)
      .then(
        (val) => { _apiActiveCount--; _pumpApiQueue(); next.resolve(val); },
        (err) => { _apiActiveCount--; _pumpApiQueue(); next.reject(err); }
      );
  }
}

function _enqueueApi(priority, run) {
  return new Promise((resolve, reject) => {
    const item = { priority: priority === 'high' ? 0 : 1, run, resolve, reject };
    if (item.priority === 0) {
      let insertIdx = _apiQueue.findIndex((q) => q.priority > 0);
      if (insertIdx === -1) insertIdx = _apiQueue.length;
      _apiQueue.splice(insertIdx, 0, item);
    } else {
      _apiQueue.push(item);
    }
    _pumpApiQueue();
  });
}

async function api(path, body, timeoutOrOpts) {
  const optsObj = (timeoutOrOpts && typeof timeoutOrOpts === 'object')
    ? timeoutOrOpts
    : { timeoutMs: timeoutOrOpts };
  const hasBody = body !== undefined && body !== null;
  const isHeavyPath =
    path.startsWith('/journeys') ||
    path.startsWith('/long-stay') ||
    path.startsWith('/export') ||
    path.includes('hours=168') ||
    path.includes('from_ts=');
  const timeoutMs = optsObj.timeoutMs || (isHeavyPath ? 45000 : 25000);
  const priority = optsObj.priority || (hasBody || path === '/state' ? 'high' : 'normal');
  const extSignal = optsObj.signal || null;

  return _enqueueApi(priority, async () => {
    if (extSignal?.aborted) {
      const cancelErr = new Error('Request superseded');
      cancelErr.isCancelled = true;
      throw cancelErr;
    }
    const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
    let timedOut = false;
    let extAborted = false;
    const onExtAbort = () => {
      extAborted = true;
      if (controller) {
        try {
          controller.abort(new Error('Request superseded'));
        } catch {
          controller.abort();
        }
      }
    };
    if (extSignal && controller) {
      extSignal.addEventListener('abort', onExtAbort, { once: true });
    }
    const tid = controller
      ? setTimeout(() => {
        timedOut = true;
        try {
          controller.abort(new Error('Request timed out'));
        } catch {
          controller.abort();
        }
      }, timeoutMs)
      : null;
    const options = hasBody
      ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }
      : {};
    if (controller) options.signal = controller.signal;
    try {
      const res = await fetch(`${API}${path}`, options);
      let data = null;
      try {
        data = await res.json();
      } catch {
        data = null;
      }
      if (!res.ok) {
        throw new Error(data?.error || `Request failed (${res.status})`);
      }
      return data || {};
    } catch (err) {
      if (extAborted && !timedOut) {
        const cancelErr = new Error('Request superseded');
        cancelErr.isCancelled = true;
        throw cancelErr;
      }
      const rawMsg = String(err?.message || '').toLowerCase();
      if (timedOut || err?.name === 'AbortError' || err?.name === 'TimeoutError' || rawMsg.includes('signal is aborted')) {
        const timeoutErr = new Error('Request timed out — server busy, retrying automatically');
        timeoutErr.isTimeout = true;
        timeoutErr.isAbort = true;
        throw timeoutErr;
      }
      throw err;
    } finally {
      if (tid) clearTimeout(tid);
      if (extSignal) extSignal.removeEventListener('abort', onExtAbort);
    }
  });
}

/* ── KPI Card ────────────────────────────────────────────── */

function LoadingPill({ show, text = 'Loading…' }) {
  if (!show) return null;
  return (
    <span className="loading-pill" role="status" aria-live="polite">
      <span className="spin-ring" />
      <span>{text}</span>
    </span>
  );
}

function LoadingOverlay({ show, text = 'Loading data…' }) {
  if (!show) return null;
  return (
    <div className="loading-overlay" role="status" aria-live="polite">
      <div className="loading-box">
        <span className="spin-ring lg" />
        <span>{text}</span>
      </div>
    </div>
  );
}

function TablePaginator({
  page,
  pageSize,
  totalItems,
  onPageChange,
  onPageSizeChange,
  pageSizeOptions = [15, 25, 50, 100],
  itemLabel = 'records',
  extraInfo = null,
  showWhenEmpty = false,
}) {
  const safeSize = Math.max(1, Number(pageSize) || 25);
  const total = Math.max(0, Number(totalItems) || 0);
  const totalPages = Math.max(1, Math.ceil(total / safeSize));
  const curPage = Math.min(Math.max(1, Number(page) || 1), totalPages);
  const startIdx = total > 0 ? (curPage - 1) * safeSize + 1 : 0;
  const endIdx = Math.min(curPage * safeSize, total);

  const pageNumbers = useMemo(() => {
    if (totalPages <= 7) {
      return Array.from({ length: totalPages }, (_, i) => i + 1);
    }
    const nums = [1];
    const lo = Math.max(2, curPage - 1);
    const hi = Math.min(totalPages - 1, curPage + 1);
    if (lo > 2) nums.push('ellipsis-l');
    for (let p = lo; p <= hi; p += 1) nums.push(p);
    if (hi < totalPages - 1) nums.push('ellipsis-r');
    nums.push(totalPages);
    return nums;
  }, [curPage, totalPages]);

  if (total === 0 && !showWhenEmpty) return null;

  return (
    <div className="pagination-bar">
      <div style={{ fontSize: 11, color: '#5d7089', fontWeight: 600 }}>
        Showing <b>{startIdx}–{endIdx}</b> of <b>{total.toLocaleString('en-IN')}</b> {itemLabel}
        {extraInfo && <span style={{ color: '#8ca0bc', marginLeft: 5 }}>{extraInfo}</span>}
      </div>
      <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
        {onPageSizeChange && (
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <span style={{ fontSize: 10, color: '#8ca0bc', fontWeight: 700 }}>Rows:</span>
            <select
              value={safeSize}
              onChange={e => onPageSizeChange(Number(e.target.value))}
              style={{ padding: '4px 8px', border: '1px solid #dfe6f0', borderRadius: 6, fontSize: 10, fontWeight: 700, background: '#fff' }}
            >
              {pageSizeOptions.map(opt => (
                <option key={opt} value={opt}>{opt >= 10000 ? 'All' : opt}</option>
              ))}
            </select>
          </div>
        )}
        <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
          <button
            type="button"
            className="page-btn"
            disabled={curPage <= 1}
            onClick={() => onPageChange(Math.max(1, curPage - 1))}
          >
            ‹ Prev
          </button>
          {pageNumbers.map((p, idx) => (
            typeof p === 'number' ? (
              <button
                key={p}
                type="button"
                className={`page-btn ${p === curPage ? 'active' : ''}`}
                onClick={() => onPageChange(p)}
              >
                {p}
              </button>
            ) : (
              <span key={`${p}-${idx}`} style={{ fontSize: 11, color: '#94a3b8', padding: '0 3px', fontWeight: 700 }}>…</span>
            )
          ))}
          <button
            type="button"
            className="page-btn"
            disabled={curPage >= totalPages}
            onClick={() => onPageChange(Math.min(totalPages, curPage + 1))}
          >
            Next ›
          </button>
        </div>
      </div>
    </div>
  );
}

function InfoTip({ title, text, align = 'right' }) {
  const [open, setOpen] = useState(false);
  const [pinned, setPinned] = useState(false);
  const wrapRef = useRef(null);

  useEffect(() => {
    if (!pinned) return;
    const onDocDown = (e) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target)) {
        setPinned(false);
        setOpen(false);
      }
    };
    document.addEventListener('mousedown', onDocDown);
    return () => document.removeEventListener('mousedown', onDocDown);
  }, [pinned]);

  return (
    <div
      ref={wrapRef}
      className={`info-tip${open ? ' open' : ''}`}
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => { if (!pinned) setOpen(false); }}
    >
      <button
        type="button"
        className="info-tip-btn"
        aria-label={title ? `Info about ${title}` : 'More info'}
        onClick={(e) => {
          e.stopPropagation();
          const next = !pinned;
          setPinned(next);
          setOpen(next);
        }}
      >
        i
      </button>
      {open && (
        <div className={`info-tip-box${align === 'left' ? ' align-left' : ''}`} role="tooltip">
          {title && <div className="info-tip-title">{title}</div>}
          <div>{text}</div>
        </div>
      )}
    </div>
  );
}

function KpiCard({ label, value, sub, color, info, infoAlign = 'right' }) {
  return (
    <div className="kpi" style={{ '--kpi': color }}>
      <div className="kpi-head">
        <span>{label}</span>
        {info && <InfoTip title={label} text={info} align={infoAlign} />}
      </div>
      <b>{value ?? '—'}</b>
      {sub && <small>{sub}</small>}
    </div>
  );
}

function BasementInKpiCard({ vehicleCounts, loading = false, info }) {
  const bIn = vehicleCounts?.basement?.incoming?.car ?? 0;
  const bOut = vehicleCounts?.basement?.outgoing?.car ?? 0;
  return (
    <KpiCard
      label="BASEMENT IN"
      value={vehicleCounts?.basement ? bIn : '—'}
      sub={
        loading ? (
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
            <span className="spin-ring" style={{ width: 9, height: 9, borderWidth: 1.5 }} />
            <span>Updating…</span>
          </span>
        ) : (
          vehicleCounts?.basement ? `${bOut} out` : '—'
        )
      }
      color="#ea580c"
      info={info}
    />
  );
}

/* ── Fullscreen Stream Modal ──────────────────────────────── */

function FullscreenModal({ stream, device, worker, feedSource, hudEnabled = true, onToggleHud, onClose }) {
  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [onClose]);

  if (!stream) return null;

  const fps = worker?.fps ?? 0;
  const plates = worker?.plates ?? 0;

  return (
    <div className="fullscreen-stage">
      <div className="fullscreen-bar">
        <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          <span style={{ fontSize: 16, fontWeight: 800, color: '#fff' }}>
            📹 {device?.name || stream}
          </span>
          {device?.role && (
            <span className={`badge ${device.role}`} style={{ fontSize: 10, padding: '4px 10px' }}>
              {device.role.toUpperCase()}
            </span>
          )}
          <span style={{ fontSize: 12, fontWeight: 700, color: '#22a06e', background: 'rgba(34,160,110,.15)', padding: '4px 10px', borderRadius: 8 }}>
            🟢 {fps} FPS
          </span>
          {device?.anpr === false ? (
            <span className="badge" style={{ background: '#e0f2fe', color: '#0369a1', fontSize: 10 }}>LIVE ONLY</span>
          ) : plates > 0 ? (
            <span className="badge on_site" style={{ fontSize: 10 }}>{plates} DETECTED</span>
          ) : (
            <span className="badge on_site" style={{ fontSize: 10 }}>SCANNING</span>
          )}
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
          {onToggleHud && (
            <button
              className="btn sm"
              onClick={onToggleHud}
              style={{
                background: hudEnabled ? '#17835c' : '#334155',
                color: '#fff',
                borderColor: hudEnabled ? '#17835c' : '#475569',
                fontSize: 11,
                fontWeight: 700,
                padding: '6px 12px',
              }}
              title="Toggle live bounding-box & zone HUD overlay (AI inference keeps running 24/7)"
            >
              {hudEnabled ? 'HUD: ON' : 'HUD: OFF'}
            </button>
          )}
          <small style={{ color: '#8ca0bc', fontSize: 11 }}>Press [ESC] or click to exit</small>
          <button className="btn primary sm" onClick={onClose} style={{ fontSize: 11, padding: '7px 14px' }}>
            ✕ Exit Fullscreen
          </button>
        </div>
      </div>
      <div className="fullscreen-body" onClick={onClose}>
        <img
          key={`${stream}_${feedSource || 'live'}_${hudEnabled ? 'hud1' : 'hud0'}`}
          src={`${API}/devices/${stream}/stream.mjpg?mode=${feedSource || 'live'}&hud=${hudEnabled ? 1 : 0}`}
          alt={device?.name || stream}
          onClick={(e) => e.stopPropagation()}
        />
      </div>
    </div>
  );
}

/* ── Plate Sighting Lightbox Modal ────────────────────────── */

function SightingModal({ sighting, deviceMap, onClose }) {
  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [onClose]);

  if (!sighting) return null;

  const device = deviceMap[sighting.stream];
  const isAlert = sighting.source === 'alert';
  const isAmbulance = sighting.vehicle_type === 'ambulance' || sighting.stream === 'ambulance';
  const photoUrl = sighting.photo_url ? `${API}${sighting.photo_url}` : null;
  const isSightingPhoto = Boolean(sighting.photo_url && String(sighting.photo_url).startsWith('/sightings/'));
  const plateUrl = sighting.plate_url
    ? `${API}${sighting.plate_url}`
    : (!isAlert && sighting.id && (!sighting.photo_url || isSightingPhoto) ? `${API}/sightings/${sighting.id}/plate` : null);
  const confPct = sighting.confidence != null ? Math.round(sighting.confidence * 100) : null;
  const normPlate = String(sighting.plate || '').trim().toUpperCase();
  const hasRealPlate = Boolean(normPlate && !['UNPLATED', 'UNKNOWN', 'PLATE NOT READ'].includes(normPlate));
  const showPlateCard = Boolean(plateUrl || hasRealPlate);

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal-box" style={{ width: 620, maxWidth: '94vw' }} onClick={e => e.stopPropagation()}>
        {/* Modal Head */}
        <div style={{
          display: 'flex', alignItems: 'center', justifyContent: 'space-between',
          padding: '16px 20px', borderBottom: '1px solid #eef2f7', background: '#fbfcfe'
        }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
            <span style={{ fontSize: 20 }}>{isAlert ? '⏸️' : (isAmbulance ? '🚑' : '🚗')}</span>
            <div>
              <h3 style={{ margin: 0, fontSize: 15, fontWeight: 800, color: '#172138' }}>
                {isAlert ? 'Compliance Vehicle Snapshot' : (isAmbulance ? 'Ambulance Vehicle Snapshot' : 'Plate Sighting Detection')}
              </h3>
              <small style={{ color: '#8ca0bc', fontSize: 11 }}>
                {showPlateCard
                  ? 'Camera Snapshot & License Plate Capture'
                  : 'Tracked Vehicle Snapshot (Vehicle Photo Only — Plate Not Read)'}
              </small>
            </div>
          </div>
          <button className="btn sm" onClick={onClose} style={{ borderRadius: '50%', width: 32, height: 32, padding: 0 }}>
            ✕
          </button>
        </div>

        {/* Modal Body */}
        <div style={{ padding: '20px' }}>
          {/* Main Vehicle Photo Preview */}
          <div style={{
            background: '#0b1220', borderRadius: 12, overflow: 'hidden',
            display: 'flex', alignItems: 'center', justifyContent: 'center',
            minHeight: 240, maxHeight: 380, border: '1px solid #233146', marginBottom: 16
          }}>
            {photoUrl ? (
              <img
                src={photoUrl}
                alt="Detected vehicle"
                style={{ width: '100%', maxHeight: 380, objectFit: 'contain', display: 'block' }}
              />
            ) : (
              <span style={{ color: '#8ca0bc', fontSize: 12 }}>No photo available</span>
            )}
          </div>

          {/* Details & Plate Crop Row */}
          <div style={{
            display: 'grid', gridTemplateColumns: showPlateCard ? 'auto 1fr' : '1fr', gap: 16,
            background: '#f8fafd', padding: 14, borderRadius: 12, border: '1px solid #e7ecf4'
          }}>
            {/* Plate Crop (only shown when plate read or plate crop exists) */}
            {showPlateCard ? (
              <div style={{
                background: '#000', padding: 8, borderRadius: 8,
                border: '2px solid #ca8c06', display: 'flex', flexDirection: 'column',
                alignItems: 'center', justifyContent: 'center', minWidth: 150
              }}>
                <span style={{ fontSize: 9, fontWeight: 800, color: '#ca8c06', textTransform: 'uppercase', marginBottom: 4 }}>
                  Cropped Plate
                </span>
                {plateUrl ? (
                  <img
                    src={plateUrl}
                    alt={sighting.plate}
                    style={{ maxHeight: 46, maxWidth: 170, objectFit: 'contain', display: 'block' }}
                    onError={(e) => { e.target.style.display = 'none'; }}
                  />
                ) : null}
                <div style={{
                  marginTop: 6, background: '#fff', color: '#111', fontWeight: 900,
                  fontSize: 14, letterSpacing: 1.5, padding: '3px 10px', borderRadius: 4,
                  border: '1px solid #222'
                }}>
                  {sighting.plate || 'UNKNOWN'}
                </div>
              </div>
            ) : null}

            {/* Sighting Metadata */}
            <div style={{ display: 'grid', gap: 6, fontSize: 12 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid #eef2f7', paddingBottom: 4 }}>
                <span style={{ color: '#8ca0bc', fontWeight: 600 }}>Detected Time:</span>
                <b style={{ color: '#172138' }}>{tsDate(sighting.ts)}</b>
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid #eef2f7', paddingBottom: 4 }}>
                <span style={{ color: '#8ca0bc', fontWeight: 600 }}>Camera Stream:</span>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <b style={{ color: '#172138' }}>{device?.name || sighting.stream}</b>
                  {device?.role && (
                    <span className={`badge ${device.role}`} style={{ fontSize: 8 }}>{device.role}</span>
                  )}
                </div>
              </div>
              {isAlert ? (
                <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid #eef2f7', paddingBottom: 4 }}>
                  <span style={{ color: '#8ca0bc', fontWeight: 600 }}>Capture Mode:</span>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                    {sighting.track_id != null && (
                      <span className="badge" style={{ background: '#e0e7ff', color: '#3730a3', fontSize: 9 }}>
                        Track #T{sighting.track_id}
                      </span>
                    )}
                    <span className="badge" style={{ background: showPlateCard ? '#dcfce7' : '#fef3c7', color: showPlateCard ? '#166534' : '#92400e', fontSize: 9 }}>
                      {showPlateCard ? 'Plate + Car Photo' : 'Car Photo Only (Unplated)'}
                    </span>
                  </div>
                </div>
              ) : (
                <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid #eef2f7', paddingBottom: 4 }}>
                  <span style={{ color: '#8ca0bc', fontWeight: 600 }}>Confidence:</span>
                  <div>
                    {confPct != null ? (
                      <span className={`badge ${confPct >= 80 ? 'on_site' : confPct >= 50 ? 'warn' : 'err'}`}>
                        {confPct}% {confPct >= 80 ? 'High Confidence' : 'Moderate'}
                      </span>
                    ) : '—'}
                  </div>
                </div>
              )}
              <div style={{ display: 'flex', justifyContent: 'space-between', paddingTop: 2 }}>
                <span style={{ color: '#8ca0bc', fontWeight: 600 }}>Record ID:</span>
                <span style={{ fontFamily: 'monospace', fontSize: 11, color: '#5d7089' }}>{sighting.id?.slice(0, 16)}</span>
              </div>
            </div>
          </div>
        </div>

        {/* Modal Footer */}
        <div style={{ display: 'flex', justifyContent: 'flex-end', padding: '12px 20px', borderTop: '1px solid #eef2f7', background: '#fafbfc' }}>
          <button className="btn primary" onClick={onClose}>Close</button>
        </div>
      </div>
    </div>
  );
}

/* ── Camera Slot (Live MJPEG + Fullscreen + Remove) ───────── */

function CameraSlot({
  slotIndex,
  stream,
  devices,
  activeSlots,
  onChangeSlot,
  onRemoveSlot,
  onToggleCameraEnabled,
  onFullscreen,
  canRemove,
  engineWorkers,
  videoHeight,
  feedSource,
  hudEnabled = true,
  snapshotOnly = false,
  snapshotIntervalMs = 1200
}) {
  const device = devices.find(d => d.stream === stream);
  const isEnabled = device ? device.enabled !== false : true;
  const worker = stream ? engineWorkers?.[stream] : null;
  const fps = isEnabled ? (worker?.fps ?? 0) : 0;
  const hasDetections = isEnabled && worker?.plates > 0;
  const isCrowdActive = isEnabled && Boolean(worker?.crowd_active);
  const crowdEnabled = Boolean(device?.crowd_detection || worker?.crowd_detection);
  const vehCount = isEnabled ? (worker?.vehicles_in_frame ?? 0) : 0;
  const hasError = isEnabled && Boolean(worker?.error);
  const hasJpeg = isEnabled && Boolean(worker?.jpeg);
  const [imgErr, setImgErr] = useState(false);
  const [streamEpoch, setStreamEpoch] = useState(0);
  const [snapSrc, setSnapSrc] = useState(null);

  useEffect(() => {
    setImgErr(false);
    setStreamEpoch(v => v + 1);
    setSnapSrc(null);
  }, [stream, feedSource, hudEnabled]);

  useEffect(() => {
    if (!snapshotOnly || !stream || !feedSource || hasError || !worker || !hasJpeg) {
      if (!snapshotOnly) setSnapSrc(null);
      return undefined;
    }
    let cancelled = false;
    let loading = false;
    const loadSnap = () => {
      if (cancelled || loading) return;
      loading = true;
      const url = `${API}/devices/${stream}/frame.jpg?mode=${feedSource}&hud=${hudEnabled ? 1 : 0}&t=${Date.now()}`;
      const pre = new Image();
      pre.onload = () => {
        loading = false;
        if (!cancelled) {
          setSnapSrc(url);
          setImgErr(false);
        }
      };
      pre.onerror = () => {
        loading = false;
      };
      pre.src = url;
    };
    loadSnap();
    const iv = setInterval(loadSnap, Math.max(600, snapshotIntervalMs));
    return () => {
      cancelled = true;
      clearInterval(iv);
    };
  }, [snapshotOnly, snapshotIntervalMs, stream, feedSource, hudEnabled, hasError, worker, hasJpeg]);

  useEffect(() => {
    if (snapshotOnly || !hasJpeg || hasError || !imgErr) return undefined;
    const t = setTimeout(() => {
      setImgErr(false);
      setStreamEpoch(v => v + 1);
    }, 2000);
    return () => clearTimeout(t);
  }, [snapshotOnly, hasJpeg, hasError, imgErr]);

  let borderColor = '#2a3a4f';
  let statusBadge = null;
  if (!stream) {
    borderColor = '#2a3a4f';
  } else if (!isEnabled) {
    borderColor = '#475569';
    statusBadge = <span className="badge" style={{ background: '#334155', color: '#cbd5e1', fontSize: '9px' }}>STREAM OFF</span>;
  } else if (!worker || hasError) {
    borderColor = '#c04848';
    statusBadge = <span className="badge err" style={{ fontSize: '9px' }}>{hasError ? 'OFFLINE' : 'NO STREAM'}</span>;
  } else if (!hasJpeg) {
    borderColor = '#d97706';
    statusBadge = <span className="badge warn" style={{ fontSize: '9px' }}>CONNECTING</span>;
  } else if (isCrowdActive) {
    borderColor = '#ef4444';
    statusBadge = <span className="badge err" style={{ fontSize: '9px', fontWeight: 800 }}>🚨 OVERCROWDED ({vehCount})</span>;
  } else if (device && device.anpr === false && !crowdEnabled) {
    borderColor = '#0284c7';
    statusBadge = <span className="badge" style={{ background: '#e0f2fe', color: '#0369a1', fontSize: '9px' }}>LIVE ONLY</span>;
  } else if (hasDetections) {
    borderColor = '#22a06e';
    statusBadge = <span className="badge on_site" style={{ fontSize: '9px' }}>{worker.plates} PLATE{worker.plates !== 1 ? 'S' : ''}</span>;
  } else {
    borderColor = '#22a06e';
    statusBadge = <span className="badge on_site" style={{ fontSize: '9px' }}>{crowdEnabled && device?.anpr === false ? 'CROWD SCAN' : 'SCANNING'}</span>;
  }

  return (
    <div style={{ flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column' }}>
      {/* Slot header */}
      <div style={{
        display: 'flex', alignItems: 'center', justifyContent: 'space-between',
        padding: '6px 0', gap: 6, flexWrap: 'wrap'
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, minWidth: 0 }}>
          <span className="badge" style={{ background: 'var(--primary-500)', color: '#fff', fontSize: '9px', padding: '3px 8px', flexShrink: 0 }}>
            SLOT {slotIndex + 1}
          </span>
          {device && (
            <span style={{ fontSize: 12, fontWeight: 700, color: '#e0e8f0', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
              📹 {device.name}
            </span>
          )}
          {device?.role && (
            <span className={`badge ${device.role}`} style={{ fontSize: '8px', padding: '2px 6px', flexShrink: 0 }}>
              {device.role}
            </span>
          )}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexShrink: 0 }}>
          {stream && crowdEnabled && !isCrowdActive && (
            <span className="badge" style={{ fontSize: '9px', background: '#1e293b', color: '#93c5fd', border: '1px solid #334155' }}>
              🚗 {vehCount} VEH
            </span>
          )}
          {stream && (
            <span style={{ fontSize: 10, color: '#8ca0bc', fontWeight: 600 }}>{fps} FPS</span>
          )}
          {stream && snapshotOnly && (
            <span className="badge" style={{ fontSize: '8px', background: '#1e293b', color: '#94a3b8', border: '1px solid #334155' }} title="Snapshot polling to keep browser connections fast">
              SNAP
            </span>
          )}
          {statusBadge}
          {stream && device && onToggleCameraEnabled && (
            <button
              title={isEnabled ? 'Camera ON (pulling RTSP stream). Click to turn OFF and stop pulling stream' : 'Camera OFF (not pulling stream). Click to turn ON'}
              className="btn sm"
              onClick={() => onToggleCameraEnabled(stream, !isEnabled)}
              style={{
                padding: '3px 8px',
                fontSize: 9,
                fontWeight: 800,
                background: isEnabled ? '#17835c' : '#334155',
                color: '#fff',
                border: `1px solid ${isEnabled ? '#22a06e' : '#475569'}`,
                borderRadius: 6
              }}
            >
              {isEnabled ? 'ON' : 'OFF'}
            </button>
          )}
          {stream && (
            <button
              title="Fullscreen"
              className="btn sm"
              onClick={() => onFullscreen(stream)}
              disabled={!isEnabled}
              style={{ padding: '3px 7px', background: '#1c293c', color: '#c3d0e0', border: '1px solid #324765', borderRadius: 6, opacity: isEnabled ? 1 : 0.45 }}
            >
              ⛶
            </button>
          )}
          {canRemove && (
            <button
              title="Remove this camera from grid view"
              className="btn sm"
              onClick={() => onRemoveSlot(slotIndex)}
              style={{ padding: '3px 7px', background: '#251a24', color: '#e68a8a', border: '1px solid #5a2e3a', borderRadius: 6 }}
            >
              ✕
            </button>
          )}
        </div>
      </div>

      {/* Video area */}
      <div style={{
        position: 'relative',
        background: 'linear-gradient(180deg, #101a2c, #0b1220)',
        borderRadius: 10,
        border: `2px solid ${borderColor}`,
        overflow: 'hidden',
        height: videoHeight,
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        transition: 'height 0.2s ease-in-out'
      }}>
        {stream ? (
          !isEnabled ? (
            <div style={{ color: '#94a3b8', fontSize: 12, textAlign: 'center', padding: 20, lineHeight: 1.6 }}>
              <div style={{ fontWeight: 700, color: '#cbd5e1', marginBottom: 6 }}>
                ⏸️ Camera Stream OFF
              </div>
              <small style={{ color: '#64748b', display: 'block', marginBottom: 10 }}>
                RTSP stream pull &amp; inference paused (zero load)
              </small>
              {onToggleCameraEnabled && (
                <button
                  type="button"
                  className="btn sm"
                  onClick={() => onToggleCameraEnabled(stream, true)}
                  style={{ background: '#17835c', color: '#fff', borderColor: '#22a06e', fontWeight: 700, padding: '6px 14px' }}
                >
                  ▶ Turn Camera ON
                </button>
              )}
            </div>
          ) : !feedSource ? (
            <div style={{ color: '#5d7089', fontSize: 11, textAlign: 'center', padding: 20 }}>
              Connecting stream...
            </div>
          ) : (hasError || !worker || !hasJpeg || imgErr) ? (
            <div style={{ color: '#94a3b8', fontSize: 11, textAlign: 'center', padding: 20, lineHeight: 1.5 }}>
              <div style={{ fontWeight: 700, color: hasError ? '#f87171' : '#fbbf24', marginBottom: 4 }}>
                {hasError ? 'Camera Offline / Unreachable' : 'Waiting for Camera Frame…'}
              </div>
              <small style={{ color: '#64748b' }}>
                {worker?.error || (imgErr ? 'Stream interrupted — auto-reconnecting' : 'Connecting to RTSP feed…')}
              </small>
            </div>
          ) : snapshotOnly ? (
            <img
              src={snapSrc || `${API}/devices/${stream}/frame.jpg?mode=${feedSource}&hud=${hudEnabled ? 1 : 0}`}
              alt={device?.name || stream}
              style={{ width: '100%', height: '100%', objectFit: 'contain', display: 'block' }}
            />
          ) : (
            <img
              key={`${stream}_${feedSource}_${hudEnabled ? 'hud1' : 'hud0'}_${streamEpoch}`}
              src={`${API}/devices/${stream}/stream.mjpg?mode=${feedSource}&hud=${hudEnabled ? 1 : 0}&v=${streamEpoch}`}
              alt={device?.name || stream}
              style={{ width: '100%', height: '100%', objectFit: 'contain', display: 'block' }}
              onError={() => setImgErr(true)}
            />
          )
        ) : (
          <div style={{ color: '#5d7089', fontSize: 11, textAlign: 'center', padding: 20 }}>
            No camera assigned to Slot {slotIndex + 1}<br />
            <small>Select a camera from the dropdown below</small>
          </div>
        )}
      </div>

      {/* Camera selector dropdown */}
      <div style={{ marginTop: 6 }}>
        <select
          value={stream || ''}
          onChange={e => onChangeSlot(slotIndex, e.target.value || null)}
          style={{
            width: '100%', padding: '7px 10px', border: '1px solid #2a3a4f',
            borderRadius: 8, background: '#0f1a2c', color: '#c3d0e0',
            fontSize: 11, fontWeight: 700
          }}
        >
          <option value="">— Select Camera —</option>
          {devices.map(d => {
            const inSlot = activeSlots.find((s, idx) => s === d.stream && idx !== slotIndex);
            return (
              <option key={d.stream} value={d.stream}>
                {d.name} {inSlot ? '• In View' : ''}
              </option>
            );
          })}
        </select>
      </div>
    </div>
  );
}

/* ── Add Camera Modal ─────────────────────────────────────── */

const CROWD_DETECTION_STORAGE_KEY = 'vehicle_tracker_crowd_detection';

function loadCrowdDetectionFlag(stream) {
  if (!stream) return false;
  try {
    const saved = JSON.parse(localStorage.getItem(CROWD_DETECTION_STORAGE_KEY) || '{}');
    return Boolean(saved[stream]);
  } catch {
    return false;
  }
}

function saveCrowdDetectionFlag(stream, enabled) {
  if (!stream) return;
  try {
    const saved = JSON.parse(localStorage.getItem(CROWD_DETECTION_STORAGE_KEY) || '{}');
    saved[stream] = Boolean(enabled);
    localStorage.setItem(CROWD_DETECTION_STORAGE_KEY, JSON.stringify(saved));
  } catch { }
}

function AddCameraModal({ open, rules, onClose, onAdd }) {
  const [url, setUrl] = useState('');
  const [name, setName] = useState('');
  const [role, setRole] = useState('checkpoint');
  const [enabled, setEnabled] = useState(false);
  const [anpr, setAnpr] = useState(true);
  const [crowdDetection, setCrowdDetection] = useState(false);
  const [crowdEmailTo, setCrowdEmailTo] = useState('');
  const [gateGroup, setGateGroup] = useState('');
  const [countEnabled, setCountEnabled] = useState(true);
  const [standingEnabled, setStandingEnabled] = useState(false);
  const [standingLimitMin, setStandingLimitMin] = useState('');
  const [standingZone, setStandingZone] = useState('');
  const [standingEmailTo, setStandingEmailTo] = useState('');
  const [speedEnabled, setSpeedEnabled] = useState(false);
  const [speedLimitKmh, setSpeedLimitKmh] = useState('');
  const [speedCalib, setSpeedCalib] = useState('');
  const [speedEmailTo, setSpeedEmailTo] = useState('');
  const [reservedZones, setReservedZones] = useState([]);
  const [masterZoneEnabled, setMasterZoneEnabled] = useState(false);
  const [masterZone, setMasterZone] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  if (!open) return null;

  const deriveStream = (rawUrl) => {
    if (!rawUrl || typeof rawUrl !== 'string') return '';
    const trimmed = rawUrl.trim();
    if (!trimmed.includes('/') && !trimmed.includes(':')) {
      return trimmed.replace(/[^A-Za-z0-9_-]/g, '').slice(0, 40);
    }
    const clean = trimmed.split('?')[0].replace(/\/+$/, '');
    const parts = clean.split('/');
    const last = parts[parts.length - 1] || '';
    const cand = last.replace(/[^A-Za-z0-9_-]/g, '').slice(0, 40);
    if (cand) return cand;
    return 'cam_' + Math.abs(clean.split('').reduce((a, b) => ((a << 5) - a + b.charCodeAt(0)) | 0, 0)).toString(36);
  };

  const previewStream = url.trim() ? deriveStream(url.trim()) : '';

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!url.trim()) return setError('Camera URL is required');
    const stream = deriveStream(url.trim());
    if (!stream) return setError('Please enter a valid Camera URL.');
    setBusy(true);
    setError('');
    try {
      const result = await api('/devices', {
        stream,
        url: url.trim(),
        name: name.trim() || stream,
        role,
        enabled: Boolean(enabled),
        anpr,
        crowd_detection: crowdDetection,
        crowd_email_to: crowdEmailTo.trim(),
        gate_group: gateGroup.trim(),
        count_enabled: countEnabled,
        standing_enabled: Boolean(standingEnabled),
        standing_limit_min: standingLimitMin !== '' && Number.isFinite(Number(standingLimitMin)) ? Number(standingLimitMin) : null,
        standing_zone: standingZone || '',
        standing_email_to: standingEmailTo.trim(),
        speed_enabled: Boolean(speedEnabled),
        speed_limit_kmh: speedLimitKmh !== '' && Number.isFinite(Number(speedLimitKmh)) ? Number(speedLimitKmh) : null,
        speed_calib: speedCalib || '',
        speed_email_to: speedEmailTo.trim(),
        reserved_zones: parseReservedZonesSafe(reservedZones),
        master_zone_enabled: Boolean(masterZoneEnabled),
        master_zone: masterZone || '',
      });
      if (result?.error) throw new Error(result.error);
      saveCrowdDetectionFlag(stream, crowdDetection);
      onAdd(result);
      setUrl(''); setName(''); setRole('checkpoint'); setEnabled(false); setAnpr(true); setCrowdDetection(false); setCrowdEmailTo(''); setGateGroup(''); setCountEnabled(true);
      setStandingEnabled(false); setStandingLimitMin(''); setStandingZone(''); setStandingEmailTo('');
      setSpeedEnabled(false); setSpeedLimitKmh(''); setSpeedCalib(''); setSpeedEmailTo('');
      setReservedZones([]);
      setMasterZoneEnabled(false); setMasterZone('');
      onClose();
    } catch (err) {
      setError(err?.message || 'Failed to add camera');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="card modal-box modal-flex" style={{ width: 560, maxWidth: '94vw' }} onClick={e => e.stopPropagation()}>
        <div className="head">
          <h3>Register New Camera</h3>
          <button type="button" className="btn sm" onClick={onClose}>✕</button>
        </div>
        <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', flex: 1, minHeight: 0 }}>
          <div className="modal-scroll-body">
            {error && <div className="notice err">{error}</div>}
            <div className="field" style={{ marginBottom: 12 }}>
              <span>Camera URL</span>
              <input placeholder="e.g. rtsp://124.123.89.162:31554/live/mgptz" value={url} onChange={e => setUrl(e.target.value)} />
              <small style={{ color: '#8ca0bc', fontSize: 10 }}>
                RTSP, RTMP, or camera stream URL
              </small>
            </div>
            <div className="field" style={{ marginBottom: 12 }}>
              <span>Display Name</span>
              <input placeholder="e.g. Main Gate Entry" value={name} onChange={e => setName(e.target.value)} />
            </div>
            <div className="field" style={{ marginBottom: 12 }}>
              <span>Role / Zone</span>
              <select value={role} onChange={e => setRole(e.target.value)}>
                {CAMERA_ROLE_OPTIONS.map(opt => (
                  <option key={opt.value} value={opt.value}>{opt.label}</option>
                ))}
              </select>
            </div>
            <label style={{
              display: 'flex', alignItems: 'center', gap: 10, padding: '9px 12px', marginBottom: 12,
              borderRadius: 8, border: `1px solid ${enabled ? '#a7f3d0' : '#cbd5e1'}`,
              background: enabled ? '#ecfdf5' : '#f8fafc', cursor: 'pointer'
            }}>
              <input type="checkbox" checked={enabled} onChange={e => setEnabled(e.target.checked)} />
              <div>
                <div style={{ fontSize: 12, fontWeight: 700, color: '#0f172a' }}>
                  Start Pulling Stream Immediately ({enabled ? 'ON' : 'OFF'})
                </div>
                <small style={{ fontSize: 10, color: '#64748b' }}>
                  Leave unchecked (OFF) to save camera without pulling RTSP until you switch it ON
                </small>
              </div>
            </label>
            <GateCountingFields
              role={role}
              gateGroup={gateGroup}
              setGateGroup={setGateGroup}
              countEnabled={countEnabled}
              setCountEnabled={setCountEnabled}
            />
            <CameraComplianceFields
              stream={previewStream}
              masterZoneEnabled={masterZoneEnabled}
              setMasterZoneEnabled={setMasterZoneEnabled}
              masterZone={masterZone}
              setMasterZone={setMasterZone}
              anpr={anpr}
              setAnpr={setAnpr}
              crowdDetection={crowdDetection}
              setCrowdDetection={setCrowdDetection}
              crowdEmailTo={crowdEmailTo}
              setCrowdEmailTo={setCrowdEmailTo}
              standingEnabled={standingEnabled}
              setStandingEnabled={setStandingEnabled}
              standingLimitMin={standingLimitMin}
              setStandingLimitMin={setStandingLimitMin}
              standingZone={standingZone}
              setStandingZone={setStandingZone}
              standingEmailTo={standingEmailTo}
              setStandingEmailTo={setStandingEmailTo}
              speedEnabled={speedEnabled}
              setSpeedEnabled={setSpeedEnabled}
              speedLimitKmh={speedLimitKmh}
              setSpeedLimitKmh={setSpeedLimitKmh}
              speedCalib={speedCalib}
              setSpeedCalib={setSpeedCalib}
              speedEmailTo={speedEmailTo}
              setSpeedEmailTo={setSpeedEmailTo}
              reservedZones={reservedZones}
              setReservedZones={setReservedZones}
              rules={rules}
            />
          </div>
          <div className="modal-foot">
            <button type="button" className="btn" onClick={onClose} disabled={busy}>Cancel</button>
            <button type="submit" className="btn primary" disabled={busy}>
              {busy ? 'Adding…' : '+ Add Camera'}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}

/* ── Edit Camera Modal ────────────────────────────────────── */

function EditCameraModal({ device, open, rules, onClose, onSave, onDelete }) {
  const [name, setName] = useState(device?.name || '');
  const [url, setUrl] = useState(device?.url || '');
  const [role, setRole] = useState(normalizeCameraRole(device?.role));
  const [enabled, setEnabled] = useState(device?.enabled !== false);
  const [anpr, setAnpr] = useState(device?.anpr ?? true);
  const [crowdDetection, setCrowdDetection] = useState(() => (
    device?.crowd_detection !== undefined ? Boolean(device.crowd_detection) : loadCrowdDetectionFlag(device?.stream)
  ));
  const [crowdEmailTo, setCrowdEmailTo] = useState(device?.crowd_email_to || '');
  const [gateGroup, setGateGroup] = useState(device?.gate_group || '');
  const [countEnabled, setCountEnabled] = useState(device?.count_enabled ?? true);
  const [standingEnabled, setStandingEnabled] = useState(Boolean(device?.standing_enabled));
  const [standingLimitMin, setStandingLimitMin] = useState(device?.standing_limit_min ?? '');
  const [standingZone, setStandingZone] = useState(device?.standing_zone || '');
  const [standingEmailTo, setStandingEmailTo] = useState(device?.standing_email_to || '');
  const [speedEnabled, setSpeedEnabled] = useState(Boolean(device?.speed_enabled));
  const [speedLimitKmh, setSpeedLimitKmh] = useState(device?.speed_limit_kmh ?? '');
  const [speedCalib, setSpeedCalib] = useState(device?.speed_calib || '');
  const [speedEmailTo, setSpeedEmailTo] = useState(device?.speed_email_to || '');
  const [reservedZones, setReservedZones] = useState(() => parseReservedZonesSafe(device?.reserved_zones));
  const [masterZoneEnabled, setMasterZoneEnabled] = useState(Boolean(device?.master_zone_enabled));
  const [masterZone, setMasterZone] = useState(device?.master_zone || '');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    if (open && device) {
      setName(device.name || '');
      setUrl(device.url || '');
      setRole(normalizeCameraRole(device.role));
      setEnabled(device.enabled !== false);
      setAnpr(Boolean(device.anpr ?? true));
      setCrowdDetection(
        device.crowd_detection !== undefined ? Boolean(device.crowd_detection) : loadCrowdDetectionFlag(device.stream)
      );
      setCrowdEmailTo(device.crowd_email_to || '');
      setGateGroup(device.gate_group || '');
      setCountEnabled(Boolean(device.count_enabled ?? true));
      setStandingEnabled(Boolean(device.standing_enabled));
      setStandingLimitMin(device.standing_limit_min ?? '');
      setStandingZone(device.standing_zone || '');
      setStandingEmailTo(device.standing_email_to || '');
      setSpeedEnabled(Boolean(device.speed_enabled));
      setSpeedLimitKmh(device.speed_limit_kmh ?? '');
      setSpeedCalib(device.speed_calib || '');
      setSpeedEmailTo(device.speed_email_to || '');
      setReservedZones(parseReservedZonesSafe(device.reserved_zones));
      setMasterZoneEnabled(Boolean(device.master_zone_enabled));
      setMasterZone(device.master_zone || '');
      setError('');
    }
  }, [open, device]);

  if (!open || !device) return null;

  const handleSave = async (e) => {
    if (e && typeof e.preventDefault === 'function') e.preventDefault();
    if (!device?.stream) return setError('Missing camera stream identifier');
    setBusy(true);
    setError('');
    try {
      const result = await api('/devices', {
        stream: device.stream,
        url: url.trim(),
        name: name.trim() || device.stream,
        role,
        enabled: Boolean(enabled),
        anpr: Boolean(anpr),
        crowd_detection: crowdDetection,
        crowd_email_to: crowdEmailTo.trim(),
        gate_group: gateGroup.trim(),
        count_enabled: Boolean(countEnabled),
        standing_enabled: Boolean(standingEnabled),
        standing_limit_min: standingLimitMin !== '' && Number.isFinite(Number(standingLimitMin)) ? Number(standingLimitMin) : null,
        standing_zone: standingZone || '',
        standing_email_to: standingEmailTo.trim(),
        speed_enabled: Boolean(speedEnabled),
        speed_limit_kmh: speedLimitKmh !== '' && Number.isFinite(Number(speedLimitKmh)) ? Number(speedLimitKmh) : null,
        speed_calib: speedCalib || '',
        speed_email_to: speedEmailTo.trim(),
        reserved_zones: parseReservedZonesSafe(reservedZones),
        master_zone_enabled: Boolean(masterZoneEnabled),
        master_zone: masterZone || '',
      });
      if (result?.error) throw new Error(result.error);
      saveCrowdDetectionFlag(device.stream, crowdDetection);
      onSave(result);
    } catch (err) {
      setError(err?.message || 'Failed to save camera settings');
    } finally {
      setBusy(false);
    }
  };

  const handleDelete = async () => {
    if (!confirm(`Remove camera "${device.name}"?`)) return;
    setBusy(true);
    setError('');
    try {
      const result = await api('/devices/delete', { stream: device.stream });
      if (result?.error) throw new Error(result.error);
      onDelete(result);
    } catch (err) {
      setError(err?.message || 'Failed to delete camera');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="card modal-box modal-flex" style={{ width: 560, maxWidth: '94vw' }} onClick={e => e.stopPropagation()}>
        <div className="head">
          <h3>Edit Camera — {device.name}</h3>
          <button type="button" className="btn sm" onClick={onClose}>✕</button>
        </div>
        <form onSubmit={handleSave} style={{ display: 'flex', flexDirection: 'column', flex: 1, minHeight: 0 }}>
          <div className="modal-scroll-body">
            {error && <div className="notice err">{error}</div>}
            <div className="field" style={{ marginBottom: 12 }}>
              <span>Camera URL</span>
              <input value={url} onChange={e => setUrl(e.target.value)} placeholder="rtsp://..." />
            </div>
            <div className="field" style={{ marginBottom: 12 }}>
              <span>Display Name</span>
              <input value={name} onChange={e => setName(e.target.value)} />
            </div>
            <div className="field" style={{ marginBottom: 12 }}>
              <span>Role / Zone</span>
              <select value={role} onChange={e => setRole(e.target.value)}>
                {CAMERA_ROLE_OPTIONS.map(opt => (
                  <option key={opt.value} value={opt.value}>{opt.label}</option>
                ))}
              </select>
            </div>
            <label style={{
              display: 'flex', alignItems: 'center', gap: 10, padding: '9px 12px', marginBottom: 12,
              borderRadius: 8, border: `1px solid ${enabled ? '#a7f3d0' : '#cbd5e1'}`,
              background: enabled ? '#ecfdf5' : '#f8fafc', cursor: 'pointer'
            }}>
              <input type="checkbox" checked={enabled} onChange={e => setEnabled(e.target.checked)} />
              <div>
                <div style={{ fontSize: 12, fontWeight: 700, color: '#0f172a' }}>
                  Camera Stream Pull ({enabled ? 'ON — Active' : 'OFF — Paused'})
                </div>
                <small style={{ fontSize: 10, color: '#64748b' }}>
                  Turn OFF to stop pulling RTSP feed and eliminate decode/inference load
                </small>
              </div>
            </label>
            <GateCountingFields
              role={role}
              gateGroup={gateGroup}
              setGateGroup={setGateGroup}
              countEnabled={countEnabled}
              setCountEnabled={setCountEnabled}
            />
            <CameraComplianceFields
              stream={device.stream}
              masterZoneEnabled={masterZoneEnabled}
              setMasterZoneEnabled={setMasterZoneEnabled}
              masterZone={masterZone}
              setMasterZone={setMasterZone}
              anpr={anpr}
              setAnpr={setAnpr}
              crowdDetection={crowdDetection}
              setCrowdDetection={setCrowdDetection}
              crowdEmailTo={crowdEmailTo}
              setCrowdEmailTo={setCrowdEmailTo}
              standingEnabled={standingEnabled}
              setStandingEnabled={setStandingEnabled}
              standingLimitMin={standingLimitMin}
              setStandingLimitMin={setStandingLimitMin}
              standingZone={standingZone}
              setStandingZone={setStandingZone}
              standingEmailTo={standingEmailTo}
              setStandingEmailTo={setStandingEmailTo}
              speedEnabled={speedEnabled}
              setSpeedEnabled={setSpeedEnabled}
              speedLimitKmh={speedLimitKmh}
              setSpeedLimitKmh={setSpeedLimitKmh}
              speedCalib={speedCalib}
              setSpeedCalib={setSpeedCalib}
              speedEmailTo={speedEmailTo}
              setSpeedEmailTo={setSpeedEmailTo}
              reservedZones={reservedZones}
              setReservedZones={setReservedZones}
              rules={rules}
            />
          </div>
          <div className="modal-foot" style={{ justifyContent: 'space-between' }}>
            <button type="button" className="btn danger" onClick={handleDelete} disabled={busy}>Remove</button>
            <div style={{ display: 'flex', gap: 10 }}>
              <button type="button" className="btn" onClick={onClose} disabled={busy}>Cancel</button>
              <button type="submit" className="btn primary" disabled={busy}>
                {busy ? 'Saving…' : 'Save Changes'}
              </button>
            </div>
          </div>
        </form>
      </div>
    </div>
  );
}

/* ── Registered Cameras Panel ────────────────────────────── */

function RegisteredCameras({ devices, activeSlots, onToggleViewSlot, onToggleCameraEnabled, onEditCamera, onOpenAdd }) {
  const activeCount = devices.filter(d => d.enabled !== false).length;
  return (
    <div>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
        <b style={{ fontSize: 13, color: '#26334a' }}>Registered Cameras ({activeCount}/{devices.length} ON)</b>
        <button className="btn sm primary" onClick={onOpenAdd}>+ Add</button>
      </div>
      <div className="devices">
        {devices.map(d => {
          const slotIdx = activeSlots.indexOf(d.stream);
          const inView = slotIdx !== -1;
          const isEnabled = d.enabled !== false;
          return (
            <div
              key={d.stream}
              className={`device ${(isEnabled && (d.anpr || d.crowd_detection)) ? 'live-dot' : ''}`}
              style={{ opacity: isEnabled ? 1 : 0.72 }}
            >
              <div className="cam">{isEnabled ? '📹' : '⏸️'}</div>
              <div className="info">
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6, minWidth: 0 }}>
                  <b title={d.name}>{d.name}</b>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 4, flex: 'none' }}>
                    {onToggleCameraEnabled && (
                      <button
                        className="btn sm"
                        onClick={() => onToggleCameraEnabled(d.stream, !isEnabled)}
                        title={isEnabled ? 'Camera ON (pulling stream). Click to switch OFF and stop stream pull' : 'Camera OFF (not pulling stream). Click to switch ON'}
                        style={{
                          fontSize: 10,
                          fontWeight: 800,
                          padding: '3px 8px',
                          background: isEnabled ? '#17835c' : '#e2e8f0',
                          color: isEnabled ? '#fff' : '#475569',
                          borderColor: isEnabled ? '#17835c' : '#cbd5e1',
                        }}
                      >
                        {isEnabled ? 'ON' : 'OFF'}
                      </button>
                    )}
                    <button
                      className="btn sm"
                      onClick={() => onToggleViewSlot(d.stream)}
                      style={{
                        fontSize: 10,
                        padding: '3px 8px',
                        background: inView ? '#f0f4f8' : '#e3f6ef',
                        color: inView ? '#5d7089' : '#17835c',
                        borderColor: inView ? '#dfe6f0' : '#bfe6d4'
                      }}
                    >
                      {inView ? 'Hide' : 'Show'}
                    </button>
                    <button className="btn sm" style={{ padding: '3px 7px' }} onClick={() => onEditCamera(d)}>✏️</button>
                  </div>
                </div>
                <small style={{ fontSize: 9, color: '#8ca0bc', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis', display: 'block' }} title={d.url || d.stream}>
                  {d.url || d.stream}
                </small>
                <div style={{ display: 'flex', alignItems: 'center', gap: 4, flexWrap: 'wrap', marginTop: 1 }}>
                  {!isEnabled && (
                    <span className="badge" style={{ background: '#e2e8f0', color: '#475569', fontSize: 8, fontWeight: 700 }}>
                      PAUSED
                    </span>
                  )}
                  <span className={`badge ${d.role}`} style={{ fontSize: 8 }}>{formatRoleLabel(d.role)}</span>
                  {d.crowd_detection && (
                    <span className="badge" style={{ background: '#fee2e2', color: '#b91c1c', fontSize: 8 }} title="Vehicle overcrowding detection enabled">
                      🚨 Crowd
                    </span>
                  )}
                  {COUNTABLE_CAMERA_ROLES.has(d.role) && d.gate_group && (
                    <span className="badge" style={{ background: '#e0e7ff', color: '#3730a3', fontSize: 8 }} title={`Gate Group: ${d.gate_group}`}>
                      {d.gate_group}
                    </span>
                  )}
                  {COUNTABLE_CAMERA_ROLES.has(d.role) && d.count_enabled === false && (
                    <span className="badge" style={{ background: '#fef3c7', color: '#92400e', fontSize: 8 }} title="Excluded from Gate DB counts (Live-Only)">
                      Live Only
                    </span>
                  )}
                  {d.standing_enabled && (
                    <span className="badge" style={{ background: '#ffedd5', color: '#c2410c', fontSize: 8 }} title={`Standing monitor > ${d.standing_limit_min || 'Default'} min`}>
                      ⏸️ Stand{d.standing_limit_min ? ` ${d.standing_limit_min}m` : ''}
                    </span>
                  )}
                  {d.speed_enabled && (
                    <span className="badge" style={{ background: '#fee2e2', color: '#b91c1c', fontSize: 8 }} title={`Speed monitor > ${d.speed_limit_kmh || 'Default'} km/h`}>
                      🚨 {d.speed_limit_kmh ? `${d.speed_limit_kmh}km/h` : 'Speed'}
                    </span>
                  )}
                  {Array.isArray(d.reserved_zones) && d.reserved_zones.filter(z => z.enabled !== false).length > 0 && (
                    <span className="badge" style={{ background: '#ecfdf5', color: '#047857', fontSize: 8 }} title={d.reserved_zones.map(z => `${z.name}: ${(z.allowed_types || []).join('/').toUpperCase()} only`).join(', ')}>
                      🚧 {d.reserved_zones.filter(z => z.enabled !== false).length} Zone{d.reserved_zones.filter(z => z.enabled !== false).length !== 1 ? 's' : ''}
                    </span>
                  )}
                  {d.master_zone_enabled && parseMasterZoneSafe(d.master_zone) && (
                    <span className="badge" style={{ background: '#ccfbf1', color: '#0f766e', fontSize: 8 }} title="Master Zone Only active (ignoring vehicles outside zone)">
                      🔲 Master Zone
                    </span>
                  )}
                  {inView && (
                    <span className="badge" style={{ background: 'var(--primary-100)', color: 'var(--primary-600)', fontSize: 8 }}>
                      Slot {slotIdx + 1}
                    </span>
                  )}
                </div>
              </div>
            </div>
          );
        })}
        {devices.length === 0 && <div className="empty">No cameras registered. Click + Add to get started.</div>}
      </div>
    </div>
  );
}

/* ── Journey Flow (Vehicle Path across Cameras) ──────────── */

function JourneyFlow({ journey, expanded, onToggle, onOpenSightingPhoto }) {
  if (!journey) return null;
  const cameras = journey.cameras || [];
  const vtypeKey = String(journey.vehicle_type || 'car').toLowerCase();
  const vtMeta = VEHICLE_TYPE_META.find(v => v.key === vtypeKey) || VEHICLE_TYPE_META[0];

  return (
    <>
      <tr className="expandable clickable-row" onClick={onToggle}>
        <td><span className="plate">{journey.plate}</span></td>
        <td>
          <span style={{
            display: 'inline-flex', alignItems: 'center', gap: 4, padding: '2px 8px',
            borderRadius: 6, background: vtMeta.bg, color: vtMeta.color,
            fontSize: 10, fontWeight: 800, whiteSpace: 'nowrap'
          }}>
            <span>{vtMeta.icon}</span>
            <span>{vtMeta.singular}</span>
          </span>
        </td>
        <td>
          <span className={`badge ${journey.status}`}>
            {journey.status === 'on_site' ? '🟢 ON SITE' : '🔵 EXITED'}
          </span>
        </td>
        <td>{journey.entry?.device || '—'}</td>
        <td style={{ whiteSpace: 'nowrap' }}>{ts(journey.first_at)}</td>
        <td>
          {journey.exit ? (
            journey.exit_confirmed === false
              ? <span className="muted" style={{ fontSize: 11 }}>{journey.exit.device}</span>
              : journey.exit.device
          ) : '—'}
        </td>
        <td style={{ whiteSpace: 'nowrap' }}>{journey.exit?.at ? ts(journey.exit.at) : '—'}</td>
        <td><b>{dwell(journey.dwell_ms)}</b></td>
        <td>
          <div className="camchips">
            {cameras.map((c, i) => (
              <span key={i} className={`camchip ${c.role}`}>{c.name}</span>
            ))}
          </div>
        </td>
        <td style={{ textAlign: 'center' }}><b>{journey.reads}</b></td>
      </tr>
      {expanded && (
        <tr className="journey-detail">
          <td colSpan={10} style={{ padding: '12px 16px', background: '#f8fafd' }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8 }}>
              <div style={{ fontSize: 12, fontWeight: 800, color: '#26334a', display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                <span>🚗 Vehicle Travel Timeline & Correlation — <span className="plate">{journey.plate}</span></span>
                <span style={{
                  display: 'inline-flex', alignItems: 'center', gap: 4, padding: '2px 8px',
                  borderRadius: 6, background: vtMeta.bg, color: vtMeta.color,
                  fontSize: 10, fontWeight: 800
                }}>
                  {vtMeta.icon} {vtMeta.singular}
                </span>
              </div>
              <span className={`badge ${journey.status}`}>
                {journey.status === 'on_site' ? '🟢 Currently On Hospital Grounds' : '🔵 Journey Complete / Exited'}
              </span>
            </div>

            {/* Unified per-camera cards (camera name + timing + photo together in order) */}
            {(() => {
              const extractSid = (url) => {
                const m = String(url || '').match(/\/sightings\/([a-f0-9]+)\//i);
                return m ? m[1] : null;
              };
              const steps = cameras.map((cam, idx) => {
                const isFirstEntry = (idx === 0 && journey.entry && cam.stream === journey.entry.stream);
                const isConfExit = Boolean(journey.exit?.photo_url && cam.stream === journey.exit.stream);
                const photoUrl = cam.photo_url || (isFirstEntry ? journey.entry?.photo_url : null) || (isConfExit ? journey.exit?.photo_url : null);
                const sid = cam.id || (isFirstEntry ? journey.entry?.id : null) || (isConfExit ? journey.exit?.id : null) || extractSid(photoUrl);
                const roleLabel = formatRoleLabel(cam.role).toUpperCase();
                return {
                  key: `${cam.stream}_${idx}`,
                  stream: cam.stream,
                  name: cam.name,
                  role: cam.role,
                  roleLabel: isFirstEntry ? `ENTRY • ${roleLabel}` : (isConfExit ? 'EXIT' : roleLabel),
                  first: cam.first,
                  last: cam.last,
                  reads: cam.reads,
                  confidence: cam.confidence,
                  photo_url: photoUrl,
                  id: sid,
                  tsVal: isConfExit ? (journey.exit?.at || cam.last) : (isFirstEntry ? journey.first_at : (cam.last || cam.first)),
                };
              });

              if (steps.length === 0 && journey.entry?.photo_url) {
                steps.push({
                  key: 'entry_fallback',
                  stream: journey.entry.stream || journey.entry.device,
                  name: journey.entry.device,
                  role: 'entry',
                  roleLabel: 'ENTRY',
                  first: journey.first_at,
                  last: journey.first_at,
                  reads: journey.reads || 1,
                  confidence: journey.entry.confidence,
                  photo_url: journey.entry.photo_url,
                  id: journey.entry.id || extractSid(journey.entry.photo_url),
                  tsVal: journey.first_at,
                });
              }

              return (
                <div className="jt">
                  {steps.map((step, i) => (
                    <React.Fragment key={step.key}>
                      {i > 0 && <div className="jt-arrow">→</div>}
                      <div className="jt-node" style={{ '--role-c': roleColor(step.role) }}>
                        <div className="role">{step.roleLabel}</div>
                        <b title={step.name}>{step.name}</b>
                        <small>{ts(step.first)}{step.last && step.last !== step.first ? ` — ${ts(step.last)}` : ''}</small>
                        <div className="reads">
                          {step.reads} read{step.reads !== 1 ? 's' : ''} • conf {Math.round((step.confidence || 0) * 100)}%
                        </div>
                        {step.photo_url ? (
                          <div
                            className="jt-node-thumb clickable-thumb"
                            onClick={(e) => {
                              e.stopPropagation();
                              onOpenSightingPhoto({
                                id: step.id,
                                photo_url: step.photo_url,
                                plate: journey.plate,
                                stream: step.stream,
                                ts: step.tsVal,
                                confidence: step.confidence,
                              });
                            }}
                            title="Click to view full vehicle & plate crop"
                          >
                            <img src={`${API}${step.photo_url}`} alt={`${step.name} Sighting`} />
                            <span className="jt-node-zoom">🔍 View</span>
                          </div>
                        ) : (
                          <div className="jt-node-noimg">No snapshot saved</div>
                        )}
                      </div>
                    </React.Fragment>
                  ))}
                  {journey.exit && journey.exit_confirmed === false && (
                    <>
                      <div className="jt-arrow">→</div>
                      <div className="jt-node timeout" style={{ '--role-c': '#94a3b8' }}>
                        <div className="role">INFERRED EXIT</div>
                        <b title={journey.exit.device}>{journey.exit.device}</b>
                        <small>{ts(journey.exit.at)}</small>
                        <div className="reads">No exit camera read</div>
                      </div>
                    </>
                  )}
                </div>
              );
            })()}
          </td>
        </tr>
      )}
    </>
  );
}

/* ── Dynamic Device Zone Classification Helper ──────────────── */

function getDeviceZone(device) {
  const name = (device?.name || '').toLowerCase();
  const role = (device?.role || '').toLowerCase();
  if (role === 'entry') return { key: 'entry', label: 'Entry Gate', icon: '🟢', badgeBg: '#dcfce7', badgeColor: '#15803d', barColor: '#16a34a' };
  if (role === 'exit') return { key: 'exit', label: 'Exit Gate', icon: '🔵', badgeBg: '#dbeafe', badgeColor: '#1d4ed8', barColor: '#2563eb' };
  if (role === 'porch' || name.includes('porch') || name.includes('drop-off')) {
    return { key: 'porch', label: 'Porch', icon: '🟣', badgeBg: '#f3e8ff', badgeColor: '#7e22ce', barColor: '#9333ea' };
  }
  if (role === 'basement_exit' || name.includes('basement exit')) {
    return { key: 'basement_exit', label: 'Basement Exit', icon: '🟡', badgeBg: '#fef3c7', badgeColor: '#a16207', barColor: '#d97706' };
  }
  if (role === 'basement_entry' || role === 'basement' || name.includes('basement') || name.includes('ramp')) {
    return { key: 'basement_entry', label: 'Basement Entry', icon: '🟠', badgeBg: '#ffedd5', badgeColor: '#c2410c', barColor: '#ea580c' };
  }
  if (role === 'parking' || name.includes('parking')) {
    return { key: 'parking', label: 'Parking', icon: '🅿️', badgeBg: '#e0f2fe', badgeColor: '#0369a1', barColor: '#0284c7' };
  }
  if (role === 'emergency' || name.includes('emergency') || name.includes('ambulance')) {
    return { key: 'emergency', label: 'Emergency', icon: '🔴', badgeBg: '#fee2e2', badgeColor: '#b91c1c', barColor: '#dc2626' };
  }
  return { key: 'checkpoint', label: 'Internal', icon: '📍', badgeBg: '#f1f5f9', badgeColor: '#475569', barColor: '#6366f1' };
}

/* ── Gate Traffic & Camera Flow Analysis ──────────────────── */

function GateAnalyticsCard({ analytics, devices, timeFilter, setTimeFilter, loading = false }) {
  const perCamera = analytics?.per_camera || {};

  const entryDevices = (devices || []).filter(d => d.role === 'entry');
  const exitDevices = (devices || []).filter(d => d.role === 'exit');
  // All internal devices: Porch, Basement, Parking, Checkpoint, Drop-off, etc.
  const internalDevices = (devices || []).filter(d => d.role !== 'entry' && d.role !== 'exit');

  const entryGateReads = entryDevices.reduce((sum, d) => sum + (perCamera[d.stream] || 0), 0);
  const cameraExits = exitDevices.reduce((sum, d) => sum + (perCamera[d.stream] || 0), 0);
  const onSiteCount = analytics?.on_site ?? 0;
  const totalExited = analytics?.exited ?? (entryGateReads > onSiteCount ? entryGateReads - onSiteCount : cameraExits);
  const totalInflow = (analytics && (analytics.exited != null || analytics.on_site != null))
    ? (totalExited + onSiteCount)
    : (entryGateReads || (analytics?.vehicles_today || 0));
  const inferredExits = Math.max(0, totalExited - cameraExits);
  const totalInternal = internalDevices.reduce((sum, d) => sum + (perCamera[d.stream] || 0), 0);
  const clearanceRate = totalInflow > 0 ? Math.min(100, Math.round((totalExited / totalInflow) * 100)) : 0;

  return (
    <div className="card">
      {/* Head */}
      <div className="head" style={{ padding: '14px 18px', flexWrap: 'wrap', gap: 10 }}>
        <div>
          <h3 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: 8 }}>
            <span>📊</span> Gate Traffic & Camera Flow Analysis
            <LoadingPill show={loading} text="Loading…" />
          </h3>
          <small style={{ color: '#8ca0bc', marginTop: 2, display: 'block' }}>
            Real-time vehicle passage volume across entry gates, internal zones, and exit checkpoints
          </small>
        </div>

        {/* Quick Time Range Presets */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
          {[
            { key: '1h', label: '1h' },
            { key: '6h', label: '6h' },
            { key: 'today', label: 'Today' },
            { key: '24h', label: '24h' },
            { key: '7d', label: '7 Days' },
          ].map(btn => (
            <button
              key={btn.key}
              onClick={() => setTimeFilter && setTimeFilter(btn.key)}
              style={{
                padding: '4px 10px',
                fontSize: 11,
                fontWeight: 700,
                borderRadius: 6,
                border: timeFilter === btn.key ? '1px solid #0369a1' : '1px solid #cbd5e1',
                background: timeFilter === btn.key ? '#0284c7' : '#fff',
                color: timeFilter === btn.key ? '#fff' : '#475569',
                cursor: 'pointer'
              }}
            >
              {btn.label}
            </button>
          ))}
          <span className="badge" style={{ background: '#e0f2fe', color: '#0369a1', fontWeight: 700, fontSize: 11 }}>
            ⚡ Low-Latency GPU Telemetry
          </span>
        </div>
      </div>

      <div className="body loading-wrap" style={{ padding: '18px' }}>
        <LoadingOverlay show={loading} text="Updating gate analysis…" />
        {/* KPI Mini Summary Tiles */}
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))', gap: 14, marginBottom: 20 }}>
          <div style={{ background: '#f0fdf4', border: '1px solid #bbf7d0', borderRadius: 10, padding: '12px 16px' }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6, marginBottom: 4 }}>
              <div style={{ fontSize: 11, fontWeight: 700, color: '#166534', textTransform: 'uppercase' }}>
                🟢 Total Inflow (All Cameras)
              </div>
              <InfoTip
                title="Total Inflow (All Cameras)"
                text="Total vehicle visits recorded across all cameras (Entry, Basement, Porch, and Exit) in the selected time range. Equals Total Departed + Currently Inside."
                align="left"
              />
            </div>
            <div style={{ fontSize: 24, fontWeight: 900, color: '#14532d' }}>
              {totalInflow.toLocaleString()}
            </div>
            <div style={{ fontSize: 11, color: '#15803d', marginTop: 2 }}>
              All cameras • {entryGateReads.toLocaleString()} entry gate reads
            </div>
          </div>

          <div style={{ background: '#eff6ff', border: '1px solid #bfdbfe', borderRadius: 10, padding: '12px 16px' }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6, marginBottom: 4 }}>
              <div style={{ fontSize: 11, fontWeight: 700, color: '#1e40af', textTransform: 'uppercase' }}>
                🔵 Total Departed
              </div>
              <InfoTip
                title="Total Departed"
                text="Vehicles from this time range that have left campus — either verified by an Exit camera or auto-closed after 45 minutes with no new sighting."
              />
            </div>
            <div style={{ fontSize: 24, fontWeight: 900, color: '#1e3a8a' }}>
              {totalExited.toLocaleString()}
            </div>
            <div style={{ fontSize: 11, color: '#2563eb', marginTop: 2 }}>
              {cameraExits} camera verified • {inferredExits} grace timeout
            </div>
          </div>

          <div style={{ background: '#fefce8', border: '1px solid #fef08a', borderRadius: 10, padding: '12px 16px' }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6, marginBottom: 4 }}>
              <div style={{ fontSize: 11, fontWeight: 700, color: '#854d0e', textTransform: 'uppercase' }}>
                🟡 Currently Inside
              </div>
              <InfoTip
                title="Currently Inside"
                text="Vehicles from this time range still active on campus — last seen within the past 45 minutes with no exit camera read yet."
              />
            </div>
            <div style={{ fontSize: 24, fontWeight: 900, color: '#713f12' }}>
              {onSiteCount.toLocaleString()}
            </div>
            <div style={{ fontSize: 11, color: '#a16207', marginTop: 2 }}>
              Active on campus (seen &lt; 45m)
            </div>
          </div>

          <div style={{ background: '#faf5ff', border: '1px solid #e9d5ff', borderRadius: 10, padding: '12px 16px' }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6, marginBottom: 4 }}>
              <div style={{ fontSize: 11, fontWeight: 700, color: '#6b21a8', textTransform: 'uppercase' }}>
                ⏱ Clearance Rate
              </div>
              <InfoTip
                title="Clearance Rate"
                text="Percentage of inflow vehicles in this time range that have already departed (Total Departed ÷ Total Inflow)."
              />
            </div>
            <div style={{ fontSize: 24, fontWeight: 900, color: '#581c87' }}>
              {clearanceRate}%
            </div>
            <div style={{ fontSize: 11, color: '#7e22ce', marginTop: 2 }}>
              Exited vs entered ratio
            </div>
          </div>
        </div>

        {/* Gate Breakdown Columns: Entry vs Checkpoints/Internal Zones vs Exit */}
        <div
          className="gate-cols-grid"
          style={{ display: 'grid', gridTemplateColumns: `repeat(auto-fit, minmax(${internalDevices.length > 0 ? '240px' : '280px'}, 1fr))`, gap: 18 }}
        >
          {/* Entry Gates Column */}
          <div style={{ background: '#fff', border: '1px solid #e2e8f0', borderRadius: 10, padding: '16px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                <span style={{ fontSize: 14 }}>🟢</span>
                <span style={{ fontWeight: 800, fontSize: 13, color: '#0f172a' }}>Entry Checkpoints</span>
              </div>
              <span className="badge" style={{ background: '#dcfce7', color: '#15803d', fontWeight: 700, fontSize: 11 }}>
                {entryGateReads.toLocaleString()} Total
              </span>
            </div>

            <div style={{ display: 'grid', gap: 12 }}>
              {entryDevices.map(d => {
                const count = perCamera[d.stream] || 0;
                const pct = entryGateReads > 0 ? Math.round((count / entryGateReads) * 100) : 0;
                return (
                  <div key={d.stream} style={{ background: '#f8fafc', padding: '10px 14px', borderRadius: 8, border: '1px solid #f1f5f9' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                      <span style={{ fontWeight: 700, fontSize: 12, color: '#1e293b' }}>{d.name}</span>
                      <span style={{ fontSize: 12, fontWeight: 800, color: '#0f172a' }}>
                        {count.toLocaleString()} <span style={{ fontSize: 11, color: '#64748b', fontWeight: 600 }}>({pct}%)</span>
                      </span>
                    </div>
                    <div style={{ height: 7, background: '#e2e8f0', borderRadius: 4, overflow: 'hidden' }}>
                      <div style={{ width: `${pct}%`, height: '100%', background: '#16a34a', borderRadius: 4, transition: 'width 0.4s ease' }} />
                    </div>
                  </div>
                );
              })}
              {entryDevices.length === 0 && (
                <div style={{ color: '#94a3b8', fontSize: 12, textAlign: 'center', padding: 12 }}>No entry cameras registered</div>
              )}
            </div>
          </div>

          {/* Internal Zones & Checkpoints Column (Dynamically surfaces and handles Porch, Basement, Parking, etc.) */}
          {internalDevices.length > 0 && (
            <div style={{ background: '#fff', border: '1px solid #e2e8f0', borderRadius: 10, padding: '16px' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <span style={{ fontSize: 14 }}>🏢</span>
                  <span style={{ fontWeight: 800, fontSize: 13, color: '#0f172a' }}>Internal Zones & Checkpoints</span>
                </div>
                <span className="badge" style={{ background: '#f3e8ff', color: '#7e22ce', fontWeight: 700, fontSize: 11 }}>
                  {totalInternal.toLocaleString()} Total
                </span>
              </div>

              <div style={{ display: 'grid', gap: 12 }}>
                {internalDevices.map(d => {
                  const zone = getDeviceZone(d);
                  const count = perCamera[d.stream] || 0;
                  const pct = totalInflow > 0 ? Math.round((count / totalInflow) * 100) : 0;
                  return (
                    <div key={d.stream} style={{ background: '#f8fafc', padding: '10px 14px', borderRadius: 8, border: '1px solid #f1f5f9' }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                          <span style={{ fontSize: 9, fontWeight: 800, background: zone.badgeBg, color: zone.badgeColor, padding: '2px 6px', borderRadius: 4, textTransform: 'uppercase' }}>
                            {zone.icon} {zone.label}
                          </span>
                          <span style={{ fontWeight: 700, fontSize: 12, color: '#1e293b' }}>{d.name}</span>
                        </div>
                        <span style={{ fontSize: 12, fontWeight: 800, color: '#0f172a' }}>
                          {count.toLocaleString()} <span style={{ fontSize: 11, color: '#64748b', fontWeight: 600 }}>({pct}% of entries)</span>
                        </span>
                      </div>
                      <div style={{ height: 7, background: '#e2e8f0', borderRadius: 4, overflow: 'hidden' }}>
                        <div style={{ width: `${Math.min(100, pct)}%`, height: '100%', background: zone.barColor, borderRadius: 4, transition: 'width 0.4s ease' }} />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Exit Gates Column */}
          <div style={{ background: '#fff', border: '1px solid #e2e8f0', borderRadius: 10, padding: '16px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                <span style={{ fontSize: 14 }}>🔵</span>
                <span style={{ fontWeight: 800, fontSize: 13, color: '#0f172a' }}>Exit Checkpoints</span>
              </div>
              <span className="badge" style={{ background: '#dbeafe', color: '#1d4ed8', fontWeight: 700, fontSize: 11 }}>
                {cameraExits.toLocaleString()} Camera Verified
              </span>
            </div>

            <div style={{ display: 'grid', gap: 12 }}>
              {exitDevices.map(d => {
                const count = perCamera[d.stream] || 0;
                const pct = cameraExits > 0 ? Math.round((count / cameraExits) * 100) : 0;
                return (
                  <div key={d.stream} style={{ background: '#f8fafc', padding: '10px 14px', borderRadius: 8, border: '1px solid #f1f5f9' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                      <span style={{ fontWeight: 700, fontSize: 12, color: '#1e293b' }}>{d.name}</span>
                      <span style={{ fontSize: 12, fontWeight: 800, color: '#0f172a' }}>
                        {count.toLocaleString()} <span style={{ fontSize: 11, color: '#64748b', fontWeight: 600 }}>({pct}%)</span>
                      </span>
                    </div>
                    <div style={{ height: 7, background: '#e2e8f0', borderRadius: 4, overflow: 'hidden' }}>
                      <div style={{ width: `${pct}%`, height: '100%', background: '#2563eb', borderRadius: 4, transition: 'width 0.4s ease' }} />
                    </div>
                  </div>
                );
              })}
              {exitDevices.length === 0 && (
                <div style={{ color: '#94a3b8', fontSize: 12, textAlign: 'center', padding: 12 }}>No exit cameras registered</div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

/* ── Inflow Volume Timeline (Hourly / Daily Pulse Card) ──────── */

function InflowVolumeTimelineCard({ analytics, timeFilter, loading = false }) {
  const [timelineMode, setTimelineMode] = useState('hourly'); // 'hourly' | 'daily'

  const hourly = analytics?.hourly_entries || [];
  const dailyEntries = useMemo(() => {
    const map = {};
    (analytics?.hourly_entries || []).forEach(h => {
      const d = new Date(h.bucket);
      const dayLabel = d.toLocaleDateString('en-IN', { timeZone: 'Asia/Kolkata', day: '2-digit', month: 'short' });
      map[dayLabel] = (map[dayLabel] || 0) + h.count;
    });
    return Object.entries(map).map(([dayLabel, count]) => ({ dayLabel, count }));
  }, [analytics?.hourly_entries]);

  const isDaily = timelineMode === 'daily' || timeFilter === '7d';
  const timelineItems = isDaily ? dailyEntries : hourly;

  const maxPeak = Math.max(...timelineItems.map(item => item.count), 1);
  const windowTotal = timelineItems.reduce((acc, item) => acc + (item.count || 0), 0);
  const windowAvg = timelineItems.length > 0 ? Math.round(windowTotal / timelineItems.length) : 0;
  const normalizedBars = timelineItems.map(item => {
    const label = isDaily
      ? item.dayLabel
      : new Date(item.bucket).toLocaleTimeString('en-IN', { timeZone: 'Asia/Kolkata', hour: 'numeric', hour12: true });
    return {
      key: isDaily ? item.dayLabel : item.bucket,
      label,
      count: item.count || 0
    };
  });

  if (normalizedBars.length === 0 && !loading) return null;

  return (
    <div className="tl-card loading-wrap" style={{ marginTop: 0, borderRadius: 16, padding: '16px 18px' }}>
      <LoadingOverlay show={loading} text="Updating timeline…" />
      <div className="tl-head">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
          <span style={{ fontWeight: 800, fontSize: 13, color: '#0f172a', display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            📈 {isDaily ? 'Daily Traffic Volume' : 'Inflow Volume Timeline'}
            <span style={{ fontSize: 10, fontWeight: 600, color: '#64748b' }}>
              ({isDaily ? 'Daily Trend' : 'Hourly Pulse'})
            </span>
          </span>
          <LoadingPill show={loading} text="Loading…" />
          {/* Granularity Switcher: Hourly vs Daily */}
          <div style={{ display: 'inline-flex', background: '#e2e8f0', borderRadius: 7, padding: 2 }}>
            <button
              type="button"
              onClick={() => setTimelineMode('hourly')}
              style={{
                padding: '3px 9px', fontSize: 10, fontWeight: 700, border: 'none', borderRadius: 5,
                background: !isDaily ? '#fff' : 'transparent',
                color: !isDaily ? '#0f172a' : '#64748b', cursor: 'pointer',
                boxShadow: !isDaily ? '0 1px 3px rgba(0,0,0,0.1)' : 'none'
              }}
            >
              ⏱ Hourly
            </button>
            <button
              type="button"
              onClick={() => setTimelineMode('daily')}
              style={{
                padding: '3px 9px', fontSize: 10, fontWeight: 700, border: 'none', borderRadius: 5,
                background: isDaily ? '#fff' : 'transparent',
                color: isDaily ? '#0f172a' : '#64748b', cursor: 'pointer',
                boxShadow: isDaily ? '0 1px 3px rgba(0,0,0,0.1)' : 'none'
              }}
            >
              📅 Daily
            </button>
          </div>
        </div>

        {/* Metrics Summary Pills */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <span className="tl-pill peak">
            🔥 Peak: <b>{maxPeak.toLocaleString()}</b> {isDaily ? '/day' : '/hr'}
          </span>
          <span className="tl-pill">
            Avg: <b>{windowAvg.toLocaleString()}</b>
          </span>
          <span className={`tl-pill total ${isDaily ? 'daily' : ''}`}>
            Total: <b>{windowTotal.toLocaleString()}</b>
          </span>
        </div>
      </div>

      {/* Chart Plot Canvas */}
      <div className="tl-plot-wrap">
        <div className="tl-yaxis">
          <span>{maxPeak}</span>
          <span>{Math.round(maxPeak / 2)}</span>
          <span>0</span>
        </div>

        <div className="tl-canvas">
          <div className="tl-canvas-inner" style={{ minWidth: normalizedBars.length > 8 ? `${normalizedBars.length * 64}px` : '100%' }}>
            <div className="tl-gridlines">
              <div className="tl-gridline" />
              <div className="tl-gridline" />
              <div className="tl-gridline base" />
            </div>

            {normalizedBars.length > 1 && windowAvg > 0 && (
              <div
                className="tl-avg-line"
                style={{
                  top: `${24 + Math.round(Math.max(0, Math.min(1, 1 - windowAvg / maxPeak)) * 108)}px`
                }}
              >
                <span className="tl-avg-tag">avg {windowAvg}</span>
              </div>
            )}

            <div className="tl-bars">
              {normalizedBars.map(bar => {
                const barPx = bar.count > 0 ? Math.max(6, Math.round((bar.count / maxPeak) * 108)) : 3;
                const sharePct = windowTotal > 0 ? Math.round((bar.count / windowTotal) * 100) : 0;
                const isPeak = bar.count === maxPeak && maxPeak > 0;
                const modeClass = isDaily ? 'daily' : 'hourly';
                return (
                  <div key={bar.key} className="tl-col" title={`${bar.label}: ${bar.count.toLocaleString()} vehicles (${sharePct}% of window)`}>
                    <div className="tl-track">
                      <span className={`tl-val ${isPeak ? 'peak' : ''}`}>
                        {isPeak ? '★ ' : ''}{bar.count.toLocaleString()}
                      </span>
                      <div
                        className={`tl-bar ${modeClass} ${isPeak ? 'peak' : ''}`}
                        style={{ height: `${barPx}px` }}
                      />
                    </div>
                    <div className="tl-xlab">
                      <b>{bar.label}</b>
                      <small>{sharePct}%</small>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

/* ── Security Gate Vehicle Counts (Incoming/Outgoing DB + Remaining Live) ── */

const VEHICLE_TYPE_META = [
  { key: 'car', label: 'Cars', singular: 'Car', icon: '🚗', color: '#235496', bg: '#eaf1fa' },
  { key: 'bike', label: 'Bikes', singular: 'Bike', icon: '🏍️', color: '#6932b5', bg: '#f3effc' },
  { key: 'auto', label: 'Autos', singular: 'Auto', icon: '🛺', color: '#147a6d', bg: '#e7f7f4' },
  { key: 'ambulance', label: 'Ambulances', singular: 'Ambulance', icon: '🚑', color: '#b82323', bg: '#feebeb' },
];

const BASEMENT_VEHICLE_TYPE_META = VEHICLE_TYPE_META.filter(vt => vt.key === 'car');

function VehicleCountMatrixCard({
  title,
  subtitle,
  inLabel,
  outLabel,
  inPillClass = 'in',
  outPillClass = 'out',
  totalLabel,
  allTimeLabel,
  vehicleTypes = VEHICLE_TYPE_META,
  incoming,
  outgoing,
  allTimeIn = 0,
  allTimeOut = 0,
  range,
  setRange,
  customStart,
  setCustomStart,
  customEnd,
  setCustomEnd,
  loading = false,
  onOpenHistory
}) {
  const isFullTypes = vehicleTypes.length === VEHICLE_TYPE_META.length;
  const inTotal = isFullTypes
    ? (incoming.total || 0)
    : vehicleTypes.reduce((sum, vt) => sum + (incoming[vt.key] || 0), 0);
  const outTotal = isFullTypes
    ? (outgoing.total || 0)
    : vehicleTypes.reduce((sum, vt) => sum + (outgoing[vt.key] || 0), 0);
  const totalNet = Math.max(0, inTotal - outTotal);

  return (
    <div className="card">
      <div className="head" style={{ flexWrap: 'wrap', gap: 8 }}>
        <div>
          <h3>{title}</h3>
          <small>{subtitle}</small>
        </div>
        <LoadingPill show={loading} text="Loading…" />
      </div>

      <div className="body" style={{ padding: '12px 16px' }}>
        {/* Historical Range Quick Switcher */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 4, flexWrap: 'wrap', marginBottom: 10 }}>
          {[
            { k: '1h', label: '1h' },
            { k: 'today', label: 'Today' },
            { k: '24h', label: '24h' },
            { k: '7d', label: '7d' },
            { k: 'all', label: 'All Time' },
            { k: 'custom', label: '📅 Custom' },
          ].map(item => (
            <button
              key={item.k}
              type="button"
              className={`vc-range-btn ${range === item.k ? 'active' : ''}`}
              onClick={() => setRange(item.k)}
            >
              {item.label}
            </button>
          ))}
        </div>

        {range === 'custom' && (
          <div style={{ display: 'grid', gap: 6, padding: 8, background: '#f8fafd', border: '1px solid #e1e7f0', borderRadius: 8, marginBottom: 10 }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
              <span style={{ fontSize: 10, fontWeight: 700, color: '#5d7089' }}>From:</span>
              <input
                type="datetime-local"
                value={customStart}
                onChange={e => setCustomStart(e.target.value)}
                style={{ flex: 1, fontSize: 10, padding: '3px 6px', border: '1px solid #dfe6f0', borderRadius: 5 }}
              />
            </div>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
              <span style={{ fontSize: 10, fontWeight: 700, color: '#5d7089' }}>To:</span>
              <input
                type="datetime-local"
                value={customEnd}
                onChange={e => setCustomEnd(e.target.value)}
                style={{ flex: 1, fontSize: 10, padding: '3px 6px', border: '1px solid #dfe6f0', borderRadius: 5 }}
              />
            </div>
          </div>
        )}

        <div className="loading-wrap" style={{ borderRadius: 8 }}>
          <LoadingOverlay show={loading} text="Updating counts…" />
          {/* Incoming vs Outgoing Breakdown Table */}
          <table className="vc-matrix">
            <thead>
              <tr>
                <th>Vehicle Type</th>
                <th className="num">{inLabel}</th>
                <th className="num">{outLabel}</th>
                <th className="num">Net</th>
              </tr>
            </thead>
            <tbody>
              {vehicleTypes.map(vt => {
                const inCnt = incoming[vt.key] || 0;
                const outCnt = outgoing[vt.key] || 0;
                const net = Math.max(0, inCnt - outCnt);
                return (
                  <tr key={vt.key} style={vt.key === 'ambulance' ? { background: '#fffafa' } : undefined}>
                    <td>
                      <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                        <span>{vt.icon}</span>
                        <span style={{ fontWeight: 700, color: vt.key === 'ambulance' ? '#991b1b' : '#1e293b' }}>
                          {vt.label}
                        </span>
                      </span>
                    </td>
                    <td className="num"><span className={`vc-pill ${inPillClass}`}>{inCnt}</span></td>
                    <td className="num"><span className={`vc-pill ${outPillClass}`}>{outCnt}</span></td>
                    <td className="num">
                      <span className={`vc-pill ${net > 0 ? 'net-pos' : 'net-zero'}`}>
                        {net > 0 ? `+${net}` : net}
                      </span>
                    </td>
                  </tr>
                );
              })}
              <tr style={{ background: '#f8fafc' }}>
                <td style={{ fontWeight: 800, color: '#0f172a' }}>{totalLabel}</td>
                <td className="num"><b style={{ color: inPillClass === 'base-in' ? '#c2410c' : '#15803d', fontSize: 12 }}>{inTotal}</b></td>
                <td className="num"><b style={{ color: outPillClass === 'base-out' ? '#a16207' : '#1d4ed8', fontSize: 12 }}>{outTotal}</b></td>
                <td className="num"><b style={{ color: '#334155', fontSize: 12 }}>{totalNet > 0 ? `+${totalNet}` : totalNet}</b></td>
              </tr>
            </tbody>
          </table>

          {/* Footer: All-Time DB Summary + History Modal Trigger */}
          <div style={{
            display: 'flex', alignItems: 'center', justifyContent: 'space-between',
            gap: 8, marginTop: 12, paddingTop: 10, borderTop: '1px solid #eef2f7', flexWrap: 'wrap'
          }}>
            <small style={{ fontSize: 10, color: '#64748b', fontWeight: 600 }}>
              {allTimeLabel}: <b>{allTimeIn}</b> in • <b>{allTimeOut}</b> out
            </small>
            <button type="button" className="btn sm primary" onClick={onOpenHistory} style={{ padding: '5px 10px' }}>
              📜 Historical Records
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

function SecurityVehicleCountsCard({
  data, range, setRange, customStart, setCustomStart, customEnd, setCustomEnd, loading = false, onOpenHistory
}) {
  const emptyBucket = { car: 0, bike: 0, auto: 0, ambulance: 0, total: 0 };
  const incoming = data?.incoming || emptyBucket;
  const outgoing = data?.outgoing || emptyBucket;
  const allTime = data?.all_time || {};
  const basementIn = data?.basement?.incoming || emptyBucket;
  const basementOut = data?.basement?.outgoing || emptyBucket;
  const basementAll = data?.basement?.all_time || {};

  return (
    <>
      {/* 1. Saved Main Gate Incoming & Outgoing Counts Card */}
      <VehicleCountMatrixCard
        title="🛡️ Gate Vehicle Counts"
        subtitle="Incoming & Outgoing • Saved in Database"
        inLabel="🟢 Incoming"
        outLabel="🔵 Outgoing"
        inPillClass="in"
        outPillClass="out"
        totalLabel="Total Gate Flow"
        allTimeLabel="All-time DB"
        vehicleTypes={VEHICLE_TYPE_META}
        incoming={incoming}
        outgoing={outgoing}
        allTimeIn={allTime.incoming?.total || 0}
        allTimeOut={allTime.outgoing?.total || 0}
        range={range}
        setRange={setRange}
        customStart={customStart}
        setCustomStart={setCustomStart}
        customEnd={customEnd}
        setCustomEnd={setCustomEnd}
        loading={loading}
        onOpenHistory={() => onOpenHistory('main')}
      />

      {/* 2. Separate Basement Entry & Basement Exit Counts Card (Cars Only) */}
      <VehicleCountMatrixCard
        title="🅿️ Gate Vehicle Counts — Basement"
        subtitle="Basement Entry & Basement Exit • Cars Only • Saved in Database"
        inLabel="🟠 Basement Entry"
        outLabel="🟡 Basement Exit"
        inPillClass="base-in"
        outPillClass="base-out"
        totalLabel="Total Basement Flow"
        allTimeLabel="All-time Basement DB"
        vehicleTypes={BASEMENT_VEHICLE_TYPE_META}
        incoming={basementIn}
        outgoing={basementOut}
        allTimeIn={basementAll.incoming?.car || 0}
        allTimeOut={basementAll.outgoing?.car || 0}
        range={range}
        setRange={setRange}
        customStart={customStart}
        setCustomStart={setCustomStart}
        customEnd={customEnd}
        setCustomEnd={setCustomEnd}
        loading={loading}
        onOpenHistory={() => onOpenHistory('basement')}
      />
    </>
  );
}

/* ── Other Cameras — Live Only (Never Saved to DB) ─────────── */

function OtherCamerasLiveCard({ remaining = [] }) {
  const onlineCount = remaining.filter(c => c.online).length;
  return (
    <div className="card" style={{ flex: 1, display: 'flex', flexDirection: 'column' }}>
      <div className="head" style={{ flexWrap: 'wrap', gap: 8 }}>
        <div>
          <h3>📡 Other Cameras (Live Only)</h3>
          <small>Checkpoint &amp; internal live detections (in memory only)</small>
        </div>
        {remaining.length > 0 && (
          <span className="badge" style={{ background: '#f1f5f9', color: '#475569', fontSize: 10, fontWeight: 700 }}>
            {onlineCount}/{remaining.length} online
          </span>
        )}
      </div>
      <div className="body" style={{ padding: '14px 16px', flex: 1, display: 'flex', flexDirection: 'column' }}>
        {remaining.length > 0 ? (
          <div className="vc-live-grid">
            {remaining.map(cam => {
              const inf = cam.in_frame || { car: 0, bike: 0, auto: 0, ambulance: 0, total: 0 };
              return (
                <div key={cam.stream} className="vc-live-row">
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 6, minWidth: 0 }}>
                      <span
                        style={{
                          width: 8, height: 8, borderRadius: '50%', flex: 'none',
                          background: cam.online ? '#10b981' : '#94a3b8',
                          boxShadow: cam.online ? '0 0 0 3px rgba(16,185,129,0.2)' : 'none'
                        }}
                      />
                      <b style={{ fontSize: 12, color: '#1e293b', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={cam.name}>
                        {cam.name}
                      </b>
                      <span className={`badge ${cam.role}`} style={{ fontSize: 8 }}>{formatRoleLabel(cam.role)}</span>
                      {COUNTABLE_CAMERA_ROLES.has(cam.role) && cam.count_enabled === false && (
                        <span className="badge" style={{ background: '#fef3c7', color: '#92400e', fontSize: 8 }}>DB Off</span>
                      )}
                    </div>
                    <span style={{ fontSize: 10, fontWeight: 700, color: cam.online ? '#059669' : '#94a3b8', flex: 'none' }}>
                      {cam.online ? `${inf.total} in frame` : 'Offline'}
                    </span>
                  </div>

                  <div className="vc-mini-grid">
                    {VEHICLE_TYPE_META.map(vt => (
                      <div key={vt.key} className="vc-mini-chip" title={`In view: ${inf[vt.key] || 0}`}>
                        <span>{vt.icon} {vt.label}</span>
                        <b>{inf[vt.key] || 0}</b>
                      </div>
                    ))}
                  </div>
                </div>
              );
            })}
          </div>
        ) : (
          <div className="empty" style={{ padding: 12 }}>
            All registered Entry &amp; Exit cameras are saving directly to Gate History.
          </div>
        )}
      </div>
    </div>
  );
}

/* ── Historical Incoming & Outgoing Security Modal ─────────── */

function exportGateHistoryToExcel({ data, scope = 'main', rangeLabel, granularity, dirFilter, typeFilter }) {
  const wb = XLSX.utils.book_new();
  const isBasement = scope === 'basement';
  const emptyBucket = { car: 0, bike: 0, auto: 0, ambulance: 0, total: 0 };
  const inc = isBasement ? (data?.basement?.incoming || emptyBucket) : (data?.incoming || emptyBucket);
  const out = isBasement ? (data?.basement?.outgoing || emptyBucket) : (data?.outgoing || emptyBucket);
  const allowedDirs = isBasement ? ['basement_incoming', 'basement_outgoing'] : ['incoming', 'outgoing'];
  const inDirKey = isBasement ? 'basement_incoming' : 'incoming';
  const outDirKey = isBasement ? 'basement_outgoing' : 'outgoing';
  const inColLabel = isBasement ? 'Basement Entry' : 'Incoming';
  const outColLabel = isBasement ? 'Basement Exit' : 'Outgoing';
  const inBucketPrefix = isBasement ? 'Entry' : 'In';
  const outBucketPrefix = isBasement ? 'Exit' : 'Out';
  const resolvedGranularity = data?.window?.granularity || granularity || 'hourly';
  const isDaily = resolvedGranularity === 'daily';

  const baseTypes = isBasement ? BASEMENT_VEHICLE_TYPE_META : VEHICLE_TYPE_META;
  const activeTypeFilter = isBasement ? 'all' : typeFilter;
  const typeEntries = activeTypeFilter === 'all'
    ? baseTypes
    : baseTypes.filter(vt => vt.key === activeTypeFilter);

  const showIn = dirFilter === 'all' || dirFilter === inDirKey;
  const showOut = dirFilter === 'all' || dirFilter === outDirKey;

  // Build Summary & Gate-wise tables
  const summaryHeader = ['Vehicle Type'];
  if (showIn) summaryHeader.push(inColLabel);
  if (showOut) summaryHeader.push(outColLabel);
  if (showIn && showOut) summaryHeader.push('Net Flow');

  const summaryRows = typeEntries.map(vt => {
    const iVal = Number(inc[vt.key] || 0);
    const oVal = Number(out[vt.key] || 0);
    const row = [vt.label];
    if (showIn) row.push(iVal);
    if (showOut) row.push(oVal);
    if (showIn && showOut) row.push(Math.max(0, iVal - oVal));
    return row;
  });
  if (activeTypeFilter === 'all') {
    const totIn = isBasement ? Number(inc.car || 0) : Number(inc.total || 0);
    const totOut = isBasement ? Number(out.car || 0) : Number(out.total || 0);
    const totRow = [isBasement ? 'Total Basement Flow' : 'Total Gate Flow'];
    if (showIn) totRow.push(totIn);
    if (showOut) totRow.push(totOut);
    if (showIn && showOut) totRow.push(Math.max(0, totIn - totOut));
    summaryRows.push(totRow);
  }

  const camFiltered = (data?.by_camera || []).filter(
    c => allowedDirs.includes(c.direction) && (dirFilter === 'all' || c.direction === dirFilter)
  );
  const camHeader = ['Gate Camera', 'Direction', ...typeEntries.map(vt => vt.label), 'Total'];
  const camRows = camFiltered.map(c => {
    const vals = typeEntries.map(vt => Number(c[vt.key] || 0));
    const total = activeTypeFilter === 'all' ? (isBasement ? Number(c.car || 0) : Number(c.total || 0)) : vals[0];
    return [c.name, getDirectionMeta(c.direction).label.toUpperCase(), ...vals, total];
  });

  // Build Time-Bucket Breakdown table (selected Hourly or Daily granularity)
  const timeHeader = ['Time Period (IST)'];
  if (showIn) {
    typeEntries.forEach(vt => timeHeader.push(`${inBucketPrefix} ${vt.label}`));
    if (activeTypeFilter === 'all') timeHeader.push(`${inBucketPrefix} Total`);
  }
  if (showOut) {
    typeEntries.forEach(vt => timeHeader.push(`${outBucketPrefix} ${vt.label}`));
    if (activeTypeFilter === 'all') timeHeader.push(`${outBucketPrefix} Total`);
  }
  if (showIn && showOut) timeHeader.push('Net Flow');

  const rawHist = isBasement ? (data?.basement?.history || []) : (data?.history || []);
  const histList = [...rawHist].reverse();
  const totalsAcc = new Array(Math.max(0, timeHeader.length - 1)).fill(0);
  const timeRows = histList.map(b => {
    const d = new Date(b.bucket);
    const lbl = isDaily
      ? d.toLocaleDateString('en-IN', { timeZone: 'Asia/Kolkata', day: '2-digit', month: 'short', year: 'numeric' })
      : d.toLocaleString('en-IN', { timeZone: 'Asia/Kolkata', day: '2-digit', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit', hour12: true });
    const i = b.incoming || {};
    const o = b.outgoing || {};
    const nums = [];
    let inSum = 0;
    let outSum = 0;
    if (showIn) {
      typeEntries.forEach(vt => nums.push(Number(i[vt.key] || 0)));
      inSum = isBasement ? Number(i.car || 0) : (activeTypeFilter === 'all' ? Number(i.total || 0) : Number(i[activeTypeFilter] || 0));
      if (activeTypeFilter === 'all') nums.push(inSum);
    }
    if (showOut) {
      typeEntries.forEach(vt => nums.push(Number(o[vt.key] || 0)));
      outSum = isBasement ? Number(o.car || 0) : (activeTypeFilter === 'all' ? Number(o.total || 0) : Number(o[activeTypeFilter] || 0));
      if (activeTypeFilter === 'all') nums.push(outSum);
    }
    if (showIn && showOut) nums.push(Math.max(0, inSum - outSum));
    nums.forEach((n, idx) => { totalsAcc[idx] += n; });
    return [lbl, ...nums];
  });
  if (timeRows.length > 0) {
    timeRows.push(['TOTAL', ...totalsAcc]);
  }

  const timeSectionTitle = isBasement
    ? (isDaily ? 'DAILY BASEMENT ENTRY & EXIT BREAKDOWN' : 'HOURLY BASEMENT ENTRY & EXIT BREAKDOWN')
    : (isDaily ? 'DAILY INCOMING & OUTGOING BREAKDOWN' : 'HOURLY INCOMING & OUTGOING BREAKDOWN');

  const dirFilterDisplay = dirFilter === 'all'
    ? (isBasement ? 'All Basement Directions' : 'All Main Gate Directions')
    : getDirectionMeta(dirFilter).label;

  // Sheet 1: Complete Gate Audit Overview (Summary + Gate-wise + Selected Hourly/Daily Breakdown)
  const nowIst = new Date().toLocaleString('en-IN', { timeZone: 'Asia/Kolkata', hour12: true });
  const sheet1AoA = [
    [isBasement ? 'Medanta Hospital — Basement Gate Vehicle Counts & Audit Log' : 'Medanta Hospital — Gate Vehicle Counts & Security Audit'],
    ['Generated (IST)', nowIst, 'Window', rangeLabel],
    ['Granularity', isDaily ? 'Daily Buckets' : 'Hourly Buckets', 'Direction', dirFilterDisplay],
    ['Vehicle Type Filter', isBasement ? 'Cars Only (Basement)' : (typeFilter === 'all' ? 'All Vehicle Types' : typeFilter.toUpperCase())],
    [],
    ['SUMMARY BY VEHICLE TYPE'],
    summaryHeader,
    ...summaryRows,
    [],
    ['GATE-WISE BREAKDOWN'],
    camHeader,
    ...(camRows.length > 0 ? camRows : [['No gate breakdown records in selected window']]),
    [],
    [timeSectionTitle],
    timeHeader,
    ...(timeRows.length > 0 ? timeRows : [['No historical gate vehicle records in selected window']])
  ];
  const maxColsS1 = Math.max(camHeader.length, timeHeader.length, 7);
  const ws1 = XLSX.utils.aoa_to_sheet(sheet1AoA);
  ws1['!cols'] = [{ wch: 28 }, { wch: 20 }, ...new Array(maxColsS1 - 2).fill(0).map(() => ({ wch: 14 }))];
  XLSX.utils.book_append_sheet(wb, ws1, isBasement ? 'Basement Audit Summary' : 'Gate Audit Summary');

  // Sheet 2: Dedicated Selected Hourly or Daily Breakdown Tab
  const ws2 = XLSX.utils.aoa_to_sheet([timeHeader, ...(timeRows.length > 0 ? timeRows : [['No records']])]);
  ws2['!cols'] = [{ wch: 26 }, ...timeHeader.slice(1).map(() => ({ wch: 14 }))];
  XLSX.utils.book_append_sheet(wb, ws2, isDaily ? 'Daily Breakdown' : 'Hourly Breakdown');

  // Sheet 3: Tracked Gate Events Log
  const evFiltered = (data?.recent_events || []).filter(ev => {
    if (!allowedDirs.includes(ev.direction)) return false;
    if (dirFilter !== 'all' && ev.direction !== dirFilter) return false;
    if (isBasement && ev.vehicle_type !== 'car') return false;
    if (!isBasement && typeFilter !== 'all' && ev.vehicle_type !== typeFilter) return false;
    return true;
  });
  const evHeaders = ['S.No', 'Date & Time (IST)', 'Direction', 'Gate Camera', 'Gate Group', 'Matched Cameras', 'Vehicle Type', 'License Plate', 'Confidence (%)'];
  const evRows = evFiltered.map((ev, idx) => [
    idx + 1,
    tsDate(ev.ts),
    getDirectionMeta(ev.direction).label.toUpperCase(),
    ev.camera || '—',
    ev.gate_group || 'Default',
    (ev.merged_cameras && ev.merged_cameras.length > 0) ? ev.merged_cameras.join(', ') : (ev.camera || '—'),
    (ev.vehicle_type || '').toUpperCase(),
    ev.plate || '—',
    ev.confidence != null ? Math.round(ev.confidence * 100) : '—'
  ]);
  const ws3 = XLSX.utils.aoa_to_sheet([evHeaders, ...evRows]);
  ws3['!cols'] = [
    { wch: 7 }, { wch: 24 }, { wch: 16 }, { wch: 24 },
    { wch: 16 }, { wch: 28 }, { wch: 14 }, { wch: 16 }, { wch: 14 }
  ];
  XLSX.utils.book_append_sheet(wb, ws3, isBasement ? 'Basement Events' : 'Tracked Gate Events');

  const now = new Date();
  const istDate = now.toLocaleDateString('en-CA', { timeZone: 'Asia/Kolkata' });
  const istTime = now.toLocaleTimeString('en-GB', { timeZone: 'Asia/Kolkata', hour: '2-digit', minute: '2-digit', hour12: false }).replace(':', '-');
  const filePrefix = isBasement ? 'Medanta_Basement_Gate_Counts_' : 'Medanta_Gate_Vehicle_Counts_';
  XLSX.writeFile(wb, `${filePrefix}${istDate}_${istTime}.xlsx`);
  return evFiltered.length;
}

function VehicleHistoryModal({ open, scope = 'main', onClose, initialData }) {
  const isBasement = scope === 'basement';
  const allowedDirs = isBasement ? ['basement_incoming', 'basement_outgoing'] : ['incoming', 'outgoing'];
  const [histRange, setHistRange] = useState('24h');
  const [fromStr, setFromStr] = useState(() => {
    const d = new Date(Date.now() - 7 * 86400000);
    return d.toISOString().slice(0, 16);
  });
  const [toStr, setToStr] = useState(() => new Date().toISOString().slice(0, 16));
  const [granularity, setGranularity] = useState('hourly');
  const [dirFilter, setDirFilter] = useState('all');
  const [typeFilter, setTypeFilter] = useState('all');
  const [histData, setHistData] = useState(initialData || null);
  const [loading, setLoading] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [exportMsg, setExportMsg] = useState(null);
  const [histPage, setHistPage] = useState(1);
  const [histPageSize, setHistPageSize] = useState(15);
  const [evPage, setEvPage] = useState(1);
  const [evPageSize, setEvPageSize] = useState(15);

  useEffect(() => {
    if (!open) return;
    setDirFilter('all');
    setTypeFilter('all');
    setHistPage(1);
    setEvPage(1);
    setHistData(initialData || null);
  }, [open, scope]);

  useEffect(() => {
    setHistPage(1);
    setEvPage(1);
  }, [histRange, fromStr, toStr, granularity, dirFilter, typeFilter]);

  const buildQuery = useCallback((limitVal = 200, includeTypeFilter = false) => {
    let qs = `granularity=${granularity}&limit=${limitVal}`;
    if (histRange === 'custom') {
      const fMs = new Date(fromStr).getTime() || 0;
      const tMs = new Date(toStr).getTime() || Date.now();
      qs += `&from_ts=${fMs}&to_ts=${tMs}`;
    } else {
      qs += `&hours=${histRange === '7d' ? '168' : histRange === '30d' ? '720' : histRange === '24h' ? '24' : histRange}`;
    }
    const effectiveDir = dirFilter !== 'all' ? dirFilter : scope;
    qs += `&direction=${encodeURIComponent(effectiveDir)}`;
    if (isBasement) {
      qs += '&type=car';
    } else if (includeTypeFilter && typeFilter !== 'all') {
      qs += `&type=${encodeURIComponent(typeFilter)}`;
    }
    return qs;
  }, [scope, isBasement, histRange, fromStr, toStr, granularity, dirFilter, typeFilter]);

  const histReqRef = useRef(0);
  const fetchHistory = useCallback(async () => {
    if (!open) return;
    const reqId = ++histReqRef.current;
    setLoading(true);
    try {
      const res = await api('/vehicle-counts?' + buildQuery(200, false));
      if (reqId === histReqRef.current) setHistData(res);
    } catch (e) {
      console.error('Failed to load historical vehicle counts:', e);
    } finally {
      if (reqId === histReqRef.current) setLoading(false);
    }
  }, [open, buildQuery]);

  useEffect(() => {
    fetchHistory();
  }, [fetchHistory]);

  useEffect(() => {
    if (!open) return;
    const handleKey = (e) => { if (e.key === 'Escape') onClose(); };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [open, onClose]);

  if (!open) return null;

  const emptyBucket = { car: 0, bike: 0, auto: 0, ambulance: 0, total: 0 };
  const modalTypes = isBasement ? BASEMENT_VEHICLE_TYPE_META : VEHICLE_TYPE_META;
  const incoming = isBasement ? (histData?.basement?.incoming || emptyBucket) : (histData?.incoming || emptyBucket);
  const outgoing = isBasement ? (histData?.basement?.outgoing || emptyBucket) : (histData?.outgoing || emptyBucket);
  const byCamera = (histData?.by_camera || []).filter(
    c => allowedDirs.includes(c.direction) && (dirFilter === 'all' || c.direction === dirFilter)
  );
  const rawHist = isBasement ? (histData?.basement?.history || []) : (histData?.history || []);
  const historyRows = [...rawHist].reverse();
  const events = (histData?.recent_events || []).filter(ev => {
    if (!allowedDirs.includes(ev.direction)) return false;
    if (dirFilter !== 'all' && ev.direction !== dirFilter) return false;
    if (isBasement && ev.vehicle_type !== 'car') return false;
    if (!isBasement && typeFilter !== 'all' && ev.vehicle_type !== typeFilter) return false;
    return true;
  });
  const histSafePage = Math.min(histPage, Math.max(1, Math.ceil(historyRows.length / histPageSize)));
  const pagedHistoryRows = historyRows.slice((histSafePage - 1) * histPageSize, histSafePage * histPageSize);
  const evSafePage = Math.min(evPage, Math.max(1, Math.ceil(events.length / evPageSize)));
  const pagedEvents = events.slice((evSafePage - 1) * evPageSize, evSafePage * evPageSize);
  const inModalTotal = isBasement ? (incoming.car || 0) : (incoming.total || 0);
  const outModalTotal = isBasement ? (outgoing.car || 0) : (outgoing.total || 0);
  const hasAnyRecords = inModalTotal > 0 || outModalTotal > 0 || historyRows.length > 0 || events.length > 0;

  const handleDownloadExcel = async () => {
    if (!hasAnyRecords || exporting) return;
    setExporting(true);
    try {
      let fullData = histData;
      try {
        fullData = await api('/vehicle-counts?' + buildQuery(10000, true));
      } catch {
        // Fallback to already loaded modal data if full fetch fails
      }
      const rangeNames = {
        today: 'Today (IST)',
        '24h': 'Last 24 Hours',
        '7d': 'Last 7 Days',
        '30d': 'Last 30 Days',
        all: 'All Time',
        custom: `${fromStr.replace('T', ' ')} to ${toStr.replace('T', ' ')}`
      };
      const evCount = exportGateHistoryToExcel({
        data: fullData,
        scope,
        rangeLabel: rangeNames[histRange] || histRange,
        granularity,
        dirFilter,
        typeFilter
      });
      setExportMsg(`✅ Exported Excel (${evCount} events)`);
      setTimeout(() => setExportMsg(null), 4000);
    } catch (err) {
      alert('Error generating Excel: ' + err.message);
    } finally {
      setExporting(false);
    }
  };

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal-box" style={{ width: 920, maxWidth: '95vw', maxHeight: '90vh', display: 'flex', flexDirection: 'column' }} onClick={e => e.stopPropagation()}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: '15px 20px', borderBottom: '1px solid #eef2f7', background: '#fbfcfe', gap: 10, flexWrap: 'wrap' }}>
          <div>
            <h3 style={{ margin: 0, fontSize: 16, fontWeight: 800, color: '#172138' }}>
              {isBasement ? '🅿️ Historical Basement Gate Counts & Audit Log' : '🛡️ Historical Gate Vehicle Counts & Security Audit Log'}
            </h3>
            <small style={{ color: '#8ca0bc', fontSize: 11 }}>
              {isBasement
                ? 'Basement Entry & Basement Exit breakdown saved permanently in database'
                : 'Incoming & outgoing vehicle breakdown saved permanently in database'}
            </small>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
            {exportMsg && (
              <span className="badge" style={{ background: '#e3f6ef', color: '#17835c', fontSize: 11, fontWeight: 700 }}>
                {exportMsg}
              </span>
            )}
            <button
              type="button"
              className="btn sm"
              onClick={handleDownloadExcel}
              disabled={exporting || !hasAnyRecords}
              style={{
                background: hasAnyRecords ? '#17835c' : '#cbd5e1',
                color: '#fff',
                borderColor: hasAnyRecords ? '#17835c' : '#cbd5e1',
                fontWeight: 700,
                fontSize: 11,
                padding: '6px 14px',
                display: 'inline-flex',
                alignItems: 'center',
                gap: 6,
                cursor: (hasAnyRecords && !exporting) ? 'pointer' : 'not-allowed',
                boxShadow: hasAnyRecords ? '0 2px 8px -2px rgba(23,131,92,0.45)' : 'none'
              }}
              title="Download Gate Summary, Time Breakdown & Tracked Events as an Excel (.xlsx) workbook"
            >
              {exporting ? <span className="spin-ring" /> : <span>📥</span>}
              <span>{exporting ? 'Generating Excel…' : 'Download Excel'}</span>
            </button>
            <button className="btn sm" onClick={onClose} style={{ borderRadius: '50%', width: 30, height: 30, padding: 0 }}>✕</button>
          </div>
        </div>

        {/* Filter Bar */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, padding: '10px 20px', background: '#f8fafd', borderBottom: '1px solid #eef2f7', flexWrap: 'wrap' }}>
          <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap' }}>
            {[
              { k: 'today', label: 'Today' },
              { k: '24h', label: '24h' },
              { k: '7d', label: '7 Days' },
              { k: '30d', label: '30 Days' },
              { k: 'all', label: 'All Time' },
              { k: 'custom', label: '📅 Custom' },
            ].map(b => (
              <button key={b.k} type="button" className={`vc-range-btn ${histRange === b.k ? 'active' : ''}`} onClick={() => setHistRange(b.k)}>
                {b.label}
              </button>
            ))}
          </div>
          <select value={granularity} onChange={e => setGranularity(e.target.value)} style={{ padding: '4px 8px', border: '1px solid #dfe6f0', borderRadius: 6, fontSize: 11, fontWeight: 700 }}>
            <option value="hourly">Hourly Buckets</option>
            <option value="daily">Daily Buckets</option>
          </select>
          <select value={dirFilter} onChange={e => setDirFilter(e.target.value)} style={{ padding: '4px 8px', border: '1px solid #dfe6f0', borderRadius: 6, fontSize: 11, fontWeight: 700 }}>
            {isBasement ? (
              <>
                <option value="all">All Basement Directions</option>
                <option value="basement_incoming">🟠 Basement Entry</option>
                <option value="basement_outgoing">🟡 Basement Exit</option>
              </>
            ) : (
              <>
                <option value="all">All Main Gate Directions</option>
                <option value="incoming">🟢 Main Gate Incoming</option>
                <option value="outgoing">🔵 Main Gate Outgoing</option>
              </>
            )}
          </select>
          {!isBasement && (
            <select value={typeFilter} onChange={e => setTypeFilter(e.target.value)} style={{ padding: '4px 8px', border: '1px solid #dfe6f0', borderRadius: 6, fontSize: 11, fontWeight: 700 }}>
              <option value="all">All Vehicle Types</option>
              <option value="car">🚗 Cars</option>
              <option value="bike">🏍️ Bikes</option>
              <option value="auto">🛺 Autos</option>
              <option value="ambulance">🚑 Ambulances</option>
            </select>
          )}
          <LoadingPill show={loading} text="Loading…" />
        </div>

        {histRange === 'custom' && (
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, padding: '8px 20px', background: '#f0f9f5', borderBottom: '1px solid #cce8de', flexWrap: 'wrap' }}>
            <span style={{ fontSize: 11, fontWeight: 700, color: '#17835c' }}>Custom Window:</span>
            <input type="datetime-local" value={fromStr} onChange={e => setFromStr(e.target.value)} style={{ border: '1px solid #bfe2d4', borderRadius: 6, fontSize: 11, padding: '3px 6px' }} />
            <span style={{ fontSize: 11, color: '#64748b' }}>to</span>
            <input type="datetime-local" value={toStr} onChange={e => setToStr(e.target.value)} style={{ border: '1px solid #bfe2d4', borderRadius: 6, fontSize: 11, padding: '3px 6px' }} />
          </div>
        )}

        <div className="loading-wrap" style={{ position: 'relative', flex: 1, minHeight: 0, display: 'flex', flexDirection: 'column' }}>
          <LoadingOverlay show={loading} text="Loading historical records…" />
          <div className="fixed-scroll" style={{ padding: 20, overflowY: 'auto', display: 'grid', gap: 18 }}>
            {/* Summary Totals Grid */}
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 10 }}>
              {modalTypes.map(vt => (
                <div key={vt.key} style={{ background: vt.bg, border: '1px solid #e2e8f0', borderRadius: 10, padding: '10px 14px' }}>
                  <div style={{ fontSize: 11, fontWeight: 800, color: vt.color }}>{vt.icon} {vt.label.toUpperCase()}</div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: 6, fontSize: 12 }}>
                    <span>{isBasement ? 'Entry:' : 'In:'} <b style={{ color: isBasement ? '#c2410c' : '#15803d' }}>{incoming[vt.key] || 0}</b></span>
                    <span>{isBasement ? 'Exit:' : 'Out:'} <b style={{ color: isBasement ? '#a16207' : '#1d4ed8' }}>{outgoing[vt.key] || 0}</b></span>
                  </div>
                </div>
              ))}
            </div>

            {/* Per-Gate Breakdown */}
            {byCamera.length > 0 && (
              <div>
                <h4 style={{ margin: '0 0 8px', fontSize: 12, color: '#334155', textTransform: 'uppercase', letterSpacing: .4 }}>Gate-wise Breakdown</h4>
                <div className="fixed-scroll" style={{ maxHeight: 190, overflowY: 'auto', overflowX: 'auto', border: '1px solid #eef2f7', borderRadius: 8 }}>
                  <table className="vc-matrix" style={{ marginTop: 0 }}>
                    <thead style={{ position: 'sticky', top: 0, background: '#f8fafd', zIndex: 1 }}>
                      <tr>
                        <th>Gate Camera</th>
                        <th>Direction</th>
                        {modalTypes.map(vt => (
                          <th key={vt.key} className="num">{vt.icon} {vt.singular}</th>
                        ))}
                        <th className="num">Total</th>
                      </tr>
                    </thead>
                    <tbody>
                      {byCamera.map((c, idx) => {
                        const dm = getDirectionMeta(c.direction);
                        const camTotal = isBasement ? (c.car || 0) : (c.total || 0);
                        return (
                          <tr key={c.stream + c.direction + idx}>
                            <td><b>{c.name}</b></td>
                            <td><span className={`vc-pill ${dm.pill}`}>{dm.label}</span></td>
                            {modalTypes.map(vt => (
                              <td key={vt.key} className="num">{c[vt.key] || 0}</td>
                            ))}
                            <td className="num"><b>{camTotal}</b></td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            {/* Time-Bucket History Table */}
            <div>
              <h4 style={{ margin: '0 0 8px', fontSize: 12, color: '#334155', textTransform: 'uppercase', letterSpacing: .4 }}>
                {histData?.window?.granularity === 'daily' ? 'Daily' : 'Hourly'} {isBasement ? 'Basement Entry & Exit' : 'Incoming & Outgoing'} Breakdown
              </h4>
              {historyRows.length > 0 ? (
                <div className="fixed-scroll" style={{ maxHeight: 210, overflowY: 'auto', border: '1px solid #eef2f7', borderRadius: 8 }}>
                  <table className="vc-matrix" style={{ marginTop: 0 }}>
                    <thead style={{ position: 'sticky', top: 0, background: '#f8fafd' }}>
                      <tr>
                        <th>Time Period (IST)</th>
                        {!isBasement && <th className="num">In (Car / Bike / Auto / Amb)</th>}
                        <th className="num">{isBasement ? '🟠 Basement Entry (Cars)' : '🟢 In Total'}</th>
                        {!isBasement && <th className="num">Out (Car / Bike / Auto / Amb)</th>}
                        <th className="num">{isBasement ? '🟡 Basement Exit (Cars)' : '🔵 Out Total'}</th>
                      </tr>
                    </thead>
                    <tbody>
                      {pagedHistoryRows.map(b => {
                        const d = new Date(b.bucket);
                        const lbl = histData?.window?.granularity === 'daily'
                          ? d.toLocaleDateString('en-IN', { timeZone: 'Asia/Kolkata', day: '2-digit', month: 'short', year: 'numeric' })
                          : d.toLocaleString('en-IN', { timeZone: 'Asia/Kolkata', day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit', hour12: true });
                        const i = b.incoming, o = b.outgoing;
                        const bInTotal = isBasement ? (i.car || 0) : (i.total || 0);
                        const bOutTotal = isBasement ? (o.car || 0) : (o.total || 0);
                        return (
                          <tr key={b.bucket}>
                            <td>{lbl}</td>
                            {!isBasement && <td className="num">{i.car} / {i.bike} / {i.auto} / {i.ambulance}</td>}
                            <td className="num"><span className={`vc-pill ${isBasement ? 'base-in' : 'in'}`}>{bInTotal}</span></td>
                            {!isBasement && <td className="num">{o.car} / {o.bike} / {o.auto} / {o.ambulance}</td>}
                            <td className="num"><span className={`vc-pill ${isBasement ? 'base-out' : 'out'}`}>{bOutTotal}</span></td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                  <TablePaginator
                    page={histSafePage}
                    pageSize={histPageSize}
                    totalItems={historyRows.length}
                    onPageChange={setHistPage}
                    onPageSizeChange={sz => { setHistPage(1); setHistPageSize(sz); }}
                    pageSizeOptions={[10, 15, 25, 50]}
                    itemLabel="periods"
                  />
                </div>
              ) : (
                <div className="empty" style={{ border: '1px solid #eef2f7', borderRadius: 8 }}>
                  {isBasement ? 'No historical basement gate records in this selected window yet.' : 'No historical gate vehicle records in this selected window yet.'}
                </div>
              )}
            </div>

            {/* Detailed Security Audit Events */}
            <div>
              <h4 style={{ margin: '0 0 8px', fontSize: 12, color: '#334155', textTransform: 'uppercase', letterSpacing: .4 }}>
                Recent Tracked Gate Events ({events.length})
              </h4>
              {events.length > 0 ? (
                <div className="fixed-scroll" style={{ maxHeight: 280, overflowY: 'auto', border: '1px solid #eef2f7', borderRadius: 8 }}>
                  <table className="vc-matrix" style={{ marginTop: 0 }}>
                    <thead style={{ position: 'sticky', top: 0, background: '#f8fafd' }}>
                      <tr>
                        <th>Time (IST)</th>
                        <th>Direction</th>
                        <th>Gate Camera</th>
                        <th>Type</th>
                        <th>Plate (If Read)</th>
                        <th className="num">Conf</th>
                      </tr>
                    </thead>
                    <tbody>
                      {pagedEvents.map(ev => {
                        const extraCams = (ev.merged_cameras && ev.merged_cameras.length > 1) ? ev.merged_cameras.length - 1 : 0;
                        const dm = getDirectionMeta(ev.direction);
                        return (
                          <tr key={ev.id}>
                            <td style={{ whiteSpace: 'nowrap' }}>{tsDate(ev.ts)}</td>
                            <td><span className={`vc-pill ${dm.pill}`}>{dm.label}</span></td>
                            <td>
                              <span>{ev.camera}</span>
                              {extraCams > 0 && (
                                <span
                                  className="badge"
                                  style={{ marginLeft: 5, background: '#dcfce7', color: '#166534', fontSize: 8 }}
                                  title={`Merged across ${ev.merged_cameras.join(', ')}`}
                                >
                                  +{extraCams} cam
                                </span>
                              )}
                              {ev.gate_group && (
                                <span style={{ marginLeft: 5, fontSize: 9, color: '#64748b' }}>({ev.gate_group})</span>
                              )}
                            </td>
                            <td style={{ textTransform: 'capitalize' }}>{ev.vehicle_type}</td>
                            <td><b>{ev.plate || '—'}</b></td>
                            <td className="num">{ev.confidence != null ? `${Math.round(ev.confidence * 100)}%` : '—'}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                  <TablePaginator
                    page={evSafePage}
                    pageSize={evPageSize}
                    totalItems={events.length}
                    onPageChange={setEvPage}
                    onPageSizeChange={sz => { setEvPage(1); setEvPageSize(sz); }}
                    pageSizeOptions={[10, 15, 25, 50]}
                    itemLabel="events"
                  />
                </div>
              ) : (
                <div className="empty" style={{ border: '1px solid #eef2f7', borderRadius: 8 }}>No tracked events matching filter.</div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

/* ── Ambulance Email Dispatch Modal (matches 31030/31040 flow) ── */

function AmbulanceEmailDispatchModal({ alertData, onClose, onDispatched }) {
  const [toInput, setToInput] = useState('');
  const [subject, setSubject] = useState('');
  const [note, setNote] = useState('');
  const [sending, setSending] = useState(false);
  const [feedback, setFeedback] = useState(null);

  const quickPresets = [
    { label: '+ Emergency Desk', email: 'emergency.desk@medanta.org' },
    { label: '+ Security Control', email: 'security.desk@medanta.org' },
    { label: '+ Ambulance Desk', email: 'ambulance.dispatch@medanta.org' },
    { label: '+ Operations Lead', email: 'ops.lead@medanta.org' },
    { label: '+ My Email', email: 'bellwetherinbox01@gmail.com' },
  ];

  useEffect(() => {
    if (!alertData) return;
    setSubject(alertData.subject || '');
    setToInput(prev => (alertData.defaultTo !== undefined ? String(alertData.defaultTo || '') : prev));
    setNote('');
    setSending(false);
    setFeedback(null);
  }, [alertData]);

  useEffect(() => {
    if (!alertData) return;
    const onKey = (e) => { if (e.key === 'Escape' && !sending) onClose(); };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [alertData, sending, onClose]);

  if (!alertData) return null;

  const successLabel = alertData.successLabel || alertData.success_label || 'Email';

  const addPresetEmail = (email) => {
    const existing = toInput.split(',').map(x => x.trim()).filter(Boolean);
    if (!existing.includes(email)) {
      existing.push(email);
      setToInput(existing.join(', '));
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    const recipients = toInput.split(',').map(x => x.trim()).filter(x => x && x.includes('@'));
    if (recipients.length === 0) {
      setFeedback({ type: 'error', message: 'Please enter at least one valid recipient email address.' });
      return;
    }
    setSending(true);
    setFeedback(null);
    const endpoint = alertData.endpoint || '/ambulances/dispatch-email';
    const reqBody = endpoint === '/alerts/dispatch-email'
      ? {
        alert_id: alertData.alert_id || alertData.id || '',
        alert_type: alertData.alert_type || 'zone_violation',
        to: recipients,
        subject: subject.trim(),
        note: note.trim(),
        metadata: alertData.metadata || {},
      }
      : {
        ref_id: alertData.ref_id || '',
        to: recipients,
        subject: subject.trim(),
        title: alertData.title,
        summary: alertData.summary,
        status: alertData.status,
        metadata: alertData.metadata || {},
        note: note.trim(),
        ...(endpoint === '/overcrowding/dispatch-email'
          ? {
            event_id: alertData.event_id || alertData.ref_id || '',
            stream: alertData.stream || '',
          }
          : {
            plate: alertData.plate || '',
            entry_sighting_id: alertData.entry_sighting_id || null,
            exit_sighting_id: alertData.exit_sighting_id || null,
          }),
      };
    try {
      const res = await api(endpoint, reqBody);
      if (!res || res.error || !res.success) {
        throw new Error(res?.error || res?.detail || 'Failed to dispatch alert email.');
      }
      setFeedback({
        type: 'success',
        message: `${successLabel} dispatched to ${recipients.length} recipient(s)!`,
        messageId: res.message_id || ''
      });
      if (onDispatched) onDispatched(res);
    } catch (err) {
      setFeedback({
        type: 'error',
        message: err.message || 'Network error while reaching Email Dispatch service.'
      });
    } finally {
      setSending(false);
    }
  };

  const hasPlateImg = Boolean(alertData.plate_url);
  const hasPhotoImg = Boolean(alertData.photo_url);

  return (
    <div
      style={{
        position: 'fixed', inset: 0, backgroundColor: 'rgba(15, 23, 42, 0.75)',
        backdropFilter: 'blur(4px)', display: 'flex', alignItems: 'center',
        justifyContent: 'center', zIndex: 99999, padding: 16
      }}
      onClick={() => !sending && onClose()}
    >
      <div
        style={{
          backgroundColor: '#ffffff', borderRadius: 14, width: '100%', maxWidth: 680,
          maxHeight: '90vh', overflowY: 'auto', boxShadow: '0 25px 50px -12px rgba(0,0,0,0.25)',
          border: '1px solid #e2e8f0', display: 'flex', flexDirection: 'column'
        }}
        onClick={e => e.stopPropagation()}
      >
        {/* Header */}
        <div style={{
          padding: '16px 20px', borderBottom: '1px solid #f1f5f9', display: 'flex',
          alignItems: 'center', justifyContent: 'space-between', backgroundColor: '#f8fafc',
          borderTopLeftRadius: 14, borderTopRightRadius: 14
        }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <span style={{ fontSize: 20 }}>✉️</span>
            <div>
              <div style={{ fontSize: 15, fontWeight: 800, color: '#0f172a' }}>
                {alertData.modalTitle || 'Dispatch Ambulance Alert Email'}
              </div>
              <div style={{ fontSize: 11, color: '#64748b' }}>
                {alertData.modalSubtitle || 'Sends formal advisory via AWS SES (Port 31040) with vehicle & plate capture'}
              </div>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            disabled={sending}
            style={{ border: 'none', background: 'transparent', fontSize: 18, cursor: 'pointer', color: '#94a3b8', padding: '4px 8px', borderRadius: 6 }}
          >
            ✕
          </button>
        </div>

        {/* Form Body */}
        <form onSubmit={handleSubmit} style={{ padding: 20, display: 'flex', flexDirection: 'column', gap: 16 }}>
          {feedback && (
            <div style={{
              padding: '12px 16px', borderRadius: 8,
              backgroundColor: feedback.type === 'success' ? '#f0fdf4' : '#fef2f2',
              border: `1px solid ${feedback.type === 'success' ? '#bbf7d0' : '#fecaca'}`,
              color: feedback.type === 'success' ? '#166534' : '#991b1b',
              fontSize: 13, display: 'flex', flexDirection: 'column', gap: 4
            }}>
              <div style={{ fontWeight: 700, display: 'flex', alignItems: 'center', gap: 6 }}>
                <span>{feedback.type === 'success' ? '✓' : '⚠️'}</span>
                <span>{feedback.message}</span>
              </div>
              {feedback.messageId && (
                <div style={{ fontSize: 11, fontFamily: 'monospace', color: '#15803d' }}>
                  SES Message ID: {feedback.messageId}
                </div>
              )}
            </div>
          )}

          {/* Recipients */}
          <div>
            <label style={{ display: 'block', fontSize: 12, fontWeight: 700, color: '#334155', marginBottom: 6 }}>
              Send To (Email Address or comma-separated list) *
            </label>
            <input
              type="text"
              required
              placeholder="e.g. emergency.desk@medanta.org, security.desk@medanta.org"
              value={toInput}
              onChange={e => setToInput(e.target.value)}
              disabled={sending}
              style={{ width: '100%', padding: '9px 12px', borderRadius: 8, border: '1px solid #cbd5e1', fontSize: 13, outline: 'none', boxSizing: 'border-box' }}
            />
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap', marginTop: 6 }}>
              <span style={{ fontSize: 11, color: '#64748b', fontWeight: 600 }}>Quick add:</span>
              {quickPresets.map(p => (
                <button
                  key={p.email}
                  type="button"
                  onClick={() => addPresetEmail(p.email)}
                  disabled={sending}
                  style={{
                    border: '1px solid #e2e8f0', backgroundColor: '#f8fafc', color: '#475569',
                    fontSize: 11, fontWeight: 600, padding: '2px 8px', borderRadius: 9999, cursor: 'pointer'
                  }}
                >
                  {p.label}
                </button>
              ))}
            </div>
          </div>

          {/* Subject */}
          <div>
            <label style={{ display: 'block', fontSize: 12, fontWeight: 700, color: '#334155', marginBottom: 6 }}>
              Subject Line *
            </label>
            <input
              type="text"
              required
              value={subject}
              onChange={e => setSubject(e.target.value)}
              disabled={sending}
              style={{ width: '100%', padding: '9px 12px', borderRadius: 8, border: '1px solid #cbd5e1', fontSize: 13, outline: 'none', boxSizing: 'border-box' }}
            />
          </div>

          {/* Attached Visual Evidence */}
          {(hasPlateImg || hasPhotoImg) && (
            <div style={{ backgroundColor: '#f8fafc', border: '1px solid #e2e8f0', borderRadius: 10, padding: '12px 14px' }}>
              <div style={{ fontSize: 11, fontWeight: 800, color: '#475569', textTransform: 'uppercase', marginBottom: 8, letterSpacing: 0.4 }}>
                📷 Attached Visual Evidence
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: (hasPlateImg && hasPhotoImg) ? '1fr 1fr' : '1fr', gap: 12 }}>
                {hasPlateImg && (
                  <div style={{ textAlign: 'center', backgroundColor: '#fff', padding: 8, borderRadius: 8, border: '1px solid #e2e8f0' }}>
                    <div style={{ fontSize: 10, fontWeight: 700, color: '#64748b', marginBottom: 6 }}>🪪 LICENSE PLATE CROP</div>
                    <img
                      src={`${API}${alertData.plate_url}`}
                      alt="License Plate Crop"
                      style={{ height: 100, maxWidth: '100%', objectFit: 'contain', borderRadius: 6, border: '1px solid #cbd5e1', display: 'inline-block' }}
                    />
                  </div>
                )}
                {hasPhotoImg && (
                  <div style={{ textAlign: 'center', backgroundColor: '#fff', padding: 8, borderRadius: 8, border: '1px solid #e2e8f0' }}>
                    <div style={{ fontSize: 10, fontWeight: 700, color: '#64748b', marginBottom: 6 }}>{alertData.photoLabel || alertData.photo_label || '🚑 AMBULANCE SNAPSHOT'}</div>
                    <img
                      src={`${API}${alertData.photo_url}`}
                      alt="Alert Snapshot"
                      style={{ height: hasPlateImg ? 110 : 180, maxWidth: '100%', objectFit: 'contain', borderRadius: 6, border: '1px solid #cbd5e1', display: 'inline-block' }}
                    />
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Metadata Summary */}
          {alertData.metadata && Object.keys(alertData.metadata).length > 0 && (
            <div style={{ backgroundColor: '#f8fafc', border: '1px solid #e2e8f0', borderRadius: 8, padding: '10px 14px' }}>
              <div style={{ fontSize: 11, fontWeight: 800, color: '#475569', textTransform: 'uppercase', marginBottom: 6 }}>
                {alertData.metaTitle || alertData.meta_heading || '📋 Ambulance Movement Metadata'}
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))', gap: 8 }}>
                {Object.entries(alertData.metadata).map(([k, v]) => (
                  <div key={k} style={{ fontSize: 11 }}>
                    <span style={{ color: '#64748b', fontWeight: 600 }}>{k}: </span>
                    <span style={{ color: '#0f172a', fontWeight: 700 }}>{String(v)}</span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Dispatcher Note */}
          <div>
            <label style={{ display: 'block', fontSize: 12, fontWeight: 700, color: '#334155', marginBottom: 6 }}>
              Dispatcher Note / Instructions (Optional)
            </label>
            <textarea
              rows={2}
              placeholder={alertData.notePlaceholder || alertData.note_placeholder || 'e.g. Ambulance arrived at Main Gate; please clear Emergency Bay & notify ER triage desk.'}
              value={note}
              onChange={e => setNote(e.target.value)}
              disabled={sending}
              style={{ width: '100%', padding: '8px 12px', borderRadius: 8, border: '1px solid #cbd5e1', fontSize: 12, outline: 'none', boxSizing: 'border-box', resize: 'none' }}
            />
          </div>

          {/* Actions */}
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'flex-end', gap: 10, borderTop: '1px solid #f1f5f9', paddingTop: 16, marginTop: 4 }}>
            <button
              type="button"
              onClick={onClose}
              disabled={sending}
              style={{ padding: '8px 16px', borderRadius: 8, border: '1px solid #cbd5e1', backgroundColor: '#fff', color: '#475569', fontSize: 12, fontWeight: 700, cursor: 'pointer' }}
            >
              {feedback?.type === 'success' ? 'Close' : 'Cancel'}
            </button>
            <button
              type="submit"
              disabled={sending}
              style={{
                padding: '8px 20px', borderRadius: 8, border: 'none',
                backgroundColor: sending ? '#94a3b8' : '#0284c7', color: '#fff',
                fontSize: 12, fontWeight: 700, cursor: sending ? 'not-allowed' : 'pointer'
              }}
            >
              {sending ? 'Dispatching…' : '✉️ Dispatch Email'}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}

/* ── Bottom Full-Width Ambulance List & Dispatch Card ──────── */

function AmbulanceRegistryCard({ data, rangeHours, setRangeHours, onRefresh, onOpenSightingPhoto, onOpenDispatch, loading = false }) {
  const [statusFilter, setStatusFilter] = useState('all'); // 'all' | 'on_site' | 'exited'
  const [searchText, setSearchText] = useState('');
  const [pageSize, setPageSize] = useState(25);
  const [currentPage, setCurrentPage] = useState(1);

  const rows = data?.ambulances || [];
  const summary = data?.summary || { total: 0, on_site: 0, exited: 0, plated: 0, unplated: 0, dispatched: 0 };

  const filtered = useMemo(() => {
    const q = searchText.trim().toUpperCase();
    const qConf = normConfusablePlate(q);
    return rows.filter(a => {
      if (statusFilter !== 'all' && a.status !== statusFilter) return false;
      if (q) {
        const plate = (a.plate || 'PLATE NOT READ').toUpperCase();
        const cams = (a.cameras || []).map(c => (c.name || c.stream || '').toUpperCase()).join(' ');
        const hitPlate = plate.includes(q) || (qConf && normConfusablePlate(plate).includes(qConf));
        if (!hitPlate && !cams.includes(q)) return false;
      }
      return true;
    });
  }, [rows, statusFilter, searchText]);

  useEffect(() => {
    setCurrentPage(1);
  }, [statusFilter, searchText, rangeHours, pageSize]);

  const ambSafePage = Math.min(currentPage, Math.max(1, Math.ceil(filtered.length / pageSize)));
  const paginatedAmbulances = useMemo(() => {
    const start = (ambSafePage - 1) * pageSize;
    return filtered.slice(start, start + pageSize);
  }, [filtered, ambSafePage, pageSize]);

  const buildDispatchPayload = (amb) => {
    const isOnSite = amb.status === 'on_site';
    const plateDisp = amb.plate || 'Unplated Ambulance';
    const entryCam = amb.entry?.device || amb.cameras?.[0]?.name || 'Gate Camera';
    const entryTimeStr = amb.entry?.at ? tsDate(amb.entry.at) : (amb.first_at ? tsDate(amb.first_at) : '—');
    const exitTimeStr = isOnSite
      ? 'Still On Premises (Has not exited yet)'
      : (amb.exit_confirmed ? `${tsDate(amb.exit?.at || amb.last_at)} (${amb.exit?.device || 'Exit Gate'})` : `${tsDate(amb.exit?.at || amb.last_at)} (Inferred Exit — No Exit Read)`);
    const dwellStr = amb.source === 'journey' ? dwell(amb.dwell_ms) : (amb.entry ? 'Gate Entry Event' : 'Gate Exit Event');
    const confStr = amb.confidence ? `${Math.round(amb.confidence * 100)}% (${amb.reads || 1} read${(amb.reads || 1) !== 1 ? 's' : ''})` : `${amb.reads || 1} detection`;

    return {
      ref_id: amb.id,
      plate: amb.plate || '',
      status: amb.status,
      entry_sighting_id: amb.entry_sighting_id || null,
      exit_sighting_id: amb.exit_sighting_id || null,
      photo_url: amb.photo_url || null,
      plate_url: amb.plate_url || null,
      subject: `🚑 Medanta Ambulance Alert: ${plateDisp} — ${isOnSite ? 'On Premises' : 'Exited'} (${entryCam})`,
      title: `Emergency Vehicle Tracking — Ambulance ${isOnSite ? 'Arrival / On Premises' : 'Departure Advisory'}`,
      summary: isOnSite
        ? `Ambulance ${plateDisp} entered hospital premises via ${entryCam} at ${entryTimeStr} and is currently on site.`
        : `Ambulance ${plateDisp} completed gate movement and departed at ${amb.exit?.at ? tsDate(amb.exit.at) : tsDate(amb.last_at)}.`,
      metadata: {
        'Vehicle Type': 'Ambulance',
        'License Plate': amb.plate || 'Plate Not Read',
        'Current Status': isOnSite ? 'On Premises' : 'Exited',
        'Arrival / Entry': `${entryTimeStr} (${entryCam})`,
        'Exit / Last Seen': exitTimeStr,
        'Dwell Duration': dwellStr,
        'Detection Confidence': confStr
      }
    };
  };

  return (
    <div id="ambulance-registry-section" className="card" style={{ marginTop: 16 }}>
      {/* Header */}
      <div className="head" style={{ flexWrap: 'wrap', gap: 12, padding: '14px 18px', background: 'linear-gradient(90deg, #fff5f5 0%, #ffffff 60%)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
          <div style={{
            width: 36, height: 36, borderRadius: 10, background: '#fee2e2', border: '1px solid #fecaca',
            display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: 18
          }}>
            🚑
          </div>
          <div>
            <h3 style={{ margin: 0, fontSize: 16, color: '#7f1d1d', display: 'flex', alignItems: 'center', gap: 8 }}>
              Ambulance Registry &amp; Email Dispatch
            </h3>
            <small style={{ color: '#64748b' }}>
              All detected ambulances (plated journeys &amp; gate detections) with instant AWS SES dispatch alerts
            </small>
          </div>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <LoadingPill show={loading} text="Loading…" />
          <span className="badge" style={{ background: '#fee2e2', color: '#b91c1c', border: '1px solid #fca5a5', fontSize: 10, fontWeight: 800 }}>
            ● {summary.on_site} On Premises
          </span>
          <span className="badge" style={{ background: '#dcfce7', color: '#15803d', border: '1px solid #86efac', fontSize: 10, fontWeight: 800 }}>
            ✓ {summary.exited} Exited
          </span>
          <span className="badge" style={{ background: '#f1f5f9', color: '#334155', fontSize: 10, fontWeight: 700 }}>
            Total: {summary.total}
          </span>
          {summary.dispatched > 0 && (
            <span className="badge" style={{ background: '#e0f2fe', color: '#0369a1', fontSize: 10, fontWeight: 700 }}>
              ✉ {summary.dispatched} Dispatched
            </span>
          )}
        </div>
      </div>

      {/* Filter Bar */}
      <div style={{
        display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10,
        padding: '10px 18px', background: '#fafbfc', borderBottom: '1px solid #eef2f7', flexWrap: 'wrap'
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <div style={{ display: 'flex', gap: 4 }}>
            {[
              { k: '1', label: '1h' },
              { k: 'today', label: 'Today' },
              { k: '24', label: '24h' },
              { k: '168', label: '7 Days' },
              { k: '720', label: '30 Days' },
            ].map(r => (
              <button
                key={r.k}
                type="button"
                className={`vc-range-btn ${String(rangeHours) === r.k ? 'active' : ''}`}
                onClick={() => setRangeHours(r.k)}
              >
                {r.label}
              </button>
            ))}
          </div>

          <select
            value={statusFilter}
            onChange={e => setStatusFilter(e.target.value)}
            style={{ padding: '4px 8px', border: '1px solid #dfe6f0', borderRadius: 6, fontSize: 11, fontWeight: 700, background: '#fff' }}
          >
            <option value="all">All Statuses ({rows.length})</option>
            <option value="on_site">🔴 On Premises ({summary.on_site})</option>
            <option value="exited">🟢 Exited ({summary.exited})</option>
          </select>

          <input
            placeholder="🔍 Search plate or camera…"
            value={searchText}
            onChange={e => setSearchText(e.target.value)}
            style={{ padding: '5px 10px', border: '1px solid #dfe6f0', borderRadius: 6, fontSize: 11, fontWeight: 600, width: 190, background: '#fff' }}
          />
        </div>

        <button type="button" className="btn sm" onClick={onRefresh} disabled={loading} style={{ fontSize: 11, display: 'inline-flex', alignItems: 'center', gap: 5 }}>
          {loading ? <span className="spin-ring" /> : <span>🔄</span>}
          <span>{loading ? 'Refreshing…' : 'Refresh'}</span>
        </button>
      </div>

      {/* Table */}
      <div className="loading-wrap">
        <LoadingOverlay show={loading} text="Loading ambulances…" />
        <div style={{ overflowX: 'auto', maxHeight: 420, overflowY: 'auto' }}>
          <table className="tbl">
            <thead style={{ position: 'sticky', top: 0, background: '#fff', zIndex: 2 }}>
              <tr>
                <th>Ambulance / Plate</th>
                <th>Entry / Arrival Gate</th>
                <th>Exit / Current Status</th>
                <th>Dwell / Flow</th>
                <th>Reads &amp; Dispatch History</th>
                <th style={{ textAlign: 'right' }}>Actions</th>
              </tr>
            </thead>
            <tbody>
              {paginatedAmbulances.map(amb => {
                const isOnSite = amb.status === 'on_site';
                const plateStr = amb.plate || 'PLATE NOT READ';
                return (
                  <tr key={amb.id}>
                    <td>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                        <div
                          className={amb.photo_url ? 'clickable-thumb' : undefined}
                          onClick={() => amb.photo_url && onOpenSightingPhoto({
                            photo_url: amb.photo_url,
                            plate_url: amb.plate_url || null,
                            plate: plateStr,
                            vehicle_type: 'ambulance',
                            stream: amb.entry?.stream || amb.exit?.stream || amb.cameras?.[0]?.stream || 'ambulance',
                            ts: amb.last_at || amb.first_at,
                            confidence: amb.confidence
                          })}
                          style={{
                            width: 44, height: 36, borderRadius: 7, overflow: 'hidden',
                            border: isOnSite ? '1.5px solid #ef4444' : '1.5px solid #cbd5e1',
                            background: '#fff5f5', flexShrink: 0, display: 'flex',
                            alignItems: 'center', justifyContent: 'center'
                          }}
                          title={amb.photo_url ? 'Click to view ambulance capture' : 'No snapshot'}
                        >
                          {amb.photo_url ? (
                            <img loading="lazy" src={`${API}${amb.photo_url}`} alt={plateStr} style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
                          ) : (
                            <span style={{ fontSize: 17 }}>🚑</span>
                          )}
                        </div>
                        <div>
                          <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                            {amb.plate ? (
                              <span style={{ fontFamily: 'var(--font-mono, monospace)', fontWeight: 800, fontSize: 12, color: '#0f172a', background: '#f1f5f9', padding: '2px 7px', borderRadius: 5, border: '1px solid #cbd5e1' }}>
                                {amb.plate}
                              </span>
                            ) : (
                              <span style={{ fontSize: 10, fontWeight: 800, color: '#9a3412', background: '#ffedd5', padding: '2px 7px', borderRadius: 5, border: '1px solid #fdba74' }}>
                                PLATE NOT READ
                              </span>
                            )}
                            <span style={{
                              fontSize: 9, fontWeight: 800, padding: '2px 6px', borderRadius: 4,
                              background: isOnSite ? '#fee2e2' : '#dcfce7',
                              color: isOnSite ? '#dc2626' : '#15803d',
                              border: `1px solid ${isOnSite ? '#fca5a5' : '#86efac'}`
                            }}>
                              {isOnSite ? '● ON PREMISES' : '✓ EXITED'}
                            </span>
                          </div>
                          <div style={{ fontSize: 10, color: '#64748b', marginTop: 2 }}>
                            {(amb.cameras || []).map(c => c.name || c.stream).join(' → ') || 'Gate Detection'}
                          </div>
                        </div>
                      </div>
                    </td>

                    <td style={{ whiteSpace: 'nowrap' }}>
                      {amb.entry ? (
                        <div>
                          <div style={{ fontSize: 11, fontWeight: 700, color: '#166534' }}>{tsDate(amb.entry.at)}</div>
                          <div style={{ fontSize: 10, color: '#64748b' }}>{amb.entry.device || amb.entry.stream}</div>
                        </div>
                      ) : (
                        <span className="muted" style={{ fontSize: 10 }}>Detected at Exit only</span>
                      )}
                    </td>

                    <td style={{ whiteSpace: 'nowrap' }}>
                      {isOnSite ? (
                        <div>
                          <span style={{ fontSize: 11, fontWeight: 800, color: '#ea580c', background: '#fff7ed', padding: '2px 8px', borderRadius: 5, border: '1px solid #fed7aa' }}>
                            🔴 Still On Premises
                          </span>
                          <div style={{ fontSize: 10, color: '#94a3b8', marginTop: 2 }}>Has not exited gate yet</div>
                        </div>
                      ) : (
                        <div>
                          <div style={{ fontSize: 11, fontWeight: 700, color: '#1d4ed8' }}>{tsDate(amb.exit?.at || amb.last_at)}</div>
                          <div style={{ fontSize: 10, color: '#64748b' }}>
                            {amb.exit_confirmed ? (amb.exit?.device || 'Exit Gate') : 'Inferred Exit (No Exit Read)'}
                          </div>
                        </div>
                      )}
                    </td>

                    <td style={{ whiteSpace: 'nowrap' }}>
                      {amb.source === 'journey' ? (
                        <span style={{ padding: '3px 8px', borderRadius: 6, background: '#f1f5f9', color: '#0f172a', fontWeight: 800, fontSize: 11 }}>
                          {dwell(amb.dwell_ms)}
                        </span>
                      ) : (
                        <span style={{ padding: '3px 8px', borderRadius: 6, background: '#fff7ed', color: '#9a3412', fontWeight: 700, fontSize: 10 }}>
                          {amb.direction === 'incoming' ? 'Gate Entry' : 'Gate Exit'}
                        </span>
                      )}
                    </td>

                    <td>
                      <div style={{ fontSize: 11, fontWeight: 700, color: '#334155' }}>
                        {amb.reads || 1} read{(amb.reads || 1) !== 1 ? 's' : ''}
                        {amb.confidence > 0 && ` • ${Math.round(amb.confidence * 100)}%`}
                      </div>
                      {amb.last_dispatch ? (
                        <div
                          style={{
                            display: 'inline-flex', alignItems: 'center', gap: 4, marginTop: 3,
                            padding: '1px 6px', borderRadius: 4, background: '#dcfce7', color: '#166534',
                            border: '1px solid #86efac', fontSize: 9, fontWeight: 800
                          }}
                          title={`Last emailed to ${amb.last_dispatch.recipients} at ${tsDate(amb.last_dispatch.ts)}`}
                        >
                          ✓ Emailed • {ts(amb.last_dispatch.ts)}
                        </div>
                      ) : (
                        <div style={{ fontSize: 10, color: '#94a3b8', marginTop: 2 }}>No alert email sent yet</div>
                      )}
                    </td>

                    <td style={{ textAlign: 'right', whiteSpace: 'nowrap' }}>
                      <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                        {amb.photo_url && (
                          <button
                            type="button"
                            className="btn sm"
                            onClick={() => onOpenSightingPhoto({
                              photo_url: amb.photo_url,
                              plate_url: amb.plate_url || null,
                              plate: plateStr,
                              vehicle_type: 'ambulance',
                              stream: amb.entry?.stream || amb.exit?.stream || amb.cameras?.[0]?.stream || 'ambulance',
                              ts: amb.last_at || amb.first_at,
                              confidence: amb.confidence
                            })}
                            style={{ fontSize: 11, padding: '4px 9px' }}
                            title="Inspect captured ambulance snapshot"
                          >
                            📷 Photo
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => onOpenDispatch(buildDispatchPayload(amb))}
                          style={{
                            padding: '4px 11px', borderRadius: 6, backgroundColor: '#fff7ed',
                            border: '1px solid #fdba74', fontSize: 11, cursor: 'pointer',
                            color: '#c2410c', fontWeight: 800, display: 'inline-flex',
                            alignItems: 'center', gap: 4
                          }}
                          title="Dispatch AWS SES email alert for this ambulance"
                        >
                          ✉ Dispatch Email
                        </button>
                      </div>
                    </td>
                  </tr>
                );
              })}
              {filtered.length === 0 && (
                <tr>
                  <td colSpan={6} className="empty">
                    No ambulances detected in this selected time window.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
        <TablePaginator
          page={ambSafePage}
          pageSize={pageSize}
          totalItems={filtered.length}
          onPageChange={setCurrentPage}
          onPageSizeChange={sz => { setCurrentPage(1); setPageSize(sz); }}
          itemLabel="ambulances"
          extraInfo={filtered.length !== rows.length ? `(filtered from ${rows.length} total)` : null}
        />
      </div>
    </div>
  );
}

/* ── Journey Rules Panel ──────────────────────────────────── */

function RulesPanel({ rules, onUpdate }) {
  const [visitGap, setVisitGap] = useState(rules?.visit_gap_min ?? 30);
  const [exitGrace, setExitGrace] = useState(rules?.exit_grace_min ?? 45);
  const [correlateWindow, setCorrelateWindow] = useState(rules?.correlate_window_s ?? 300);
  const [gateDedupS, setGateDedupS] = useState(rules?.gate_dedup_s ?? 15);
  const [crowdMaxVehicles, setCrowdMaxVehicles] = useState(rules?.crowd_max_vehicles ?? 5);
  const [crowdMinSeconds, setCrowdMinSeconds] = useState(rules?.crowd_min_seconds ?? 0);
  const [correlatePassages, setCorrelatePassages] = useState(rules?.correlate_passages ?? true);
  const [standingMin, setStandingMin] = useState(rules?.standing_limit_min ?? 10);
  const [longStayMin, setLongStayMin] = useState(rules?.long_stay_campus_min ?? 2880);
  const [speedLimitKmh, setSpeedLimitKmh] = useState(rules?.speed_limit_kmh ?? 20);
  const [speedBufferKmh, setSpeedBufferKmh] = useState(rules?.speed_buffer_kmh ?? 2);
  const [alertEmailEnabled, setAlertEmailEnabled] = useState(rules?.alert_email_enabled ?? false);
  const [alertEmailTo, setAlertEmailTo] = useState(rules?.alert_email_to ?? '');
  const [alertCooldownMin, setAlertCooldownMin] = useState(rules?.alert_email_cooldown_min ?? 30);
  const [savedMsg, setSavedMsg] = useState('');
  const [ruleErr, setRuleErr] = useState('');
  const [busy, setBusy] = useState(false);
  const lastRulesJsonRef = useRef('');

  useEffect(() => {
    if (!rules) return;
    const snap = JSON.stringify(rules);
    if (snap === lastRulesJsonRef.current) return;
    lastRulesJsonRef.current = snap;
    setVisitGap(rules.visit_gap_min);
    setExitGrace(rules.exit_grace_min);
    setCorrelateWindow(rules.correlate_window_s);
    setGateDedupS(rules.gate_dedup_s ?? 15);
    setCrowdMaxVehicles(rules.crowd_max_vehicles ?? 5);
    setCrowdMinSeconds(rules.crowd_min_seconds ?? 0);
    setCorrelatePassages(rules.correlate_passages);
    if (rules.standing_limit_min != null) setStandingMin(rules.standing_limit_min);
    if (rules.long_stay_campus_min != null) setLongStayMin(rules.long_stay_campus_min);
    if (rules.speed_limit_kmh != null) setSpeedLimitKmh(rules.speed_limit_kmh);
    if (rules.speed_buffer_kmh != null) setSpeedBufferKmh(rules.speed_buffer_kmh);
    setAlertEmailEnabled(Boolean(rules.alert_email_enabled));
    setAlertEmailTo(rules.alert_email_to || '');
    if (rules.alert_email_cooldown_min != null) setAlertCooldownMin(rules.alert_email_cooldown_min);
  }, [rules]);

  const save = async () => {
    setBusy(true);
    setSavedMsg('');
    setRuleErr('');
    try {
      const updated = await api('/rules', {
        visit_gap_min: visitGap,
        exit_grace_min: exitGrace,
        correlate_window_s: correlateWindow,
        gate_dedup_s: gateDedupS,
        crowd_max_vehicles: Math.min(100, Math.max(1, Number(crowdMaxVehicles) || 1)),
        crowd_min_seconds: Math.min(3600, Math.max(0, Number(crowdMinSeconds) || 0)),
        correlate_passages: correlatePassages,
        standing_limit_min: Math.max(1, Number(standingMin) || 10),
        long_stay_campus_min: Math.max(5, Number(longStayMin) || 2880),
        speed_limit_kmh: Math.max(5, Number(speedLimitKmh) || 20),
        speed_buffer_kmh: Math.max(0, Number(speedBufferKmh) || 0),
        alert_email_enabled: alertEmailEnabled,
        alert_email_to: alertEmailTo,
        alert_email_cooldown_min: Math.max(1, Number(alertCooldownMin) || 30),
      });
      if (updated?.error) throw new Error(updated.error);
      setSavedMsg('Saved ✓');
      setTimeout(() => setSavedMsg(''), 3000);
      onUpdate(updated);
    } catch (err) {
      setRuleErr(err?.message || 'Failed to update rules');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div>
      <div className="field" style={{ marginBottom: 14 }}>
        <span>Visit Gap (minutes)</span>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <input type="range" min={0} max={120} value={visitGap} onChange={e => setVisitGap(Number(e.target.value))} style={{ flex: 1 }} />
          <b style={{ fontSize: 12, minWidth: 30 }}>{visitGap === 0 ? 'Off' : `${visitGap}m`}</b>
        </div>
        <small style={{ color: '#8ca0bc', fontSize: 10 }}>
          {visitGap === 0 ? 'Off: keep 1 visit across all cameras until Exit Gate' : 'Minutes of silence before a new visit starts for the same plate'}
        </small>
      </div>
      <div className="field" style={{ marginBottom: 14 }}>
        <span>Exit Grace (minutes)</span>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <input type="range" min={0} max={120} value={exitGrace} onChange={e => setExitGrace(Number(e.target.value))} style={{ flex: 1 }} />
          <b style={{ fontSize: 12, minWidth: 30 }}>{exitGrace === 0 ? 'Off' : `${exitGrace}m`}</b>
        </div>
        <small style={{ color: '#8ca0bc', fontSize: 10 }}>
          {exitGrace === 0 ? 'Off: stay On Site until actually seen at an Exit Gate' : 'Minutes after last sighting to consider vehicle exited'}
        </small>
      </div>
      <div className="field" style={{ marginBottom: 14 }}>
        <span>Correlate Window (seconds)</span>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <input type="range" min={30} max={3600} step={30} value={correlateWindow} onChange={e => setCorrelateWindow(Number(e.target.value))} style={{ flex: 1 }} />
          <b style={{ fontSize: 12, minWidth: 40 }}>{correlateWindow}s</b>
        </div>
      </div>
      <div className="field" style={{ marginBottom: 14 }}>
        <span>Multi-Camera Gate Dedup Window (seconds)</span>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <input type="range" min={0} max={120} step={1} value={gateDedupS} onChange={e => setGateDedupS(Number(e.target.value))} style={{ flex: 1 }} />
          <b style={{ fontSize: 12, minWidth: 36 }}>{gateDedupS}s</b>
        </div>
        <small style={{ color: '#8ca0bc', fontSize: 10 }}>
          Merges overlapping Entry/Exit cameras watching one physical gate (0s = exact plate only)
        </small>
      </div>
      <label className="check">
        <input type="checkbox" checked={correlatePassages} onChange={e => setCorrelatePassages(e.target.checked)} />
        Correlate Passages
      </label>

      {/* Dynamic Long-Stay, Standing & Speed Defaults */}
      <div style={{ borderTop: '1px solid #eef2f7', marginTop: 8, paddingTop: 12, display: 'grid', gap: 10 }}>
        <div style={{ fontSize: 10, fontWeight: 800, color: '#334155', textTransform: 'uppercase', letterSpacing: 0.4 }}>
          Dynamic Alert Thresholds (Global Defaults)
        </div>
        <div className="field">
          <span>Standing in Frame Limit (mins)</span>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
            <input type="number" min={1} max={43200} value={standingMin} onChange={e => setStandingMin(e.target.value)} style={{ width: 84, padding: '5px 8px' }} />
            {[5, 10, 15, 30].map(m => (
              <button key={m} type="button" className={`vc-range-btn ${Number(standingMin) === m ? 'active' : ''}`} onClick={() => setStandingMin(m)}>
                {m}m
              </button>
            ))}
          </div>
        </div>
        <div className="field">
          <span>Campus Long-Stay Default ({formatMinsLabel(longStayMin)})</span>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
            <input type="number" min={5} max={43200} value={longStayMin} onChange={e => setLongStayMin(e.target.value)} style={{ width: 84, padding: '5px 8px' }} />
            {[{ l: '1h', v: 60 }, { l: '6h', v: 360 }, { l: '24h', v: 1440 }, { l: '2d', v: 2880 }, { l: '7d', v: 10080 }].map(p => (
              <button key={p.v} type="button" className={`vc-range-btn ${Number(longStayMin) === p.v ? 'active' : ''}`} onClick={() => setLongStayMin(p.v)}>
                {p.l}
              </button>
            ))}
          </div>
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
          <div className="field">
            <span>Speed Limit (km/h)</span>
            <input type="number" min={5} max={200} step={1} value={speedLimitKmh} onChange={e => setSpeedLimitKmh(e.target.value)} style={{ padding: '5px 8px' }} />
          </div>
          <div className="field">
            <span>Speed Buffer (+km/h)</span>
            <input type="number" min={0} max={30} step={0.5} value={speedBufferKmh} onChange={e => setSpeedBufferKmh(e.target.value)} style={{ padding: '5px 8px' }} />
          </div>
        </div>
        <div style={{ background: '#fff', border: '1px solid #e2e8f0', borderRadius: 8, padding: '8px 10px', display: 'grid', gap: 6 }}>
          <div style={{ fontSize: 10, fontWeight: 800, color: '#334155', textTransform: 'uppercase', letterSpacing: 0.4 }}>
            Overcrowding Trigger Config
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
            <div className="field">
              <span>Max Vehicles (&gt; Limit)</span>
              <input
                type="number"
                min={1}
                max={100}
                step={1}
                value={crowdMaxVehicles}
                onChange={e => setCrowdMaxVehicles(e.target.value)}
                style={{ padding: '5px 8px' }}
              />
            </div>
            <div className="field">
              <span>Min Duration (secs)</span>
              <input
                type="number"
                min={0}
                max={3600}
                step={1}
                value={crowdMinSeconds}
                onChange={e => setCrowdMinSeconds(e.target.value)}
                style={{ padding: '5px 8px' }}
              />
            </div>
          </div>
        </div>
        <div style={{ background: '#fff', border: '1px solid #e2e8f0', borderRadius: 8, padding: '8px 10px' }}>
          <label className="check" style={{ paddingBottom: alertEmailEnabled ? 6 : 0 }}>
            <input type="checkbox" checked={alertEmailEnabled} onChange={e => setAlertEmailEnabled(e.target.checked)} />
            Auto-Send Email on Violations (SES)
          </label>
          {alertEmailEnabled && (
            <div style={{ display: 'grid', gap: 6 }}>
              <input
                placeholder="Recipients (comma-separated emails)"
                value={alertEmailTo}
                onChange={e => setAlertEmailTo(e.target.value)}
                style={{ padding: '5px 8px', border: '1px solid #cbd5e1', borderRadius: 6, fontSize: 11 }}
              />
              <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 10, color: '#64748b' }}>
                <span>Cooldown (mins):</span>
                <input type="number" min={1} max={1440} value={alertCooldownMin} onChange={e => setAlertCooldownMin(e.target.value)} style={{ width: 64, padding: '3px 6px', border: '1px solid #cbd5e1', borderRadius: 6 }} />
              </div>
            </div>
          )}
        </div>
      </div>

      {ruleErr && <div className="notice err" style={{ marginTop: 10, marginBottom: 0 }}>{ruleErr}</div>}
      <button type="button" className="btn primary" style={{ width: '100%', marginTop: 10 }} onClick={save} disabled={busy}>
        {busy ? 'Updating…' : (savedMsg || 'Update Rules & Dynamic Limits')}
      </button>
    </div>
  );
}

/* ── Overcrowding Snapshot Lightbox & Dashboard Card ──────── */

function buildCrowdDispatchPayload(ev) {
  const isActive = ev.status === 'active';
  const camName = ev.camera_name || ev.stream;
  const bd = ev.breakdown || {};
  const shownCount = Math.max(ev.peak_count || 0, ev.vehicle_count || 0);
  const triggeredStr = tsDate(ev.ts);
  const clearedStr = ev.resolved_ts ? tsDate(ev.resolved_ts) : (isActive ? 'Ongoing (Not cleared yet)' : 'Resolved');
  const durStr = ev.duration_sec > 0 ? `${ev.duration_sec}s` : (isActive ? 'Active' : '—');
  const breakdownStr = `Cars: ${bd.car || 0}, Bikes: ${bd.bike || 0}, Autos: ${bd.auto || 0}, Ambulances: ${bd.ambulance || 0}`;

  return {
    endpoint: '/overcrowding/dispatch-email',
    modalTitle: 'Dispatch Overcrowding Alert Email',
    modalSubtitle: 'Sends formal vehicle overcrowding advisory via AWS SES (Port 31040) with snapshot capture',
    photoLabel: '🚨 OVERCROWDING SNAPSHOT',
    metaTitle: '📋 Overcrowding Trigger Metadata',
    notePlaceholder: 'e.g. Main porch congested above limit; please dispatch traffic marshals to clear the lane.',
    successLabel: 'Overcrowding alert',
    ref_id: ev.id,
    event_id: ev.id,
    stream: ev.stream,
    status: ev.status,
    photo_url: ev.photo_url || null,
    plate_url: null,
    subject: `🚨 Medanta Overcrowding Alert: ${shownCount} Vehicles — ${camName} (Limit > ${ev.threshold})`,
    title: `Vehicle Overcrowding ${isActive ? 'Alert' : 'Cleared Summary'} — ${camName}`,
    summary: isActive
      ? `${camName} detected ${shownCount} vehicles (exceeding limit > ${ev.threshold}) starting at ${triggeredStr} and is currently overcrowded.`
      : `${camName} peaked at ${shownCount} vehicles (limit > ${ev.threshold}) at ${triggeredStr} and cleared at ${clearedStr}.`,
    metadata: {
      'Camera': `${camName} (${ev.stream})`,
      'Peak Vehicles': `${shownCount} (Limit > ${ev.threshold})`,
      'Vehicle Breakdown': breakdownStr,
      'Current Status': isActive ? 'Overcrowded (Active)' : 'Cleared (Resolved)',
      'Triggered At': triggeredStr,
      'Cleared / Status': clearedStr,
      'Duration': durStr,
    }
  };
}

function CrowdSnapshotModal({ event, onClose, onOpenDispatch }) {
  useEffect(() => {
    if (!event) return;
    const handleKey = (e) => { if (e.key === 'Escape') onClose(); };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [event, onClose]);

  if (!event) return null;
  const bd = event.breakdown || {};
  const isActive = event.status === 'active';

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal-box" style={{ width: 720, maxWidth: '94vw' }} onClick={e => e.stopPropagation()}>
        <div style={{
          display: 'flex', alignItems: 'center', justifyContent: 'space-between',
          padding: '14px 20px', borderBottom: '1px solid #eef2f7', background: '#fff5f5'
        }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <span style={{ fontSize: 20 }}>🚨</span>
            <div>
              <h3 style={{ margin: 0, fontSize: 15, fontWeight: 800, color: '#7f1d1d' }}>
                Overcrowding Snapshot — {event.camera_name || event.stream}
              </h3>
              <small style={{ color: '#64748b', fontSize: 11 }}>
                Triggered at {tsDate(event.ts)} • Limit &gt; {event.threshold} vehicles
              </small>
            </div>
          </div>
          <button className="btn sm" onClick={onClose} style={{ borderRadius: '50%', width: 32, height: 32, padding: 0 }}>✕</button>
        </div>

        <div style={{ padding: 20 }}>
          <div style={{
            background: '#0b1220', borderRadius: 12, overflow: 'hidden',
            display: 'flex', alignItems: 'center', justifyContent: 'center',
            minHeight: 260, maxHeight: 460, border: '1px solid #233146', marginBottom: 14
          }}>
            {event.photo_url ? (
              <img
                src={`${API}${event.photo_url}`}
                alt="Overcrowding snapshot"
                style={{ width: '100%', maxHeight: 460, objectFit: 'contain', display: 'block' }}
              />
            ) : (
              <span style={{ color: '#8ca0bc', fontSize: 12 }}>No snapshot captured</span>
            )}
          </div>

          <div style={{
            display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))', gap: 10,
            background: '#f8fafd', padding: 12, borderRadius: 10, border: '1px solid #e7ecf4', fontSize: 12
          }}>
            <div>
              <div style={{ fontSize: 10, color: '#64748b', fontWeight: 700 }}>VEHICLES DETECTED</div>
              <b style={{ fontSize: 16, color: '#dc2626' }}>{event.peak_count || event.vehicle_count}</b>
              <span style={{ fontSize: 10, color: '#64748b', marginLeft: 4 }}>(initial: {event.vehicle_count})</span>
            </div>
            <div>
              <div style={{ fontSize: 10, color: '#64748b', fontWeight: 700 }}>BREAKDOWN</div>
              <div style={{ fontWeight: 700, fontSize: 11, color: '#1e293b', marginTop: 2 }}>
                🚗 {bd.car || 0} &nbsp;•&nbsp; 🏍️ {bd.bike || 0} &nbsp;•&nbsp; 🛺 {bd.auto || 0} &nbsp;•&nbsp; 🚑 {bd.ambulance || 0}
              </div>
            </div>
            <div>
              <div style={{ fontSize: 10, color: '#64748b', fontWeight: 700 }}>STATUS</div>
              <span className={`badge ${isActive ? 'err' : 'on_site'}`} style={{ marginTop: 3, display: 'inline-block' }}>
                {isActive ? '● OVERCROWDED' : `✓ RESOLVED (${ts(event.resolved_ts)})`}
              </span>
            </div>
          </div>
        </div>

        <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 10, padding: '12px 20px', borderTop: '1px solid #eef2f7', background: '#fafbfc' }}>
          {onOpenDispatch && (
            <button
              type="button"
              onClick={() => {
                const payload = buildCrowdDispatchPayload(event);
                onClose();
                onOpenDispatch(payload);
              }}
              style={{
                padding: '6px 14px', borderRadius: 8, backgroundColor: '#fff7ed',
                border: '1px solid #fdba74', fontSize: 12, cursor: 'pointer',
                color: '#c2410c', fontWeight: 800, display: 'inline-flex',
                alignItems: 'center', gap: 5
              }}
            >
              ✉ Dispatch Email
            </button>
          )}
          <button className="btn primary" onClick={onClose}>Close</button>
        </div>
      </div>
    </div>
  );
}

/* ── Live Security Alert Popups, Audio Chime & Bell Drawer ──── */

let _alertAudioCtx = null;
function _getAlertAudioCtx() {
  try {
    if (!_alertAudioCtx && typeof window !== 'undefined') {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (Ctx) _alertAudioCtx = new Ctx();
    }
    if (_alertAudioCtx && _alertAudioCtx.state === 'suspended') {
      _alertAudioCtx.resume().catch(() => { });
    }
    return _alertAudioCtx;
  } catch {
    return null;
  }
}

if (typeof window !== 'undefined') {
  const _unlockAlertAudio = () => { _getAlertAudioCtx(); };
  ['click', 'keydown', 'touchstart'].forEach(ev => window.addEventListener(ev, _unlockAlertAudio, { passive: true, once: true }));
}

function playAlertChime(severity = 'high') {
  try {
    const ctx = _getAlertAudioCtx();
    if (!ctx) return;
    const now = ctx.currentTime;
    const notes = severity === 'blocked'
      ? [987.77, 1318.5, 987.77]
      : severity === 'vip'
        ? [523.25, 659.25, 783.99]
        : severity === 'critical'
          ? [880, 1174.66]
          : severity === 'emergency'
            ? [784, 1046.5]
            : [659.25, 880];
    notes.forEach((freq, idx) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(freq, now + idx * 0.13);
      gain.gain.setValueAtTime(0.001, now + idx * 0.13);
      gain.gain.exponentialRampToValueAtTime(0.09, now + idx * 0.13 + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.001, now + idx * 0.13 + 0.16);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now + idx * 0.13);
      osc.stop(now + idx * 0.13 + 0.18);
    });
  } catch { }
}

function buildViolationDispatchPayload(a, rules) {
  const det = a.details || {};
  const plateLbl = a.plate || 'UNPLATED VEHICLE';
  const vTypeLbl = String(a.vehicle_type || 'car').toUpperCase();
  if (a.alert_type === 'watchlist_blocked' || a.alert_type === 'watchlist_notify') {
    const isBlk = a.alert_type === 'watchlist_blocked';
    const person = String(det.person_name || '').trim();
    const reason = String(det.reason || '').trim();
    const scopeLbl = det.camera_scope === 'entry' ? 'Entry Gates Only' : 'All Cameras';
    return {
      endpoint: '/alerts/dispatch-email',
      alert_id: a.id,
      alert_type: a.alert_type,
      modalTitle: isBlk ? 'Dispatch Blocked Vehicle Security Alert' : 'Dispatch VIP / Priority Arrival Notification',
      modalSubtitle: isBlk
        ? 'Send banned/flagged vehicle security alert via AWS SES (Port 31040) with vehicle photo & plate crop'
        : 'Send VIP / priority arrival notification via AWS SES (Port 31040) with vehicle photo & plate crop',
      photoLabel: isBlk ? '🚫 BLOCKED VEHICLE SNAPSHOT' : '⭐ VIP ARRIVAL SNAPSHOT',
      metaTitle: isBlk ? '🚫 Blocked Vehicle Watchlist Details' : '⭐ VIP / Priority Watchlist Details',
      defaultTo: det.email_to || rules?.alert_email_to || '',
      subject: isBlk
        ? `🚫 Medanta Security Alert — Blocked Vehicle ${plateLbl} Detected (${a.camera_name})`
        : `⭐ Medanta VIP / Priority Arrival — ${plateLbl}${person ? ` (${person})` : ''} at ${a.camera_name}`,
      photo_url: a.photo_url,
      plate_url: a.plate_url,
      metadata: {
        'Category': isBlk ? 'Blocked / Banned Vehicle' : 'VIP / Priority Notify',
        'License Plate': plateLbl,
        'Person / Label': person || '—',
        'Reason / Note': reason || '—',
        'Camera': a.camera_name,
        'Vehicle Type': vTypeLbl,
        'Trigger Scope': scopeLbl,
        'Detected (IST)': tsDate(a.triggered_at),
      },
    };
  }
  if (a.alert_type === 'zone_violation') {
    const zName = det.zone_name || 'Reserved Zone';
    const allowedStr = (det.allowed_types || []).map(x => String(x).toUpperCase()).join(', ') || 'AUTHORIZED ONLY';
    return {
      endpoint: '/alerts/dispatch-email',
      alert_id: a.id,
      alert_type: 'zone_violation',
      modalTitle: 'Dispatch Reserved Zone Violation Email',
      modalSubtitle: 'Send unauthorized parking advisory via AWS SES (Port 31040) with vehicle photo & plate crop',
      photoLabel: '🚗 VEHICLE SNAPSHOT',
      metaTitle: '🚧 Reserved Zone Violation Details',
      defaultTo: det.email_to || rules?.alert_email_to || '',
      subject: `Medanta Zone Alert — ${vTypeLbl} parked in ${zName} (${allowedStr} Only)`,
      photo_url: a.photo_url,
      plate_url: a.plate_url,
      metadata: {
        'Zone Name': zName,
        'Allowed Vehicle(s)': `${allowedStr} ONLY`,
        'Parked Vehicle': vTypeLbl,
        'License Plate': plateLbl,
        'Camera': a.camera_name,
        'Parked Time': formatDurationSecs(det.elapsed_sec, a.measured_val),
        'Started (IST)': tsDate(a.started_at),
      },
    };
  }
  return {
    endpoint: '/alerts/dispatch-email',
    alert_id: a.id,
    alert_type: a.alert_type,
    modalTitle: a.alert_type === 'overspeed' ? 'Dispatch Overspeed Alert Email' : 'Dispatch Standing Alert Email',
    modalSubtitle: 'Send compliance violation advisory via AWS SES (Port 31040) with snapshot evidence',
    photoLabel: '🚗 VEHICLE SNAPSHOT',
    metaTitle: '📋 Violation Alert Metadata',
    defaultTo: rules?.alert_email_to || '',
    subject: a.alert_type === 'overspeed'
      ? `Medanta Overspeed Alert — ${plateLbl} (${Number(a.peak_val || a.measured_val || 0).toFixed(1)} km/h)`
      : `Medanta Standing Vehicle Alert — ${a.camera_name} (${formatMinsLabel(a.measured_val)})`,
    photo_url: a.photo_url,
    plate_url: a.plate_url,
    metadata: a.alert_type === 'overspeed'
      ? {
        'License Plate': plateLbl,
        'Vehicle Type': vTypeLbl,
        'Camera': a.camera_name,
        'Peak Speed': `${Number(a.peak_val || a.measured_val || 0).toFixed(1)} km/h`,
        'Speed Limit': `${Number(a.limit_val || 20).toFixed(0)} km/h`,
        'Detected (IST)': tsDate(a.triggered_at),
      }
      : {
        'License Plate': plateLbl,
        'Vehicle Type': vTypeLbl,
        'Camera': a.camera_name,
        'Standing Duration': formatMinsLabel(a.measured_val),
        'Limit': formatMinsLabel(a.limit_val),
        'Started (IST)': tsDate(a.started_at),
      },
  };
}

function buildAmbulancePopupDispatch(amb) {
  const plateDisp = amb.plate || 'UNPLATED AMBULANCE';
  const entryCam = amb.entry?.device || amb.cameras?.[0]?.name || 'Gate Camera';
  const entryTimeStr = tsDate(amb.entry?.at || amb.first_at);
  return {
    ref_id: amb.id,
    plate: amb.plate || '',
    status: amb.status || 'on_site',
    entry_sighting_id: amb.entry_sighting_id || null,
    exit_sighting_id: amb.exit_sighting_id || null,
    photo_url: amb.photo_url || null,
    plate_url: amb.plate_url || null,
    subject: `🚑 Medanta Ambulance Alert: ${plateDisp} — Entered (${entryCam})`,
    title: 'Emergency Vehicle Tracking — Ambulance Arrival / On Premises',
    summary: `Ambulance ${plateDisp} entered hospital premises via ${entryCam} at ${entryTimeStr} and is currently on site.`,
    metadata: {
      'Vehicle Type': 'Ambulance',
      'License Plate': amb.plate || 'Plate Not Read',
      'Current Status': 'On Premises',
      'Arrival / Entry': `${entryTimeStr} (${entryCam})`,
    },
  };
}

function AlertPopupStack({ popups, onDismiss, onClearAll, onInspect, onOpenPhoto, onOpenCrowdSnapshot, onDispatchEmail, onResolve }) {
  const [paused, setPaused] = useState(false);

  useEffect(() => {
    if (paused || !popups || popups.length === 0) return undefined;
    const iv = setInterval(() => {
      const now = Date.now();
      popups.forEach(p => {
        if (p.expiresAt && now >= p.expiresAt) onDismiss(p.key);
      });
    }, 1000);
    return () => clearInterval(iv);
  }, [popups, paused, onDismiss]);

  if (!popups || popups.length === 0) return null;

  return (
    <div
      className="alert-toast-stack"
      onMouseEnter={() => setPaused(true)}
      onMouseLeave={() => setPaused(false)}
    >
      <div className="alert-toast-scroll">
        {popups.map(p => (
          <div key={p.key} className={`alert-toast-card sev-${p.severity || 'high'}`}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
            <span
              className="badge"
              style={{ background: p.badgeBg, color: p.badgeColor, border: `1px solid ${p.badgeBorder}`, fontSize: 9, fontWeight: 800 }}
            >
              {p.badgeText}
            </span>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              <small style={{ color: '#64748b', fontSize: 10, fontWeight: 600 }}>{ts(p.ts)}</small>
              <button
                type="button"
                aria-label="Dismiss alert"
                onClick={() => onDismiss(p.key)}
                style={{ border: 'none', background: 'transparent', color: '#94a3b8', cursor: 'pointer', fontSize: 14, lineHeight: 1, padding: '2px 4px' }}
              >
                ✕
              </button>
            </div>
          </div>

          <div style={{ display: 'flex', gap: 10, alignItems: 'center' }}>
            {p.photo_url && (
              <img
                src={`${API}${p.photo_url}`}
                alt={p.plate || p.title}
                onClick={() => {
                  if (p.crowdModal && onOpenCrowdSnapshot) onOpenCrowdSnapshot(p.crowdModal);
                  else if (p.sightingModal) onOpenPhoto(p.sightingModal);
                }}
                style={{
                  width: 68, height: 50, objectFit: 'cover', borderRadius: 7,
                  border: '1px solid #cbd5e1', cursor: (p.crowdModal || p.sightingModal) ? 'pointer' : 'default', flexShrink: 0,
                }}
              />
            )}
            <div style={{ minWidth: 0, flex: 1 }}>
              <div style={{ fontSize: 13, fontWeight: 800, color: '#0f172a', lineHeight: 1.25 }}>
                {p.title}
              </div>
              <div style={{ fontSize: 11, color: '#475569', marginTop: 3, lineHeight: 1.35 }}>
                {p.message}
              </div>
              {p.plate && (
                <div style={{ marginTop: 4 }}>
                  <span className="plate" style={{ fontSize: 10, padding: '2px 7px' }}>{p.plate}</span>
                </div>
              )}
            </div>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap', borderTop: '1px solid #f1f5f9', paddingTop: 7 }}>
            <button
              type="button"
              className="btn sm"
              onClick={() => { onInspect(p); onDismiss(p.key); }}
              style={{ fontSize: 10, padding: '4px 9px', fontWeight: 700 }}
            >
              🔍 Inspect
            </button>
            {p.emailPayload && (
              <button
                type="button"
                className="btn sm"
                onClick={() => { onDispatchEmail(p.emailPayload); onDismiss(p.key); }}
                style={{ fontSize: 10, padding: '4px 9px', background: '#e0f2fe', color: '#0369a1', borderColor: '#7dd3fc', fontWeight: 700 }}
              >
                📧 Email Dispatch
              </button>
            )}
            {p.resolvePayload && (
              <button
                type="button"
                className="btn sm"
                onClick={() => { onResolve(p.resolvePayload); onDismiss(p.key); }}
                style={{ marginLeft: 'auto', fontSize: 10, padding: '4px 8px' }}
              >
                ✓ {p.resolveLabel || 'Clear'}
              </button>
            )}
          </div>
        </div>
        ))}
      </div>
      <div className="alert-toast-footer">
        <button
          type="button"
          className="btn sm"
          onClick={onClearAll}
          style={{
            background: '#0f172a',
            color: '#f8fafc',
            borderColor: '#334155',
            fontSize: 11,
            fontWeight: 700,
            padding: '6px 14px',
            borderRadius: 999,
            boxShadow: '0 8px 20px -6px rgba(15, 23, 42, 0.45)',
          }}
        >
          ✕ Clear All ({popups.length})
        </button>
      </div>
    </div>
  );
}

function AlertBellControl({ history, unreadCount, soundEnabled, onToggleSound, onOpenMenu, onInspect, onClearHistory }) {
  const [open, setOpen] = useState(false);
  const wrapRef = useRef(null);

  useEffect(() => {
    if (!open) return undefined;
    const onDocClick = (e) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target)) setOpen(false);
    };
    window.addEventListener('mousedown', onDocClick);
    return () => window.removeEventListener('mousedown', onDocClick);
  }, [open]);

  return (
    <div ref={wrapRef} style={{ position: 'relative', display: 'inline-flex', alignItems: 'center', gap: 6 }}>
      <button
        type="button"
        onClick={onToggleSound}
        className="btn sm"
        title={soundEnabled ? 'Alert Chime Sound ON (click to mute)' : 'Alert Chime Sound Muted (click to unmute)'}
        style={{ padding: '6px 9px', fontSize: 12 }}
      >
        {soundEnabled ? '🔊' : '🔇'}
      </button>
      <button
        type="button"
        onClick={() => {
          const next = !open;
          setOpen(next);
          if (next && onOpenMenu) onOpenMenu();
        }}
        className="btn sm"
        title="Live Alert Notifications (VIP Arrivals, Blocked Vehicles, Ambulance, Wrong Zone, Standing, Speed, Overcrowding)"
        style={{
          position: 'relative', display: 'inline-flex', alignItems: 'center', gap: 5,
          padding: '6px 10px', fontSize: 12, fontWeight: 700,
          background: unreadCount > 0 ? '#fef2f2' : '#fff',
          borderColor: unreadCount > 0 ? '#fca5a5' : '#cbd5e1',
          color: unreadCount > 0 ? '#b91c1c' : '#334155',
        }}
      >
        <span>🔔 Alerts</span>
        {unreadCount > 0 && (
          <span style={{ background: '#dc2626', color: '#fff', borderRadius: 999, fontSize: 9, fontWeight: 800, padding: '1px 6px' }}>
            {unreadCount}
          </span>
        )}
      </button>

      {open && (
        <div className="alert-bell-menu">
          <div style={{ padding: '10px 12px', background: '#f8fafc', borderBottom: '1px solid #e2e8f0', display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
            <b style={{ fontSize: 12, color: '#0f172a' }}>Live Alert Feed ({history.length})</b>
          </div>
          <div style={{ maxHeight: 320, overflowY: 'auto' }}>
            {history.length === 0 ? (
              <div style={{ padding: 18, textAlign: 'center', fontSize: 11, color: '#64748b' }}>
                No new popup alerts yet in this session. Popups trigger live for VIP Arrivals, Blocked Vehicles, Ambulance Arrivals, Wrong Vehicle Parked, Standing, Speeding &amp; Overcrowding.
              </div>
            ) : history.map(h => (
              <div
                key={h.key}
                onClick={() => { onInspect(h); setOpen(false); }}
                style={{ padding: '9px 12px', borderBottom: '1px solid #f1f5f9', cursor: 'pointer', display: 'grid', gap: 3 }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6 }}>
                  <span className="badge" style={{ background: h.badgeBg, color: h.badgeColor, fontSize: 8 }}>{h.badgeText}</span>
                  <small style={{ color: '#94a3b8', fontSize: 9 }}>{ts(h.ts)}</small>
                </div>
                <div style={{ fontSize: 11, fontWeight: 700, color: '#0f172a' }}>{h.title}</div>
                <div style={{ fontSize: 10, color: '#64748b' }}>{h.message}</div>
              </div>
            ))}
          </div>
          {history.length > 0 && (
            <div style={{ padding: '8px 12px', background: '#f8fafc', borderTop: '1px solid #e2e8f0', display: 'flex', justifyContent: 'flex-end' }}>
              <button type="button" className="btn sm" style={{ fontSize: 11, fontWeight: 700, padding: '4px 12px' }} onClick={onClearHistory}>
                ✕ Clear All ({history.length})
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

/* ── Long-Stay, Standing & Speed Compliance Card ────────────── */

function LookbackDaysControl({
  value,
  onChange,
  customInput,
  setCustomInput,
  onApplyCustom,
  presets = [1, 3, 7, 14, 30],
  maxDays = 30,
}) {
  const numPresets = presets.map(String);
  const maxStr = String(maxDays);
  const labelForDays = (d) => {
    const n = Number(d);
    if (n === 1) return 'Lookback: 24h';
    if (String(d) === maxStr) return `Lookback: ${n} Days (Max)`;
    return `Lookback: ${n} ${n === 1 ? 'Day' : 'Days'}`;
  };
  return (
    <>
      <select
        value={value}
        onChange={e => onChange(e.target.value)}
        style={{ padding: '4px 8px', border: '1px solid #dfe6f0', borderRadius: 6, fontSize: 11, fontWeight: 700 }}
      >
        {presets.map(d => (
          <option key={d} value={String(d)}>{labelForDays(d)}</option>
        ))}
        {!numPresets.includes(String(value)) && value !== 'custom' && (
          <option value={value}>Lookback: {value} {Number(value) === 1 ? 'Day' : 'Days'}</option>
        )}
        <option value="custom">Custom Days…</option>
      </select>
      {value === 'custom' && (
        <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
          <input
            type="number"
            min={1}
            max={maxDays}
            value={customInput}
            onChange={e => setCustomInput(e.target.value)}
            style={{ width: 58, padding: '4px 6px', border: '1px solid #cbd5e1', borderRadius: 6, fontSize: 11 }}
          />
          <button
            type="button"
            className="btn sm"
            onClick={() => onApplyCustom(Math.min(maxDays, Math.max(1, Math.round(Number(customInput) || 2))))}
          >
            Apply
          </button>
        </div>
      )}
    </>
  );
}

/* ── Vehicle Watchlist Card (VIP Arrival Notify & Blocked / Banned Vehicles) ── */

function VehicleWatchlistCard({
  watchlistData,
  eventsData,
  rules,
  activeTab,
  setActiveTab,
  historyTypeFilter = 'all',
  setHistoryTypeFilter,
  historyStatusFilter = 'all',
  setHistoryStatusFilter,
  historyDays = '7',
  setHistoryDays,
  historyPage = 1,
  setHistoryPage,
  historyPageSize = 15,
  setHistoryPageSize,
  historySearch = '',
  onHistorySearchChange,
  loading = false,
  onSaveVehicle,
  onToggleVehicle,
  onDeleteVehicle,
  onRefresh,
  onOpenPhoto,
  onOpenDispatchEmail,
  onResolve,
}) {
  const [localTab, setLocalTab] = useState('notify');
  const tab = activeTab || localTab;
  const setTab = setActiveTab || setLocalTab;

  const [listSearch, setListSearch] = useState('');
  const [histSearchInput, setHistSearchInput] = useState(historySearch || '');
  const [customHistDays, setCustomHistDays] = useState('14');
  const [formOpen, setFormOpen] = useState(false);
  const [saving, setSaving] = useState(false);
  const [formErr, setFormErr] = useState('');
  const [form, setForm] = useState({
    id: '',
    list_type: 'notify',
    plate: '',
    person_name: '',
    reason: '',
    camera_scope: 'all',
    email_to: '',
    enabled: true,
  });

  useEffect(() => {
    setHistSearchInput(historySearch || '');
  }, [historySearch]);

  const lastSentHistSearchRef = useRef(String(historySearch || '').trim());
  useEffect(() => {
    if (!onHistorySearchChange) return undefined;
    const trimmed = histSearchInput.trim();
    if (trimmed === lastSentHistSearchRef.current) return undefined;
    const delay = trimmed ? 300 : 0;
    const tid = setTimeout(() => {
      lastSentHistSearchRef.current = trimmed;
      onHistorySearchChange(trimmed);
    }, delay);
    return () => clearTimeout(tid);
  }, [histSearchInput, onHistorySearchChange]);

  const allItems = watchlistData?.items || [];
  const notifyCount = watchlistData?.counts?.notify ?? allItems.filter(x => x.list_type === 'notify').length;
  const blockedCount = watchlistData?.counts?.blocked ?? allItems.filter(x => x.list_type === 'blocked').length;

  const filteredListItems = useMemo(() => {
    const targetType = tab === 'blocked' ? 'blocked' : 'notify';
    const base = allItems.filter(x => x.list_type === targetType);
    const q = listSearch.trim().toUpperCase();
    if (!q) return base;
    const qConf = normConfusablePlate(q);
    const qLow = q.toLowerCase();
    return base.filter(x => {
      const p = String(x.plate || '').toUpperCase();
      const hitPlate = p.includes(q) || (qConf && normConfusablePlate(p).includes(qConf));
      if (hitPlate) return true;
      return (
        String(x.person_name || '').toLowerCase().includes(qLow) ||
        String(x.reason || '').toLowerCase().includes(qLow) ||
        String(x.last_seen_camera || '').toLowerCase().includes(qLow)
      );
    });
  }, [allItems, tab, listSearch]);

  const openAddForm = (presetType) => {
    const nextType = presetType === 'blocked' ? 'blocked' : 'notify';
    setForm({
      id: '',
      list_type: nextType,
      plate: '',
      person_name: '',
      reason: '',
      camera_scope: nextType === 'notify' ? 'entry' : 'all',
      email_to: '',
      enabled: true,
    });
    setFormErr('');
    setFormOpen(true);
  };

  const openEditForm = (item) => {
    setForm({
      id: item.id || '',
      list_type: item.list_type === 'blocked' ? 'blocked' : 'notify',
      plate: item.plate || '',
      person_name: item.person_name || '',
      reason: item.reason || '',
      camera_scope: item.camera_scope === 'entry' ? 'entry' : 'all',
      email_to: item.email_to || '',
      enabled: Boolean(item.enabled),
    });
    setFormErr('');
    setFormOpen(true);
  };

  const handleSubmitForm = async (e) => {
    e.preventDefault();
    const cleanPlate = String(form.plate || '').toUpperCase().replace(/[^A-Z0-9]/g, '');
    if (cleanPlate.length < 4 || cleanPlate.length > 14) {
      setFormErr('Please enter a valid car plate number (4–14 letters/numbers, e.g. HR26CH4073).');
      return;
    }
    setSaving(true);
    setFormErr('');
    try {
      await onSaveVehicle({
        ...form,
        plate: cleanPlate,
      });
      setFormOpen(false);
      setTab(form.list_type === 'blocked' ? 'blocked' : 'notify');
    } catch (err) {
      setFormErr(err?.message || 'Failed to save watchlist vehicle.');
    } finally {
      setSaving(false);
    }
  };

  const events = eventsData?.events || [];
  const evPag = eventsData?.pagination || { page: 1, limit: historyPageSize, total: events.length, total_pages: 1 };
  const isBlockedForm = form.list_type === 'blocked';

  return (
    <div id="vehicle-watchlist-section" className="card" style={{ marginBottom: 18, padding: 18 }}>
      {/* Header */}
      <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 12, marginBottom: 14 }}>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
            <h3 style={{ margin: 0, fontSize: 16, fontWeight: 800, color: '#0f172a' }}>
              🛡️ Vehicle Watchlist — VIP Arrival Notify &amp; Blocked Vehicles
            </h3>
            <InfoTip
              align="left"
              title="VIP Notify & Blocked Vehicle Watchlist"
              text="Register vehicle numbers under two lists: 1) VIP / Priority Notify (for IG Head, senior leadership, or priority guests) and 2) Blocked / Banned Vehicles (flagged for security or unusual activity). Whenever an active camera reads a matching plate (including OCR-confusable character matching), a live screen popup + distinct audio chime fires immediately, logs a 90-day snapshot record, and optionally dispatches an email alert (5-minute cooldown per camera)."
            />
            <span
              onClick={() => setTab('notify')}
              style={{
                cursor: 'pointer', display: 'inline-flex', alignItems: 'center', gap: 4,
                padding: '3px 9px', borderRadius: 999, fontSize: 11, fontWeight: 800,
                background: '#ecfdf5', color: '#047857', border: '1px solid #a7f3d0',
              }}
            >
              ⭐ {notifyCount} VIP / Notify
            </span>
            <span
              onClick={() => setTab('blocked')}
              style={{
                cursor: 'pointer', display: 'inline-flex', alignItems: 'center', gap: 4,
                padding: '3px 9px', borderRadius: 999, fontSize: 11, fontWeight: 800,
                background: '#fef2f2', color: '#b91c1c', border: '1px solid #fecaca',
              }}
            >
              🚫 {blockedCount} Blocked / Banned
            </span>
          </div>
          <div style={{ fontSize: 12, color: '#64748b', marginTop: 3 }}>
            Instant live popup + chime when a listed car plate arrives at Entry Gates or any campus camera
          </div>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <button
            type="button"
            className="btn sm"
            onClick={() => openAddForm('notify')}
            style={{ background: '#059669', color: '#fff', borderColor: '#047857', fontWeight: 700, fontSize: 12, padding: '6px 12px' }}
          >
            + Add VIP / Notify
          </button>
          <button
            type="button"
            className="btn sm"
            onClick={() => openAddForm('blocked')}
            style={{ background: '#dc2626', color: '#fff', borderColor: '#b91c1c', fontWeight: 700, fontSize: 12, padding: '6px 12px' }}
          >
            + Add Blocked Vehicle
          </button>
          <button
            type="button"
            className="btn sm"
            onClick={onRefresh}
            disabled={loading}
            style={{ fontSize: 12, fontWeight: 700, padding: '6px 11px' }}
          >
            {loading ? 'Refreshing…' : '↻ Refresh'}
          </button>
        </div>
      </div>

      {/* Add / Edit Drawer Form */}
      {formOpen && (
        <form
          onSubmit={handleSubmitForm}
          style={{
            marginBottom: 16,
            padding: 15,
            borderRadius: 10,
            background: isBlockedForm ? '#fffafa' : '#f6fef9',
            border: `1.5px solid ${isBlockedForm ? '#fca5a5' : '#6ee7b7'}`,
            display: 'grid',
            gap: 12,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8 }}>
            <div style={{ fontSize: 13, fontWeight: 800, color: '#0f172a' }}>
              {form.id ? '✏️ Edit Watchlist Vehicle' : (isBlockedForm ? '🚫 Register Blocked / Banned Vehicle' : '⭐ Register VIP / Important Person Vehicle')}
            </div>
            <div style={{ display: 'inline-flex', gap: 6 }}>
              <button
                type="button"
                className="btn sm"
                onClick={() => setForm(f => ({ ...f, list_type: 'notify' }))}
                style={{
                  fontSize: 11, fontWeight: 800, padding: '5px 11px',
                  background: !isBlockedForm ? '#059669' : '#fff',
                  color: !isBlockedForm ? '#fff' : '#047857',
                  borderColor: '#6ee7b7',
                }}
              >
                ⭐ 1. VIP / Priority Notify
              </button>
              <button
                type="button"
                className="btn sm"
                onClick={() => setForm(f => ({ ...f, list_type: 'blocked' }))}
                style={{
                  fontSize: 11, fontWeight: 800, padding: '5px 11px',
                  background: isBlockedForm ? '#dc2626' : '#fff',
                  color: isBlockedForm ? '#fff' : '#b91c1c',
                  borderColor: '#fca5a5',
                }}
              >
                🚫 2. Blocked / Banned Vehicle
              </button>
            </div>
          </div>

          {formErr && (
            <div style={{ padding: '8px 11px', borderRadius: 7, background: '#fef2f2', border: '1px solid #fecaca', color: '#b91c1c', fontSize: 12, fontWeight: 700 }}>
              ⚠️ {formErr}
            </div>
          )}

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))', gap: 10 }}>
            <div>
              <label style={{ display: 'block', fontSize: 11, fontWeight: 700, color: '#334155', marginBottom: 4 }}>
                Car Plate Number *
              </label>
              <input
                type="text"
                required
                placeholder="e.g. HR26CH4073"
                value={form.plate}
                onChange={e => setForm(f => ({ ...f, plate: e.target.value.toUpperCase() }))}
                style={{
                  width: '100%', padding: '7px 10px', borderRadius: 7,
                  border: '1px solid #cbd5e1', fontSize: 13, fontWeight: 800, letterSpacing: '0.6px',
                  textTransform: 'uppercase', background: '#fff',
                }}
              />
            </div>

            <div>
              <label style={{ display: 'block', fontSize: 11, fontWeight: 700, color: '#334155', marginBottom: 4 }}>
                {isBlockedForm ? 'Owner / Driver / Label' : 'VIP Name / Designation'}
              </label>
              <input
                type="text"
                placeholder={isBlockedForm ? 'e.g. Unauthorized Cab / Repeat Offender' : 'e.g. IG Head / Chairman / Senior Guest'}
                value={form.person_name}
                onChange={e => setForm(f => ({ ...f, person_name: e.target.value }))}
                style={{ width: '100%', padding: '7px 10px', borderRadius: 7, border: '1px solid #cbd5e1', fontSize: 12, background: '#fff' }}
              />
            </div>

            <div>
              <label style={{ display: 'block', fontSize: 11, fontWeight: 700, color: '#334155', marginBottom: 4 }}>
                {isBlockedForm ? 'Ban / Block Reason' : 'Arrival Note / Protocol Instruction'}
              </label>
              <input
                type="text"
                placeholder={isBlockedForm ? 'e.g. Misbehavior at Gate 2 — Deny Entry' : 'e.g. Notify reception & escort to VIP porch'}
                value={form.reason}
                onChange={e => setForm(f => ({ ...f, reason: e.target.value }))}
                style={{ width: '100%', padding: '7px 10px', borderRadius: 7, border: '1px solid #cbd5e1', fontSize: 12, background: '#fff' }}
              />
            </div>

            <div>
              <label style={{ display: 'block', fontSize: 11, fontWeight: 700, color: '#334155', marginBottom: 4 }}>
                Popup Trigger Cameras
              </label>
              <select
                value={form.camera_scope}
                onChange={e => setForm(f => ({ ...f, camera_scope: e.target.value }))}
                style={{ width: '100%', padding: '7px 10px', borderRadius: 7, border: '1px solid #cbd5e1', fontSize: 12, fontWeight: 700, background: '#fff' }}
              >
                <option value="all">📹 All Cameras (Entry, Basement, Porch, Exit)</option>
                <option value="entry">🚪 Entry Gates Only</option>
              </select>
            </div>

            <div>
              <label style={{ display: 'block', fontSize: 11, fontWeight: 700, color: '#334155', marginBottom: 4 }}>
                Auto-Email Recipients (comma-separated, optional)
              </label>
              <input
                type="text"
                placeholder="e.g. security@medanta.org, admin@medanta.org"
                value={form.email_to}
                onChange={e => setForm(f => ({ ...f, email_to: e.target.value }))}
                style={{ width: '100%', padding: '7px 10px', borderRadius: 7, border: '1px solid #cbd5e1', fontSize: 12, background: '#fff' }}
              />
            </div>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 10 }}>
            <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 12, fontWeight: 700, color: '#334155', cursor: 'pointer' }}>
              <input
                type="checkbox"
                checked={Boolean(form.enabled)}
                onChange={e => setForm(f => ({ ...f, enabled: e.target.checked }))}
              />
              Popup Alert Active Immediately
            </label>

            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <button
                type="button"
                className="btn sm"
                onClick={() => { setFormOpen(false); setFormErr(''); }}
                disabled={saving}
              >
                Cancel
              </button>
              <button
                type="submit"
                className="btn sm"
                disabled={saving}
                style={{
                  background: isBlockedForm ? '#dc2626' : '#059669',
                  color: '#fff',
                  borderColor: isBlockedForm ? '#b91c1c' : '#047857',
                  fontWeight: 800,
                  padding: '6px 15px',
                }}
              >
                {saving ? 'Saving…' : (form.id ? '✓ Update Vehicle' : (isBlockedForm ? '🚫 Add to Blocked List' : '⭐ Add to VIP Notify List'))}
              </button>
            </div>
          </div>
        </form>
      )}

      {/* Tabs */}
      <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 10, borderBottom: '1px solid #e2e8f0', paddingBottom: 10, marginBottom: 12 }}>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
          <button
            type="button"
            className="btn sm"
            onClick={() => setTab('notify')}
            style={{
              fontWeight: 800, fontSize: 12, padding: '6px 12px',
              background: tab === 'notify' ? '#059669' : '#f8fafc',
              color: tab === 'notify' ? '#fff' : '#334155',
              borderColor: tab === 'notify' ? '#047857' : '#cbd5e1',
            }}
          >
            ⭐ VIP / Important Person Notify ({notifyCount})
          </button>
          <button
            type="button"
            className="btn sm"
            onClick={() => setTab('blocked')}
            style={{
              fontWeight: 800, fontSize: 12, padding: '6px 12px',
              background: tab === 'blocked' ? '#dc2626' : '#f8fafc',
              color: tab === 'blocked' ? '#fff' : '#334155',
              borderColor: tab === 'blocked' ? '#b91c1c' : '#cbd5e1',
            }}
          >
            🚫 Blocked / Banned Vehicles ({blockedCount})
          </button>
          <button
            type="button"
            className="btn sm"
            onClick={() => setTab('history')}
            style={{
              fontWeight: 800, fontSize: 12, padding: '6px 12px',
              background: tab === 'history' ? '#0f172a' : '#f8fafc',
              color: tab === 'history' ? '#fff' : '#334155',
              borderColor: tab === 'history' ? '#0f172a' : '#cbd5e1',
            }}
          >
            📋 Detection History — Kept 90 Days ({evPag.total ?? 0})
          </button>
        </div>

        {(tab === 'notify' || tab === 'blocked') ? (
          <input
            type="text"
            placeholder={`🔍 Search ${tab === 'blocked' ? 'blocked' : 'VIP'} plate, person, or reason...`}
            value={listSearch}
            onChange={e => setListSearch(e.target.value)}
            style={{ padding: '5px 10px', border: '1px solid #cbd5e1', borderRadius: 7, fontSize: 12, minWidth: 230 }}
          />
        ) : (
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
            <select
              value={historyTypeFilter}
              onChange={e => setHistoryTypeFilter && setHistoryTypeFilter(e.target.value)}
              style={{ padding: '4px 8px', border: '1px solid #dfe6f0', borderRadius: 6, fontSize: 11, fontWeight: 700 }}
            >
              <option value="all">All Categories</option>
              <option value="notify">⭐ VIP / Notify Only</option>
              <option value="blocked">🚫 Blocked / Banned Only</option>
            </select>
            <select
              value={historyStatusFilter}
              onChange={e => setHistoryStatusFilter && setHistoryStatusFilter(e.target.value)}
              style={{ padding: '4px 8px', border: '1px solid #dfe6f0', borderRadius: 6, fontSize: 11, fontWeight: 700 }}
            >
              <option value="all">All Statuses</option>
              <option value="active">Active (Unacknowledged)</option>
              <option value="resolved">Acknowledged</option>
            </select>
            <LookbackDaysControl
              value={historyDays}
              onChange={v => setHistoryDays && setHistoryDays(v)}
              customInput={customHistDays}
              setCustomInput={setCustomHistDays}
              onApplyCustom={n => setHistoryDays && setHistoryDays(String(n))}
              presets={[1, 3, 7, 14, 30, 90]}
              maxDays={90}
            />
            <input
              type="text"
              placeholder="🔍 Plate or camera..."
              value={histSearchInput}
              onChange={e => setHistSearchInput(e.target.value)}
              style={{ padding: '4px 9px', border: '1px solid #dfe6f0', borderRadius: 6, fontSize: 11, width: 155 }}
            />
            <select
              value={historyPageSize}
              onChange={e => setHistoryPageSize && setHistoryPageSize(Number(e.target.value))}
              style={{ padding: '4px 7px', border: '1px solid #dfe6f0', borderRadius: 6, fontSize: 11, fontWeight: 700 }}
            >
              <option value={10}>10 / page</option>
              <option value={15}>15 / page</option>
              <option value={25}>25 / page</option>
              <option value={50}>50 / page</option>
            </select>
          </div>
        )}
      </div>

      {/* Registered VIP / Blocked Table */}
      {(tab === 'notify' || tab === 'blocked') && (
        filteredListItems.length === 0 ? (
          <div style={{ padding: '28px 16px', textAlign: 'center', background: '#f8fafc', borderRadius: 10, border: '1px dashed #cbd5e1' }}>
            <div style={{ fontSize: 14, fontWeight: 800, color: '#334155', marginBottom: 4 }}>
              {tab === 'blocked' ? '🚫 No Blocked / Banned Vehicles Registered Yet' : '⭐ No VIP / Priority Notify Vehicles Registered Yet'}
            </div>
            <div style={{ fontSize: 12, color: '#64748b', marginBottom: 12 }}>
              {tab === 'blocked'
                ? 'Add banned or flagged car plate numbers to trigger an instant security alert popup whenever they appear on camera.'
                : 'Add IG Head, senior leadership, or VIP car numbers to get an instant arrival popup whenever their vehicle arrives.'}
            </div>
            <button
              type="button"
              className="btn sm"
              onClick={() => openAddForm(tab)}
              style={{
                background: tab === 'blocked' ? '#dc2626' : '#059669',
                color: '#fff',
                borderColor: tab === 'blocked' ? '#b91c1c' : '#047857',
                fontWeight: 700,
              }}
            >
              {tab === 'blocked' ? '+ Add First Blocked Vehicle' : '+ Add First VIP / Notify Vehicle'}
            </button>
          </div>
        ) : (
          <div style={{ overflowX: 'auto' }}>
            <table className="tbl" style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12 }}>
              <thead>
                <tr style={{ textAlign: 'left', color: '#64748b', fontSize: 10, borderBottom: '1px solid #e2e8f0' }}>
                  <th style={{ padding: '8px 10px' }}>PLATE NUMBER</th>
                  <th style={{ padding: '8px 10px' }}>{tab === 'blocked' ? 'PERSON / LABEL' : 'VIP / DESIGNATION'}</th>
                  <th style={{ padding: '8px 10px' }}>{tab === 'blocked' ? 'BAN / BLOCK REASON' : 'ARRIVAL NOTE'}</th>
                  <th style={{ padding: '8px 10px' }}>TRIGGER SCOPE</th>
                  <th style={{ padding: '8px 10px' }}>AUTO-EMAIL</th>
                  <th style={{ padding: '8px 10px' }}>SIGHTINGS &amp; LAST SEEN</th>
                  <th style={{ padding: '8px 10px' }}>ALERT</th>
                  <th style={{ padding: '8px 10px', textAlign: 'right' }}>ACTIONS</th>
                </tr>
              </thead>
              <tbody>
                {filteredListItems.map(item => {
                  const isBlk = item.list_type === 'blocked';
                  return (
                    <tr key={item.id} style={{ borderBottom: '1px solid #f1f5f9', opacity: item.enabled ? 1 : 0.58 }}>
                      <td style={{ padding: '10px' }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 7, flexWrap: 'wrap' }}>
                          <span className="plate" style={{ fontSize: 12, padding: '3px 9px' }}>{item.plate}</span>
                          <span
                            className="badge"
                            style={{
                              fontSize: 9, fontWeight: 800,
                              background: isBlk ? '#fef2f2' : '#ecfdf5',
                              color: isBlk ? '#b91c1c' : '#047857',
                              border: `1px solid ${isBlk ? '#fecaca' : '#a7f3d0'}`,
                            }}
                          >
                            {isBlk ? '🚫 BLOCKED' : '⭐ VIP'}
                          </span>
                        </div>
                      </td>
                      <td style={{ padding: '10px', fontWeight: 700, color: '#0f172a' }}>
                        {item.person_name || <span style={{ color: '#94a3b8', fontWeight: 500 }}>—</span>}
                      </td>
                      <td style={{ padding: '10px', color: '#475569', maxWidth: 260 }}>
                        {item.reason || <span style={{ color: '#94a3b8' }}>—</span>}
                      </td>
                      <td style={{ padding: '10px' }}>
                        <span
                          className="badge"
                          style={{
                            fontSize: 10, fontWeight: 700,
                            background: item.camera_scope === 'entry' ? '#eff6ff' : '#f1f5f9',
                            color: item.camera_scope === 'entry' ? '#1d4ed8' : '#334155',
                            border: `1px solid ${item.camera_scope === 'entry' ? '#bfdbfe' : '#cbd5e1'}`,
                          }}
                        >
                          {item.camera_scope === 'entry' ? '🚪 Entry Gates Only' : '📹 All Cameras'}
                        </span>
                      </td>
                      <td style={{ padding: '10px', fontSize: 11, color: '#475569', maxWidth: 180 }}>
                        {item.email_to ? (
                          <span title={item.email_to} style={{ color: '#0369a1', fontWeight: 700 }}>
                            📧 {item.email_to.split(',')[0]}{item.email_to.split(',').length > 1 ? ` +${item.email_to.split(',').length - 1}` : ''}
                          </span>
                        ) : (
                          <span style={{ color: '#94a3b8' }}>Popup Only</span>
                        )}
                      </td>
                      <td style={{ padding: '10px', fontSize: 11 }}>
                        {item.hits_count > 0 ? (
                          <div>
                            <div style={{ fontWeight: 800, color: '#0f172a' }}>
                              {item.hits_count} detection{item.hits_count === 1 ? '' : 's'}
                            </div>
                            <div style={{ color: '#64748b', fontSize: 10 }}>
                              {item.last_seen_camera ? `${item.last_seen_camera} • ` : ''}{item.last_seen_at ? tsDate(item.last_seen_at) : ''}
                            </div>
                          </div>
                        ) : (
                          <span style={{ color: '#94a3b8' }}>Waiting for sighting</span>
                        )}
                      </td>
                      <td style={{ padding: '10px' }}>
                        <button
                          type="button"
                          className="btn sm"
                          onClick={() => onToggleVehicle && onToggleVehicle(item.id, !item.enabled)}
                          style={{
                            fontSize: 10, fontWeight: 800, padding: '3px 9px',
                            background: item.enabled ? '#dcfce7' : '#f1f5f9',
                            color: item.enabled ? '#15803d' : '#64748b',
                            borderColor: item.enabled ? '#86efac' : '#cbd5e1',
                          }}
                        >
                          {item.enabled ? '● ON' : '○ OFF'}
                        </button>
                      </td>
                      <td style={{ padding: '10px', textAlign: 'right', whiteSpace: 'nowrap' }}>
                        <button
                          type="button"
                          className="btn sm"
                          onClick={() => openEditForm(item)}
                          style={{ fontSize: 11, padding: '4px 8px', marginRight: 6 }}
                        >
                          ✏️ Edit
                        </button>
                        <button
                          type="button"
                          className="btn sm"
                          onClick={() => {
                            if (window.confirm(`Remove ${item.plate} from ${isBlk ? 'Blocked Vehicles' : 'VIP Notify'} watchlist?`)) {
                              onDeleteVehicle && onDeleteVehicle(item.id);
                            }
                          }}
                          style={{ fontSize: 11, padding: '4px 8px', color: '#b91c1c', borderColor: '#fecaca', background: '#fff5f5' }}
                        >
                          🗑️ Remove
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )
      )}

      {/* 90-Day Watchlist Detection History Tab */}
      {tab === 'history' && (
        <>
          {events.length === 0 ? (
            <div style={{ padding: '26px 16px', textAlign: 'center', background: '#f8fafc', borderRadius: 10, border: '1px dashed #cbd5e1', color: '#64748b', fontSize: 12 }}>
              No VIP or Blocked vehicle detections recorded in the selected lookback window.
            </div>
          ) : (
            <div style={{ overflowX: 'auto' }}>
              <table className="tbl" style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12 }}>
                <thead>
                  <tr style={{ textAlign: 'left', color: '#64748b', fontSize: 10, borderBottom: '1px solid #e2e8f0' }}>
                    <th style={{ padding: '8px 10px' }}>SNAPSHOT</th>
                    <th style={{ padding: '8px 10px' }}>CATEGORY</th>
                    <th style={{ padding: '8px 10px' }}>PLATE</th>
                    <th style={{ padding: '8px 10px' }}>PERSON &amp; REASON / NOTE</th>
                    <th style={{ padding: '8px 10px' }}>CAMERA</th>
                    <th style={{ padding: '8px 10px' }}>DETECTED (IST)</th>
                    <th style={{ padding: '8px 10px' }}>STATUS</th>
                    <th style={{ padding: '8px 10px', textAlign: 'right' }}>ACTIONS</th>
                  </tr>
                </thead>
                <tbody>
                  {events.map(a => {
                    const det = a.details || {};
                    const isBlk = a.alert_type === 'watchlist_blocked';
                    const isResolved = a.status !== 'active';
                    return (
                      <tr key={a.id} style={{ borderBottom: '1px solid #f1f5f9' }}>
                        <td style={{ padding: '8px 10px' }}>
                          {a.photo_url ? (
                            <img
                              src={`${API}${a.photo_url}`}
                              alt={a.plate || 'Watchlist hit'}
                              onClick={() => onOpenPhoto && onOpenPhoto({
                                id: a.id,
                                source: 'alert',
                                stream: a.stream,
                                plate: a.plate || 'UNPLATED',
                                ts: a.triggered_at,
                                photo_url: a.photo_url,
                                plate_url: a.plate_url,
                                vehicle_type: a.vehicle_type,
                              })}
                              style={{
                                width: 62, height: 44, objectFit: 'cover', borderRadius: 6,
                                border: '1px solid #cbd5e1', cursor: 'pointer',
                              }}
                            />
                          ) : (
                            <span style={{ color: '#94a3b8', fontSize: 11 }}>No photo</span>
                          )}
                        </td>
                        <td style={{ padding: '8px 10px' }}>
                          <span
                            className="badge"
                            style={{
                              fontSize: 9, fontWeight: 800,
                              background: isBlk ? '#fef2f2' : '#ecfdf5',
                              color: isBlk ? '#b91c1c' : '#047857',
                              border: `1px solid ${isBlk ? '#fca5a5' : '#6ee7b7'}`,
                            }}
                          >
                            {isBlk ? '🚫 BLOCKED' : '⭐ VIP NOTIFY'}
                          </span>
                        </td>
                        <td style={{ padding: '8px 10px' }}>
                          <span className="plate" style={{ fontSize: 11, padding: '2px 8px' }}>{a.plate || '—'}</span>
                        </td>
                        <td style={{ padding: '8px 10px', maxWidth: 270 }}>
                          <div style={{ fontWeight: 700, color: '#0f172a' }}>{det.person_name || '—'}</div>
                          {det.reason && <div style={{ fontSize: 11, color: '#64748b' }}>{det.reason}</div>}
                        </td>
                        <td style={{ padding: '8px 10px', fontWeight: 700, color: '#334155' }}>
                          {a.camera_name || a.stream}
                        </td>
                        <td style={{ padding: '8px 10px', color: '#475569', whiteSpace: 'nowrap' }}>
                          {tsDate(a.triggered_at)}
                        </td>
                        <td style={{ padding: '8px 10px' }}>
                          <span
                            className="badge"
                            style={{
                              fontSize: 9, fontWeight: 800,
                              background: isResolved ? '#f1f5f9' : (isBlk ? '#fee2e2' : '#dcfce7'),
                              color: isResolved ? '#64748b' : (isBlk ? '#b91c1c' : '#15803d'),
                            }}
                          >
                            {isResolved ? '✓ ACKNOWLEDGED' : '● NEW ALERT'}
                          </span>
                        </td>
                        <td style={{ padding: '8px 10px', textAlign: 'right', whiteSpace: 'nowrap' }}>
                          <button
                            type="button"
                            className="btn sm"
                            onClick={() => onOpenDispatchEmail && onOpenDispatchEmail(buildViolationDispatchPayload(a, rules))}
                            style={{ fontSize: 10, padding: '4px 8px', marginRight: 6, background: '#e0f2fe', color: '#0369a1', borderColor: '#7dd3fc', fontWeight: 700 }}
                          >
                            📧 Email
                          </button>
                          {!isResolved && (
                            <button
                              type="button"
                              className="btn sm"
                              onClick={() => onResolve && onResolve({ id: a.id, alert_type: a.alert_type, status: 'resolved' })}
                              style={{ fontSize: 10, padding: '4px 8px', fontWeight: 700 }}
                            >
                              ✓ Acknowledge
                            </button>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          {/* Pagination Footer */}
          {evPag.total > 0 && (
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8, marginTop: 12, paddingTop: 10, borderTop: '1px solid #f1f5f9', fontSize: 11, color: '#64748b' }}>
              <span>
                Showing <b>{Math.min(evPag.total, (evPag.page - 1) * evPag.limit + 1)}–{Math.min(evPag.total, evPag.page * evPag.limit)}</b> of <b>{evPag.total}</b> watchlist detections
              </span>
              <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                <button
                  type="button"
                  className="btn sm"
                  disabled={historyPage <= 1}
                  onClick={() => setHistoryPage && setHistoryPage(p => Math.max(1, p - 1))}
                >
                  ← Prev
                </button>
                <span style={{ fontWeight: 700, color: '#334155' }}>
                  Page {evPag.page} of {evPag.total_pages || 1}
                </span>
                <button
                  type="button"
                  className="btn sm"
                  disabled={historyPage >= (evPag.total_pages || 1)}
                  onClick={() => setHistoryPage && setHistoryPage(p => p + 1)}
                >
                  Next →
                </button>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}

function ComplianceAlertsCard({
  longStayData,
  alertsData,
  zoneData,
  speedData,
  overcrowdingData,
  devices,
  rules,
  activeTab,
  setActiveTab,
  longStayDays,
  setLongStayDays,
  longStayMinFilter,
  setLongStayMinFilter,
  longStayStatus,
  setLongStayStatus,
  longStayPage = 1,
  setLongStayPage,
  longStayPageSize = 25,
  setLongStayPageSize,
  longStaySearch = '',
  onLongStaySearchChange,
  zoneDays = '1',
  setZoneDays,
  zoneStatus = 'all',
  setZoneStatus,
  zonePage = 1,
  setZonePage,
  zoneSearch = '',
  onZoneSearchChange,
  speedDays = '1',
  setSpeedDays,
  speedStatus = 'all',
  setSpeedStatus,
  speedPage = 1,
  setSpeedPage,
  speedSearch = '',
  onSpeedSearchChange,
  alertPageSize = 10,
  setAlertPageSize,
  crowdStreamFilter,
  setCrowdStreamFilter,
  loading = false,
  onRefresh,
  onClearOvercrowding,
  onOpenPhoto,
  onOpenCrowdSnapshot,
  onOpenDispatchEmail,
  onResolve,
}) {
  const [localTab, setLocalTab] = useState('long_stay'); // 'long_stay' | 'zone_violation' | 'standing' | 'overspeed' | 'overcrowding'
  const tab = activeTab || localTab;
  const setTab = setActiveTab || setLocalTab;
  const searchForTab = tab === 'long_stay'
    ? longStaySearch
    : tab === 'zone_violation'
      ? zoneSearch
      : tab === 'overspeed'
        ? speedSearch
        : '';
  const [plateSearch, setPlateSearch] = useState(searchForTab || '');
  const [customDaysInput, setCustomDaysInput] = useState('5');
  const [customAlertDaysInput, setCustomAlertDaysInput] = useState('7');
  const [customMinInput, setCustomMinInput] = useState('2880');
  const [alertTabPages, setAlertTabPages] = useState({
    standing: 1,
    overcrowding: 1,
  });
  const [localAlertPageSize, setLocalAlertPageSize] = useState(10);
  const effAlertPageSize = setAlertPageSize ? alertPageSize : localAlertPageSize;
  const changeAlertPageSize = (sz) => {
    if (setAlertPageSize) setAlertPageSize(sz);
    else setLocalAlertPageSize(sz);
  };
  const [exportingTab, setExportingTab] = useState(false);

  useEffect(() => {
    if (tab === 'long_stay') setPlateSearch(longStaySearch || '');
    else if (tab === 'zone_violation') setPlateSearch(zoneSearch || '');
    else if (tab === 'overspeed') setPlateSearch(speedSearch || '');
    else setPlateSearch('');
  }, [tab]);

  const lastSentSearchRef = useRef({ long_stay: String(longStaySearch || '').trim(), zone_violation: String(zoneSearch || '').trim(), overspeed: String(speedSearch || '').trim() });
  useEffect(() => {
    const trimmed = plateSearch.trim();
    const cb = tab === 'long_stay'
      ? onLongStaySearchChange
      : tab === 'zone_violation'
        ? onZoneSearchChange
        : tab === 'overspeed'
          ? onSpeedSearchChange
          : null;
    if (!cb) return;
    if (trimmed === (lastSentSearchRef.current[tab] || '')) return;
    const delay = trimmed ? 300 : 0;
    const tid = setTimeout(() => {
      lastSentSearchRef.current[tab] = trimmed;
      cb(trimmed);
    }, delay);
    return () => clearTimeout(tid);
  }, [plateSearch, tab, onLongStaySearchChange, onZoneSearchChange, onSpeedSearchChange]);

  useEffect(() => {
    setAlertTabPages({ standing: 1, overcrowding: 1 });
  }, [plateSearch, crowdStreamFilter, effAlertPageSize]);

  const lsItems = useMemo(() => {
    const raw = longStayData?.items || [];
    if (onLongStaySearchChange) return raw;
    const q = plateSearch.trim().toUpperCase();
    if (!q) return raw;
    const qConf = normConfusablePlate(q);
    return raw.filter(it => (it.plate || '').includes(q) || (qConf && normConfusablePlate(it.plate).includes(qConf)) || (it.entry_camera || '').toLowerCase().includes(q.toLowerCase()));
  }, [longStayData, plateSearch, onLongStaySearchChange]);

  const standingItems = useMemo(() => {
    const raw = (alertsData?.alerts || []).filter(a => a.alert_type === 'standing' && a.status === 'active');
    const q = plateSearch.trim().toUpperCase();
    const qConf = normConfusablePlate(q);
    return raw.filter(a => {
      const pHit = (a.plate || '').includes(q) || (qConf && normConfusablePlate(a.plate).includes(qConf));
      if (q && !pHit && !(a.camera_name || '').toLowerCase().includes(q.toLowerCase())) return false;
      return true;
    });
  }, [alertsData, plateSearch]);

  const pagedZoneItems = useMemo(() => {
    if (zoneData?.alerts) return zoneData.alerts;
    return (alertsData?.alerts || []).filter(a => a.alert_type === 'zone_violation').slice(0, effAlertPageSize);
  }, [zoneData, alertsData, effAlertPageSize]);

  const pagedSpeedItems = useMemo(() => {
    if (speedData?.alerts) return speedData.alerts;
    return (alertsData?.alerts || []).filter(a => a.alert_type === 'overspeed').slice(0, effAlertPageSize);
  }, [speedData, alertsData, effAlertPageSize]);

  const zoneItems = pagedZoneItems;
  const speedItems = pagedSpeedItems;

  const crowdItems = useMemo(() => {
    const raw = (overcrowdingData?.events || []).filter(ev => ev.status === 'active');
    const q = plateSearch.trim().toLowerCase();
    return raw.filter(ev => {
      if (crowdStreamFilter && crowdStreamFilter !== 'all' && ev.stream !== crowdStreamFilter) return false;
      if (q) {
        const cam = String(ev.camera_name || ev.stream || '').toLowerCase();
        if (!cam.includes(q) && !String(ev.stream || '').toLowerCase().includes(q)) return false;
      }
      return true;
    });
  }, [overcrowdingData, crowdStreamFilter, plateSearch]);

  const lsSummary = longStayData?.summary || {};
  const lsPagination = longStayData?.pagination || {};
  const lsTotalCount = lsPagination.total ?? lsSummary.total ?? lsItems.length;
  const zoneTotalCount = zoneData?.pagination?.total ?? zoneData?.summary?.total ?? alertsData?.summary?.zone_active ?? pagedZoneItems.length;
  const speedTotalCount = speedData?.pagination?.total ?? speedData?.summary?.total ?? alertsData?.summary?.overspeed_active ?? pagedSpeedItems.length;
  const zoneActiveCnt = alertsData?.summary?.zone_active ?? zoneData?.summary?.zone_active ?? 0;
  const standActiveCnt = alertsData?.summary?.standing_active ?? standingItems.length;
  const speedActiveCnt = alertsData?.summary?.overspeed_active ?? speedData?.summary?.overspeed_active ?? 0;
  const crowdActiveCnt = overcrowdingData?.active_count ?? (overcrowdingData?.events || []).filter(e => e.status === 'active').length;
  const crowdCameras = useMemo(() => (devices || []).filter(d => d.crowd_detection), [devices]);

  const standSafePage = Math.min(alertTabPages.standing || 1, Math.max(1, Math.ceil(standingItems.length / effAlertPageSize)));
  const crowdSafePage = Math.min(alertTabPages.overcrowding || 1, Math.max(1, Math.ceil(crowdItems.length / effAlertPageSize)));

  const pagedStandingItems = useMemo(
    () => standingItems.slice((standSafePage - 1) * effAlertPageSize, standSafePage * effAlertPageSize),
    [standingItems, standSafePage, effAlertPageSize]
  );
  const pagedCrowdItems = useMemo(
    () => crowdItems.slice((crowdSafePage - 1) * effAlertPageSize, crowdSafePage * effAlertPageSize),
    [crowdItems, crowdSafePage, effAlertPageSize]
  );

  const buildEmailPayload = (a) => buildViolationDispatchPayload(a, rules);

  const handleExportTabExcel = async () => {
    let rows = [];
    let sheetName = 'Compliance';
    if (tab === 'long_stay') {
      let exportSource = lsItems;
      if (lsTotalCount > lsItems.length) {
        setExportingTab(true);
        try {
          const eqs = new URLSearchParams({
            days: String(longStayDays === 'custom' ? (customDaysInput || '5') : (longStayDays || '1')),
            status: String(longStayStatus || 'on_site'),
            limit: '20000',
            offset: '0',
          });
          if (longStayMinFilter && longStayMinFilter !== 'cam' && longStayMinFilter !== 'custom') {
            eqs.set('min_minutes', String(longStayMinFilter));
          }
          if (plateSearch.trim()) {
            eqs.set('q', plateSearch.trim());
          }
          const fullRes = await api('/long-stay?' + eqs.toString(), null, 30000).catch(() => null);
          if (Array.isArray(fullRes?.items)) exportSource = fullRes.items;
        } finally {
          setExportingTab(false);
        }
      }
      sheetName = 'Long Stay Vehicles';
      rows = exportSource.map((it, idx) => ({
        'S.No': idx + 1,
        'Plate': it.plate,
        'Vehicle Type': String(it.vehicle_type || 'car').toUpperCase(),
        'Status': String(it.status || '').toUpperCase(),
        '> 2 Days': it.over_2_days ? 'YES' : 'NO',
        'Total Stay': it.dwell_text,
        'Stay Minutes': it.dwell_min,
        'Limit (Min)': it.limit_min,
        'Entry Camera': it.entry_camera,
        'Entry Time (IST)': tsDate(it.entry_at),
        'Last / Exit Camera': it.exit_camera || it.last_camera,
        'Last / Exit Time (IST)': tsDate(it.exit_at || it.last_at),
        'Note': it.exit_reason || '',
      }));
    } else if (tab === 'zone_violation') {
      let exportSource = pagedZoneItems;
      if (zoneTotalCount > pagedZoneItems.length) {
        setExportingTab(true);
        try {
          const eqs = new URLSearchParams({
            type: 'zone_violation',
            days: String(zoneDays === 'custom' ? (customAlertDaysInput || '7') : (zoneDays || '1')),
            status: String(zoneStatus || 'all'),
            limit: '2000',
            offset: '0',
          });
          if (plateSearch.trim()) eqs.set('q', plateSearch.trim());
          const fullRes = await api('/alerts?' + eqs.toString(), null, 30000).catch(() => null);
          if (Array.isArray(fullRes?.alerts)) exportSource = fullRes.alerts;
        } finally {
          setExportingTab(false);
        }
      }
      sheetName = 'Reserved Zone Alerts';
      rows = exportSource.map((a, idx) => ({
        'S.No': idx + 1,
        'Camera': a.camera_name,
        'Zone Name': a.details?.zone_name || 'Reserved Zone',
        'Allowed Type(s)': (a.details?.allowed_types || []).map(x => String(x).toUpperCase()).join(', '),
        'Parked Vehicle': String(a.vehicle_type || 'car').toUpperCase(),
        'Plate': a.plate || 'UNPLATED',
        'Capture': (a.plate || a.plate_url) ? 'Plate + Car Photo' : 'Car Photo Only',
        'Status': String(a.status || '').toUpperCase(),
        'Parked Time': formatDurationSecs(a.details?.elapsed_sec, a.measured_val),
        'Started (IST)': tsDate(a.started_at),
        'Last Email To': a.details?.last_email_to || '—',
      }));
    } else if (tab === 'standing') {
      sheetName = 'Standing Vehicles';
      rows = standingItems.map((a, idx) => ({
        'S.No': idx + 1,
        'Plate': a.plate || 'UNPLATED',
        'Track ID': a.details?.track_id != null ? `#T${a.details.track_id}` : '—',
        'Capture': (a.plate || a.plate_url) ? 'Plate + Car Photo' : 'Car Photo Only',
        'Vehicle Type': String(a.vehicle_type || 'car').toUpperCase(),
        'Status': String(a.status || '').toUpperCase(),
        'Camera': a.camera_name,
        'Standing Duration': formatMinsLabel(a.measured_val),
        'Limit (Min)': a.limit_val,
        'Started (IST)': tsDate(a.started_at),
        'Last Updated (IST)': tsDate(a.updated_at),
      }));
    } else if (tab === 'overcrowding') {
      sheetName = 'Overcrowding Triggers';
      rows = crowdItems.map((ev, idx) => {
        const bd = ev.breakdown || {};
        return {
          'S.No': idx + 1,
          'Camera': ev.camera_name || ev.stream,
          'Stream': ev.stream,
          'Status': String(ev.status || '').toUpperCase(),
          'Peak Vehicles': Math.max(ev.peak_count || 0, ev.vehicle_count || 0),
          'Initial Vehicles': ev.vehicle_count || 0,
          'Threshold (> Limit)': ev.threshold,
          'Breakdown': `Cars:${bd.car || 0} Bikes:${bd.bike || 0} Autos:${bd.auto || 0} Amb:${bd.ambulance || 0}`,
          'Triggered (IST)': tsDate(ev.ts),
          'Resolved (IST)': ev.resolved_ts ? tsDate(ev.resolved_ts) : 'Active',
          'Duration (s)': ev.duration_sec || 0,
          'Last Email To': ev.last_dispatch?.recipients || '—',
        };
      });
    } else {
      let exportSource = pagedSpeedItems;
      if (speedTotalCount > pagedSpeedItems.length) {
        setExportingTab(true);
        try {
          const eqs = new URLSearchParams({
            type: 'overspeed',
            days: String(speedDays === 'custom' ? (customAlertDaysInput || '7') : (speedDays || '1')),
            status: String(speedStatus || 'all'),
            limit: '2000',
            offset: '0',
          });
          if (plateSearch.trim()) eqs.set('q', plateSearch.trim());
          const fullRes = await api('/alerts?' + eqs.toString(), null, 30000).catch(() => null);
          if (Array.isArray(fullRes?.alerts)) exportSource = fullRes.alerts;
        } finally {
          setExportingTab(false);
        }
      }
      sheetName = 'Speed Violations';
      rows = exportSource.map((a, idx) => ({
        'S.No': idx + 1,
        'Plate': a.plate || 'UNPLATED',
        'Vehicle Type': String(a.vehicle_type || 'car').toUpperCase(),
        'Status': String(a.status || '').toUpperCase(),
        'Camera': a.camera_name,
        'Peak Speed (km/h)': Number(a.peak_val || a.measured_val || 0).toFixed(1),
        'Speed Limit (km/h)': a.limit_val,
        'Detected Time (IST)': tsDate(a.triggered_at),
      }));
    }
    if (rows.length === 0) {
      alert('No rows in current tab to export.');
      return;
    }
    const wb = XLSX.utils.book_new();
    const ws = XLSX.utils.json_to_sheet(rows);
    XLSX.utils.book_append_sheet(wb, ws, sheetName);
    const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');
    XLSX.writeFile(wb, `Medanta_${sheetName.replace(/\s+/g, '_')}_${stamp}.xlsx`);
  };

  return (
    <div id="compliance-alerts-section" className="card" style={{ marginTop: 16 }}>
      <div className="head" style={{ flexWrap: 'wrap', gap: 12, padding: '14px 18px', background: 'linear-gradient(90deg, #fffbeb 0%, #ffffff 55%)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
          <div style={{
            width: 36, height: 36, borderRadius: 10, background: '#fef3c7', border: '1px solid #fde68a',
            display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: 18
          }}>
            ⏱️
          </div>
          <div>
            <h3 style={{ margin: 0, fontSize: 16, color: '#78350f' }}>
              Long-Stay Vehicles, Standing &amp; Speed Compliance
            </h3>
            <small style={{ color: '#64748b' }}>
              Automatically tracks all cameras until Exit Gate departure (up to 30+ days / &gt;2 days), reserved zones, standing, speeding &amp; overcrowding alerts
            </small>
          </div>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <LoadingPill show={loading} text="Refreshing…" />
          <span className="badge" style={{ background: '#fef3c7', color: '#b45309', fontSize: 10, fontWeight: 800 }}>
            🕒 {lsSummary.on_site ?? 0} On Site Long-Stay ({lsSummary.over_2_days ?? 0} &gt; 2d)
          </span>
          <span className="badge" style={{ background: '#fef2f2', color: '#b91c1c', fontSize: 10, fontWeight: 800 }}>
            🚧 {zoneActiveCnt} Zone
          </span>
          <span className="badge" style={{ background: '#ffedd5', color: '#c2410c', fontSize: 10, fontWeight: 800 }}>
            ⏸️ {standActiveCnt} Standing
          </span>
          <span className="badge" style={{ background: '#fee2e2', color: '#b91c1c', fontSize: 10, fontWeight: 800 }}>
            🚨 {speedActiveCnt} Speed
          </span>
          <span className="badge" style={{ background: crowdActiveCnt > 0 ? '#fee2e2' : '#f1f5f9', color: crowdActiveCnt > 0 ? '#b91c1c' : '#475569', fontSize: 10, fontWeight: 800 }}>
            🚦 {crowdActiveCnt} Overcrowding
          </span>
          <button className="btn sm" disabled={exportingTab} onClick={handleExportTabExcel} style={{ background: '#17835c', color: '#fff', borderColor: '#17835c', fontWeight: 700, opacity: exportingTab ? 0.7 : 1 }}>
            {exportingTab ? '⏳ Exporting…' : '📥 Download Excel'}
          </button>
        </div>
      </div>

      {/* Tabs + Dynamic Filter Bar */}
      <div style={{
        display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10,
        padding: '10px 18px', background: '#fafbfc', borderBottom: '1px solid #eef2f7', flexWrap: 'wrap'
      }}>
        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
          <button type="button" className={`vc-range-btn ${tab === 'long_stay' ? 'active' : ''}`} onClick={() => setTab('long_stay')}>
            🕒 Campus Long-Stay ({lsTotalCount})
          </button>
          <button type="button" className={`vc-range-btn ${tab === 'zone_violation' ? 'active' : ''}`} onClick={() => setTab('zone_violation')}>
            🚧 Reserved Zone Alerts ({zoneTotalCount})
          </button>
          <button type="button" className={`vc-range-btn ${tab === 'standing' ? 'active' : ''}`} onClick={() => setTab('standing')}>
            ⏸️ Standing in Frame ({standingItems.length})
          </button>
          <button type="button" className={`vc-range-btn ${tab === 'overspeed' ? 'active' : ''}`} onClick={() => setTab('overspeed')}>
            🚨 Speed Violations ({speedTotalCount})
          </button>
          <button type="button" className={`vc-range-btn ${tab === 'overcrowding' ? 'active' : ''}`} onClick={() => setTab('overcrowding')}>
            🚦 Overcrowding ({crowdItems.length})
          </button>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          {tab === 'long_stay' ? (
            <>
              <LookbackDaysControl
                value={longStayDays}
                onChange={v => setLongStayDays(v)}
                customInput={customDaysInput}
                setCustomInput={setCustomDaysInput}
                presets={[1, 3, 7, 14, 30]}
                maxDays={30}
                onApplyCustom={(d) => {
                  if (setLongStayPage) setLongStayPage(1);
                  setLongStayDays(String(d));
                }}
              />
              <select value={longStayMinFilter} onChange={e => setLongStayMinFilter(e.target.value)} style={{ padding: '4px 8px', border: '1px solid #dfe6f0', borderRadius: 6, fontSize: 11, fontWeight: 700 }}>
                <option value="cam">Min Stay: Configured Limit</option>
                <option value="30">Min Stay: &gt; 30 Mins</option>
                <option value="60">Min Stay: &gt; 1 Hour</option>
                <option value="360">Min Stay: &gt; 6 Hours</option>
                <option value="1440">Min Stay: &gt; 24 Hours</option>
                <option value="2880">Min Stay: &gt; 2 Days (48h)</option>
                <option value="10080">Min Stay: &gt; 7 Days</option>
                {!['cam', '30', '60', '360', '1440', '2880', '10080', 'custom'].includes(String(longStayMinFilter)) && (
                  <option value={longStayMinFilter}>Custom: &gt; {formatMinsLabel(longStayMinFilter)}</option>
                )}
                <option value="custom">Custom Mins…</option>
              </select>
              {longStayMinFilter === 'custom' && (
                <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                  <input
                    type="number"
                    min={5}
                    max={43200}
                    value={customMinInput}
                    onChange={e => setCustomMinInput(e.target.value)}
                    style={{ width: 72, padding: '4px 6px', border: '1px solid #cbd5e1', borderRadius: 6, fontSize: 11 }}
                  />
                  <button type="button" className="btn sm" onClick={() => { if (setLongStayPage) setLongStayPage(1); setLongStayMinFilter(String(Math.max(5, Number(customMinInput) || 60))); }}>
                    Apply
                  </button>
                </div>
              )}
              <select value={longStayStatus} onChange={e => setLongStayStatus(e.target.value)} style={{ padding: '4px 8px', border: '1px solid #dfe6f0', borderRadius: 6, fontSize: 11, fontWeight: 700 }}>
                <option value="on_site">🟢 On Site Only</option>
                <option value="all">All Stays</option>
                <option value="exited">🔵 Exited / Resolved</option>
              </select>
            </>
          ) : (
            <>
              {(tab === 'zone_violation' || tab === 'overspeed') ? (
                <>
                  <LookbackDaysControl
                    value={tab === 'zone_violation' ? zoneDays : speedDays}
                    onChange={v => (tab === 'zone_violation' ? (setZoneDays && setZoneDays(v)) : (setSpeedDays && setSpeedDays(v)))}
                    customInput={customAlertDaysInput}
                    setCustomInput={setCustomAlertDaysInput}
                    presets={[1, 3, 7, 14, 30, 60, 90]}
                    maxDays={90}
                    onApplyCustom={(d) => {
                      if (tab === 'zone_violation') {
                        if (setZonePage) setZonePage(1);
                        if (setZoneDays) setZoneDays(String(d));
                      } else {
                        if (setSpeedPage) setSpeedPage(1);
                        if (setSpeedDays) setSpeedDays(String(d));
                      }
                    }}
                  />
                  <select
                    value={tab === 'zone_violation' ? zoneStatus : speedStatus}
                    onChange={e => (tab === 'zone_violation' ? (setZoneStatus && setZoneStatus(e.target.value)) : (setSpeedStatus && setSpeedStatus(e.target.value)))}
                    style={{ padding: '4px 8px', border: '1px solid #dfe6f0', borderRadius: 6, fontSize: 11, fontWeight: 700 }}
                  >
                    <option value="all">All Statuses</option>
                    <option value="active">Active Only</option>
                    <option value="cleared">Cleared / Resolved</option>
                  </select>
                </>
              ) : (
                <span className="badge" style={{ background: '#f1f5f9', color: '#475569', fontSize: 10, fontWeight: 700 }}>
                  Live Active Only (auto-removes when cleared)
                </span>
              )}
              {tab === 'overcrowding' && (
                <>
                  <select
                    value={crowdStreamFilter || 'all'}
                    onChange={e => setCrowdStreamFilter && setCrowdStreamFilter(e.target.value)}
                    style={{ padding: '4px 8px', border: '1px solid #dfe6f0', borderRadius: 6, fontSize: 11, fontWeight: 700, background: '#fff' }}
                  >
                    <option value="all">All Cameras</option>
                    {(devices || []).map(d => (
                      <option key={d.stream} value={d.stream}>
                        {d.name}{d.crowd_detection ? ' 🚨' : ''}
                      </option>
                    ))}
                  </select>
                  {onClearOvercrowding && (overcrowdingData?.events || []).length > 0 && (
                    <button
                      type="button"
                      className="btn sm"
                      onClick={onClearOvercrowding}
                      style={{ fontSize: 11, color: '#b91c1c', borderColor: '#fecaca', background: '#fff5f5' }}
                    >
                      🗑️ Clear Log
                    </button>
                  )}
                </>
              )}
            </>
          )}
          <input
            placeholder="🔍 Filter plate / camera…"
            value={plateSearch}
            onChange={e => setPlateSearch(e.target.value)}
            style={{ padding: '5px 8px', border: '1px solid #dfe6f0', borderRadius: 6, fontSize: 11, width: 150 }}
          />
          <button type="button" className="btn sm" onClick={onRefresh}>↻ Refresh</button>
        </div>
      </div>

      {/* Scrollable Fixed-Height Table Body */}
      <div className="loading-wrap">
        <LoadingOverlay show={loading} text="Updating compliance data…" />
        <div className="table-scroll fixed-scroll" style={{ maxHeight: 380 }}>
          {tab === 'long_stay' && (
            <table className="tbl">
              <thead style={{ position: 'sticky', top: 0, background: '#fff', zIndex: 2, boxShadow: 'inset 0 -1px 0 #e2e8f0' }}>
                <tr>
                  <th>Plate</th>
                  <th>Vehicle</th>
                  <th>Stay Status</th>
                  <th>Entry Gate &amp; Time</th>
                  <th>Last Seen / Exit</th>
                  <th>Total Duration</th>
                  <th>Photo</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {lsItems.map(it => (
                  <tr key={it.id}>
                    <td>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                        <span className="plate">{it.plate}</span>
                        {it.over_2_days && (
                          <span className="badge" style={{ background: '#fee2e2', color: '#b91c1c', fontSize: 8 }}>&gt; 2 DAYS</span>
                        )}
                      </div>
                    </td>
                    <td style={{ textTransform: 'capitalize', fontWeight: 700 }}>{it.vehicle_type}</td>
                    <td>
                      <span className={`badge ${it.status === 'on_site' ? 'on_site' : 'exited'}`}>
                        {it.status === 'on_site' ? 'ON SITE' : it.status === 'exited' ? 'EXITED ✓' : String(it.status || '').toUpperCase()}
                      </span>
                      {it.exit_reason && <div style={{ fontSize: 9, color: '#64748b', marginTop: 2 }}>{it.exit_reason}</div>}
                    </td>
                    <td>
                      <div style={{ fontWeight: 700, color: '#1e293b' }}>{it.entry_camera}</div>
                      <small style={{ color: '#64748b', fontSize: 10 }}>{tsDate(it.entry_at)}</small>
                    </td>
                    <td>
                      <div style={{ fontWeight: 700, color: '#1e293b' }}>{it.exit_camera || it.last_camera}</div>
                      <small style={{ color: '#64748b', fontSize: 10 }}>{tsDate(it.exit_at || it.last_at)}</small>
                    </td>
                    <td>
                      <b style={{ color: it.over_2_days ? '#b91c1c' : '#b45309', fontSize: 12 }}>{it.dwell_text}</b>
                      <div style={{ fontSize: 9, color: '#64748b' }}>Limit: {formatMinsLabel(it.limit_min)}</div>
                    </td>
                    <td>
                      {it.photo_url ? (
                        <img
                          loading="lazy"
                          src={`${API}${it.photo_url}`}
                          alt={it.plate}
                          className="thumb clickable-thumb"
                          style={{ height: 36, width: 54, objectFit: 'cover', borderRadius: 5, cursor: 'pointer' }}
                          onClick={() => onOpenPhoto({ id: it.entry_sighting_id, stream: it.entry_stream, plate: it.plate, ts: it.entry_at, photo_url: it.photo_url, plate_url: it.plate_url, vehicle_type: it.vehicle_type })}
                        />
                      ) : '—'}
                    </td>
                    <td>
                      {it.status === 'on_site' ? (
                        <button
                          className="btn sm"
                          style={{ fontSize: 10, padding: '4px 8px' }}
                          onClick={() => onResolve({
                            track_key: it.track_key,
                            alert_type: 'long_stay',
                            status: 'resolved',
                            stream: it.entry_stream,
                            camera_name: it.entry_camera,
                            plate: it.plate,
                            vehicle_type: it.vehicle_type,
                            started_at: it.entry_at,
                          })}
                        >
                          ✓ Mark Exited
                        </button>
                      ) : <span style={{ color: '#94a3b8', fontSize: 10 }}>Closed</span>}
                    </td>
                  </tr>
                ))}
                {lsItems.length === 0 && (
                  <tr>
                    <td colSpan={8} className="empty">
                      No vehicles exceed the selected long-stay filter in this lookback window.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          )}

          {tab === 'zone_violation' && (
            <table className="tbl">
              <thead style={{ position: 'sticky', top: 0, background: '#fff', zIndex: 2, boxShadow: 'inset 0 -1px 0 #e2e8f0' }}>
                <tr>
                  <th>Camera / Reserved Zone</th>
                  <th>Allowed vs Parked</th>
                  <th>Plate / Track</th>
                  <th>Status / Email</th>
                  <th>Parked Time</th>
                  <th>Snapshot</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {pagedZoneItems.map(a => {
                  const det = a.details || {};
                  const zName = det.zone_name || 'Reserved Zone';
                  const allowedLbl = (det.allowed_types || []).map(x => String(x).toUpperCase()).join('/') || 'RESERVED';
                  return (
                    <tr key={a.id}>
                      <td>
                        <b>{a.camera_name}</b>
                        <div style={{ fontSize: 10, color: '#475569', fontWeight: 700, marginTop: 2 }}>🚧 {zName}</div>
                      </td>
                      <td>
                        <span className="badge" style={{ background: '#ecfdf5', color: '#047857', fontSize: 9 }}>
                          ✓ {allowedLbl} ONLY
                        </span>
                        <div style={{ marginTop: 4 }}>
                          <span className="badge err" style={{ fontSize: 9, fontWeight: 800 }}>
                            ✕ {String(a.vehicle_type || 'car').toUpperCase()} PARKED
                          </span>
                        </div>
                      </td>
                      <td>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                          <span className="plate">{a.plate || 'UNPLATED'}</span>
                          {det.track_id != null && (
                            <span className="badge" style={{ background: '#e0e7ff', color: '#3730a3', fontSize: 8 }}>#T{det.track_id}</span>
                          )}
                        </div>
                        <div style={{ marginTop: 3 }}>
                          <span className="badge" style={{
                            background: (a.plate || a.plate_url) ? '#dcfce7' : '#fef3c7',
                            color: (a.plate || a.plate_url) ? '#166534' : '#92400e',
                            fontSize: 8,
                          }}>
                            {(a.plate || a.plate_url) ? '🪪 Plate + Photo' : '📷 Car Photo Only'}
                          </span>
                        </div>
                      </td>
                      <td>
                        <span className={`badge ${a.status === 'active' ? 'err' : 'exited'}`}>
                          {a.status === 'active' ? 'WRONG ZONE' : String(a.status || '').toUpperCase()}
                        </span>
                        {det.last_email_at ? (
                          <div
                            title={`Emailed to ${det.last_email_to || ''} at ${tsDate(det.last_email_at)}`}
                            style={{ fontSize: 9, color: '#0369a1', fontWeight: 700, marginTop: 3 }}
                          >
                            ✉️ Emailed {ts(det.last_email_at)}
                          </div>
                        ) : (
                          <div style={{ fontSize: 9, color: '#94a3b8', marginTop: 3 }}>Not emailed yet</div>
                        )}
                      </td>
                      <td>
                        <b style={{ color: '#b91c1c', fontSize: 12 }}>{formatDurationSecs(det.elapsed_sec, a.measured_val)}</b>
                        <div style={{ fontSize: 9, color: '#64748b' }}>Grace: {det.grace_sec || a.limit_val || 15}s</div>
                        <small style={{ color: '#94a3b8', fontSize: 9 }}>{tsDate(a.started_at)}</small>
                      </td>
                      <td>
                        {a.photo_url ? (
                          <img
                            loading="lazy"
                            src={`${API}${a.photo_url}`}
                            alt={a.plate || 'Zone violation'}
                            className="thumb clickable-thumb"
                            style={{ height: 36, width: 54, objectFit: 'cover', borderRadius: 5, cursor: 'pointer' }}
                            onClick={() => onOpenPhoto({
                              id: a.id,
                              source: 'alert',
                              track_id: det.track_id,
                              stream: a.stream,
                              plate: a.plate || 'UNPLATED',
                              ts: a.triggered_at,
                              photo_url: a.photo_url,
                              plate_url: a.plate_url,
                              vehicle_type: a.vehicle_type,
                            })}
                          />
                        ) : '—'}
                      </td>
                      <td>
                        <div style={{ display: 'flex', gap: 5, flexWrap: 'wrap' }}>
                          {onOpenDispatchEmail && (
                            <button
                              type="button"
                              className="btn sm"
                              style={{ fontSize: 10, padding: '4px 8px', background: '#e0f2fe', color: '#0369a1', borderColor: '#7dd3fc', fontWeight: 700 }}
                              onClick={() => onOpenDispatchEmail(buildEmailPayload(a))}
                            >
                              📧 Email
                            </button>
                          )}
                          {a.status === 'active' ? (
                            <button type="button" className="btn sm" onClick={() => onResolve({ id: a.id, alert_type: 'zone_violation', status: 'cleared' })}>✓ Clear</button>
                          ) : (
                            <span className="badge" style={{ background: '#e0f2fe', color: '#0369a1', fontSize: 9, fontWeight: 700 }}>
                              ✓ Cleared
                            </span>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
                {zoneItems.length === 0 && (
                  <tr>
                    <td colSpan={7} className="empty">
                      No reserved zone parking violations. Click Edit Camera → "🚧 Reserved Vehicle-Type Zones" to mark vehicle bays.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          )}

          {tab === 'standing' && (
            <table className="tbl">
              <thead style={{ position: 'sticky', top: 0, background: '#fff', zIndex: 2, boxShadow: 'inset 0 -1px 0 #e2e8f0' }}>
                <tr>
                  <th>Camera</th>
                  <th>Plate / Vehicle</th>
                  <th>Status</th>
                  <th>Standing Duration</th>
                  <th>Started (IST)</th>
                  <th>Snapshot</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {pagedStandingItems.map(a => (
                  <tr key={a.id}>
                    <td><b>{a.camera_name}</b></td>
                    <td>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                        <span className="plate">{a.plate || 'UNPLATED'}</span>
                        {a.details?.track_id != null && (
                          <span className="badge" style={{ background: '#e0e7ff', color: '#3730a3', fontSize: 8 }}>#T{a.details.track_id}</span>
                        )}
                      </div>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginTop: 2 }}>
                        <span style={{ fontSize: 10, color: '#64748b', textTransform: 'capitalize' }}>{a.vehicle_type}</span>
                        <span className="badge" style={{
                          background: (a.plate || a.plate_url) ? '#dcfce7' : '#fef3c7',
                          color: (a.plate || a.plate_url) ? '#166534' : '#92400e',
                          fontSize: 8
                        }}>
                          {(a.plate || a.plate_url) ? '🪪 Plate + Photo' : '📷 Car Photo Only'}
                        </span>
                      </div>
                    </td>
                    <td>
                      <span className={`badge ${a.status === 'active' ? 'err' : 'exited'}`}>
                        {a.status === 'active' ? 'STILL STANDING' : String(a.status || '').toUpperCase()}
                      </span>
                    </td>
                    <td>
                      <b style={{ color: '#c2410c', fontSize: 12 }}>{formatMinsLabel(a.measured_val)}</b>
                      <div style={{ fontSize: 9, color: '#64748b' }}>Limit: {formatMinsLabel(a.limit_val)}</div>
                    </td>
                    <td><small>{tsDate(a.started_at)}</small></td>
                    <td>
                      {a.photo_url ? (
                        <img
                          loading="lazy"
                          src={`${API}${a.photo_url}`}
                          alt={a.plate || 'Standing vehicle'}
                          className="thumb clickable-thumb"
                          style={{ height: 36, width: 54, objectFit: 'cover', borderRadius: 5, cursor: 'pointer' }}
                          onClick={() => onOpenPhoto({
                            id: a.id,
                            source: 'alert',
                            track_id: a.details?.track_id,
                            stream: a.stream,
                            plate: a.plate || 'UNPLATED',
                            ts: a.triggered_at,
                            photo_url: a.photo_url,
                            plate_url: a.plate_url,
                            vehicle_type: a.vehicle_type
                          })}
                        />
                      ) : '—'}
                    </td>
                    <td>
                      <div style={{ display: 'flex', gap: 5, flexWrap: 'wrap' }}>
                        {onOpenDispatchEmail && (
                          <button
                            type="button"
                            className="btn sm"
                            style={{ fontSize: 10, padding: '4px 7px', background: '#e0f2fe', color: '#0369a1', borderColor: '#7dd3fc', fontWeight: 700 }}
                            onClick={() => onOpenDispatchEmail(buildEmailPayload(a))}
                          >
                            📧
                          </button>
                        )}
                        {a.status === 'active' ? (
                          <button className="btn sm" onClick={() => onResolve({ id: a.id, alert_type: 'standing', status: 'cleared' })}>✓ Clear</button>
                        ) : <span style={{ color: '#94a3b8', fontSize: 10, alignSelf: 'center' }}>Cleared</span>}
                      </div>
                    </td>
                  </tr>
                ))}
                {standingItems.length === 0 && (
                  <tr>
                    <td colSpan={7} className="empty">
                      No standing vehicle alerts. Enable "⏸️ Standing in Frame" checkbox in Add/Edit Camera to monitor a camera.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          )}

          {tab === 'overspeed' && (
            <table className="tbl">
              <thead style={{ position: 'sticky', top: 0, background: '#fff', zIndex: 2, boxShadow: 'inset 0 -1px 0 #e2e8f0' }}>
                <tr>
                  <th>Camera</th>
                  <th>Plate / Vehicle</th>
                  <th>Status</th>
                  <th>Peak Speed</th>
                  <th>Speed Limit</th>
                  <th>Time (IST)</th>
                  <th>Snapshot</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {pagedSpeedItems.map(a => (
                  <tr key={a.id}>
                    <td><b>{a.camera_name}</b></td>
                    <td>
                      <span className="plate">{a.plate || 'UNPLATED'}</span>
                      <div style={{ fontSize: 10, color: '#64748b', textTransform: 'capitalize' }}>{a.vehicle_type}</div>
                    </td>
                    <td>
                      <span className={`badge ${a.status === 'active' ? 'err' : 'exited'}`}>
                        {a.status === 'active' ? 'OVERSPEED' : String(a.status || 'CLEARED').toUpperCase()}
                      </span>
                    </td>
                    <td>
                      <span className="badge" style={{ background: '#fee2e2', color: '#b91c1c', fontSize: 11, fontWeight: 800 }}>
                        🚨 {Number(a.peak_val || a.measured_val || 0).toFixed(1)} km/h
                      </span>
                    </td>
                    <td><b>{Number(a.limit_val || 20).toFixed(0)} km/h</b></td>
                    <td><small>{tsDate(a.triggered_at)}</small></td>
                    <td>
                      {a.photo_url ? (
                        <img
                          loading="lazy"
                          src={`${API}${a.photo_url}`}
                          alt={a.plate || 'Overspeed'}
                          className="thumb clickable-thumb"
                          style={{ height: 36, width: 54, objectFit: 'cover', borderRadius: 5, cursor: 'pointer' }}
                          onClick={() => onOpenPhoto({
                            id: a.id,
                            source: 'alert',
                            stream: a.stream,
                            plate: a.plate || 'UNPLATED',
                            ts: a.triggered_at,
                            photo_url: a.photo_url,
                            plate_url: a.plate_url,
                            vehicle_type: a.vehicle_type
                          })}
                        />
                      ) : '—'}
                    </td>
                    <td>
                      {a.status === 'active' ? (
                        <button type="button" className="btn sm" onClick={() => onResolve({ id: a.id, alert_type: 'overspeed', status: 'cleared' })}>✓ Clear</button>
                      ) : (
                        <span className="badge" style={{ background: '#e0f2fe', color: '#0369a1', fontSize: 9, fontWeight: 700 }}>
                          ✓ Cleared
                        </span>
                      )}
                    </td>
                  </tr>
                ))}
                {speedItems.length === 0 && (
                  <tr>
                    <td colSpan={8} className="empty">
                      No speed limit violations recorded. Enable "🚨 Speed Limit Monitor" checkbox in Add/Edit Camera on road/driveway cameras.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          )}

          {tab === 'overcrowding' && (
            <table className="tbl">
              <thead style={{ position: 'sticky', top: 0, background: '#fff', zIndex: 2, boxShadow: 'inset 0 -1px 0 #e2e8f0' }}>
                <tr>
                  <th>Camera</th>
                  <th>Vehicles Detected</th>
                  <th>Status &amp; Dispatch</th>
                  <th>Triggered (IST)</th>
                  <th>Snapshot</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {pagedCrowdItems.map(ev => {
                  const isActive = ev.status === 'active';
                  const bd = ev.breakdown || {};
                  const shownCount = Math.max(ev.peak_count || 0, ev.vehicle_count || 0);
                  return (
                    <tr key={ev.id} style={isActive ? { background: '#fff5f5' } : undefined}>
                      <td>
                        <b>{ev.camera_name || ev.stream}</b>
                        <div style={{ fontSize: 10, color: '#8ca0bc' }}>{ev.stream}</div>
                      </td>
                      <td>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                          <span style={{
                            padding: '2px 8px', borderRadius: 6, fontSize: 11, fontWeight: 800,
                            background: isActive ? '#fee2e2' : '#fef3c7',
                            color: isActive ? '#b91c1c' : '#92400e',
                            border: `1px solid ${isActive ? '#fca5a5' : '#fcd34d'}`
                          }}>
                            {shownCount} Vehicle{shownCount !== 1 ? 's' : ''}
                          </span>
                          <span style={{ fontSize: 10, color: '#64748b', fontWeight: 600 }}>
                            (Limit &gt; {ev.threshold}{ev.peak_count > ev.vehicle_count ? ` • start: ${ev.vehicle_count}` : ''})
                          </span>
                        </div>
                        <div style={{ fontSize: 10, color: '#475569', marginTop: 3 }}>
                          🚗 {bd.car || 0} &nbsp;•&nbsp; 🏍️ {bd.bike || 0} &nbsp;•&nbsp; 🛺 {bd.auto || 0} &nbsp;•&nbsp; 🚑 {bd.ambulance || 0}
                        </div>
                      </td>
                      <td>
                        <span className={`badge ${isActive ? 'err' : 'exited'}`}>
                          {isActive ? 'OVERCROWDED' : String(ev.status || 'RESOLVED').toUpperCase()}
                        </span>
                        {ev.last_dispatch ? (
                          <div
                            title={`Emailed to ${ev.last_dispatch.recipients || ''} at ${tsDate(ev.last_dispatch.ts)}`}
                            style={{ fontSize: 9, color: '#0369a1', fontWeight: 700, marginTop: 3 }}
                          >
                            ✉️ Emailed {ts(ev.last_dispatch.ts)}
                          </div>
                        ) : (
                          <div style={{ fontSize: 9, color: '#94a3b8', marginTop: 3 }}>Not emailed yet</div>
                        )}
                      </td>
                      <td style={{ whiteSpace: 'nowrap' }}>
                        <div style={{ fontSize: 11, fontWeight: 700, color: '#0f172a' }}>{tsDate(ev.ts)}</div>
                        <div style={{ fontSize: 9, color: '#64748b' }}>
                          {isActive ? 'Ongoing trigger' : (ev.resolved_ts ? `Cleared: ${ts(ev.resolved_ts)}` : 'Resolved')}
                        </div>
                      </td>
                      <td>
                        {ev.photo_url ? (
                          <img
                            loading="lazy"
                            src={`${API}${ev.photo_url}`}
                            alt="Overcrowding snapshot"
                            className="thumb clickable-thumb"
                            style={{ height: 36, width: 54, objectFit: 'cover', borderRadius: 5, cursor: 'pointer' }}
                            onClick={() => onOpenCrowdSnapshot && onOpenCrowdSnapshot(ev)}
                          />
                        ) : '—'}
                      </td>
                      <td>
                        <div style={{ display: 'flex', gap: 5, flexWrap: 'wrap' }}>
                          {onOpenDispatchEmail && (
                            <button
                              type="button"
                              className="btn sm"
                              style={{ fontSize: 10, padding: '4px 8px', background: '#e0f2fe', color: '#0369a1', borderColor: '#7dd3fc', fontWeight: 700 }}
                              onClick={() => onOpenDispatchEmail(buildCrowdDispatchPayload(ev))}
                            >
                              📧 Email
                            </button>
                          )}
                          {isActive ? (
                            <button
                              type="button"
                              className="btn sm"
                              onClick={() => onResolve({ id: ev.id, alert_type: 'overcrowding', stream: ev.stream, status: 'resolved' })}
                            >
                              ✓ Clear
                            </button>
                          ) : <span style={{ color: '#94a3b8', fontSize: 10, alignSelf: 'center' }}>Closed</span>}
                        </div>
                      </td>
                    </tr>
                  );
                })}
                {crowdItems.length === 0 && (
                  <tr>
                    <td colSpan={6} className="empty">
                      {crowdCameras.length === 0
                        ? 'No cameras have Crowd detection enabled. Edit a camera and check "Crowd detection" to start monitoring.'
                        : 'No active overcrowding triggers right now. Records disappear immediately once overcrowding clears.'}
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          )}
        </div>
        {(() => {
          const tabMeta = {
            long_stay: { page: longStayPage, pageSize: longStayPageSize, total: lsTotalCount, onPage: p => setLongStayPage && setLongStayPage(p), onSize: setLongStayPageSize || undefined, label: 'long-stay vehicles', showAlways: true, opts: [15, 25, 50, 100] },
            zone_violation: { page: zonePage, pageSize: effAlertPageSize, total: zoneTotalCount, onPage: p => setZonePage && setZonePage(p), onSize: changeAlertPageSize, label: `zone alerts (${zoneDays === 'custom' ? (customAlertDaysInput || '7') : zoneDays}d window)`, showAlways: true, opts: [10, 25, 50, 100] },
            standing: { page: standSafePage, pageSize: effAlertPageSize, total: standingItems.length, onPage: p => setAlertTabPages(prev => ({ ...prev, standing: p })), onSize: changeAlertPageSize, label: 'active standing alerts', showAlways: false, opts: [10, 25, 50, 100] },
            overspeed: { page: speedPage, pageSize: effAlertPageSize, total: speedTotalCount, onPage: p => setSpeedPage && setSpeedPage(p), onSize: changeAlertPageSize, label: `speed violations (${speedDays === 'custom' ? (customAlertDaysInput || '7') : speedDays}d window)`, showAlways: true, opts: [10, 25, 50, 100] },
            overcrowding: { page: crowdSafePage, pageSize: effAlertPageSize, total: crowdItems.length, onPage: p => setAlertTabPages(prev => ({ ...prev, overcrowding: p })), onSize: changeAlertPageSize, label: 'active overcrowding events', showAlways: false, opts: [10, 25, 50, 100] },
          }[tab];
          return tabMeta ? (
            <TablePaginator
              page={tabMeta.page}
              pageSize={tabMeta.pageSize}
              totalItems={tabMeta.total}
              onPageChange={tabMeta.onPage}
              onPageSizeChange={tabMeta.onSize}
              pageSizeOptions={tabMeta.opts}
              showWhenEmpty={tabMeta.showAlways}
              itemLabel={tabMeta.label}
            />
          ) : null;
        })()}
      </div>
    </div>
  );
}

/* ── Excel Export Helper ──────────────────────────────────── */

function exportJourneysToExcel({ journeys, apiOrigin }) {
  const wb = XLSX.utils.book_new();

  // Clean table headers starting directly on Row 1 — NO metadata or summary lines!
  const tableHeaders = [
    'S.No',
    'License Plate',
    'Vehicle Type',
    'Status',
    'Entry Camera',
    'Entry Date & Time',
    'Exit Camera',
    'Exit Date & Time',
    'Dwell Duration',
    'Cameras Visited',
    'Total Reads',
    'Entry Vehicle Photo',
    'Exit Vehicle Photo',
  ];

  const dataRows = journeys.map((j, idx) => {
    const entryTime = j.first_at ? new Date(j.first_at).toLocaleString('en-IN', { timeZone: 'Asia/Kolkata' }) : '—';
    const exitTime = j.exit?.at ? new Date(j.exit.at).toLocaleString('en-IN', { timeZone: 'Asia/Kolkata' }) : '—';
    const path = (j.cameras || []).map(c => c.name).join(' → ') || j.entry?.device || '—';
    const entryPhotoUrl = j.entry?.photo_url ? `${apiOrigin}${j.entry.photo_url}` : null;
    const exitPhotoUrl = j.exit?.photo_url ? `${apiOrigin}${j.exit.photo_url}` : null;

    return [
      idx + 1,
      j.plate,
      String(j.vehicle_type || 'car').toUpperCase(),
      j.status === 'on_site' ? 'ON SITE' : 'EXITED',
      j.entry?.device || '—',
      entryTime,
      j.exit?.device || '—',
      exitTime,
      dwell(j.dwell_ms),
      path,
      j.reads || 1,
      entryPhotoUrl ? { t: 's', v: 'View Entry Photo', l: { Target: entryPhotoUrl, Tooltip: 'Click to open vehicle & plate photo in browser' } } : '—',
      exitPhotoUrl ? { t: 's', v: 'View Exit Photo', l: { Target: exitPhotoUrl, Tooltip: 'Click to open vehicle & plate photo in browser' } } : '—',
    ];
  });

  const ws = XLSX.utils.aoa_to_sheet([tableHeaders, ...dataRows]);

  ws['!cols'] = [
    { wch: 6 },  // S.No
    { wch: 16 }, // License Plate
    { wch: 14 }, // Vehicle Type
    { wch: 12 }, // Status
    { wch: 26 }, // Entry Camera
    { wch: 22 }, // Entry Date & Time
    { wch: 26 }, // Exit Camera
    { wch: 22 }, // Exit Date & Time
    { wch: 16 }, // Dwell Duration
    { wch: 36 }, // Cameras Visited
    { wch: 12 }, // Total Reads
    { wch: 20 }, // Entry Vehicle Photo
    { wch: 20 }, // Exit Vehicle Photo
  ];

  XLSX.utils.book_append_sheet(wb, ws, 'Vehicle Journeys');

  const d = new Date();
  const dateStr = d.toISOString().slice(0, 10);
  const timeStr = `${String(d.getHours()).padStart(2, '0')}-${String(d.getMinutes()).padStart(2, '0')}`;
  const filename = `Vehicle_Journeys_${dateStr}_${timeStr}.xlsx`;

  XLSX.writeFile(wb, filename);
}


/* ── Main App ─────────────────────────────────────────────── */

function App() {
  const [clockTime, setClockTime] = useState(() => {
    return new Date().toLocaleTimeString('en-IN', {
      timeZone: 'Asia/Kolkata',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
      hour12: true
    }).toUpperCase() + ' IST';
  });

  useEffect(() => {
    const timer = setInterval(() => {
      setClockTime(new Date().toLocaleTimeString('en-IN', {
        timeZone: 'Asia/Kolkata',
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
        hour12: true
      }).toUpperCase() + ' IST');
    }, 1000);
    return () => clearInterval(timer);
  }, []);

  const [feedSource, setFeedSource] = useState(null);
  const [state, setState] = useState(null);
  const [analytics, setAnalytics] = useState(null);
  const [todayAnalytics, setTodayAnalytics] = useState(null);
  const [todayVehicleCounts, setTodayVehicleCounts] = useState(null);
  const [journeyData, setJourneyData] = useState([]);
  const [journeyTotal, setJourneyTotal] = useState(0);
  const [journeyWindowTotal, setJourneyWindowTotal] = useState(0);
  const [expandedJourney, setExpandedJourney] = useState(null);
  const [addOpen, setAddOpen] = useState(false);
  const [editDevice, setEditDevice] = useState(null);
  const [searchPlate, setSearchPlate] = useState('');
  const [debouncedSearchPlate, setDebouncedSearchPlate] = useState('');
  useEffect(() => {
    const trimmed = searchPlate.trim();
    if (!trimmed) {
      setCurrentPage(1);
      setDebouncedSearchPlate('');
      return;
    }
    const tid = setTimeout(() => {
      setCurrentPage(1);
      setDebouncedSearchPlate(trimmed);
    }, 300);
    return () => clearTimeout(tid);
  }, [searchPlate]);
  const [timeFilter, setTimeFilter] = useState('1h'); // '15m' | '30m' | '1h' | '2h' | '6h' | '12h' | '24h' | 'today' | 'custom'
  const [customStart, setCustomStart] = useState(() => {
    const d = new Date();
    d.setHours(d.getHours() - 1);
    return d.toISOString().slice(0, 16);
  });
  const [customEnd, setCustomEnd] = useState(() => {
    return new Date().toISOString().slice(0, 16);
  });
  const [selectedCameraFilter, setSelectedCameraFilter] = useState('all');
  const [selectedStatusFilter, setSelectedStatusFilter] = useState('all');
  const [selectedTypeFilter, setSelectedTypeFilter] = useState('all');
  const [pageSize, setPageSize] = useState(25);
  const [currentPage, setCurrentPage] = useState(1);
  const [exportNotice, setExportNotice] = useState(null);
  const [isExporting, setIsExporting] = useState(false);
  const [error, setError] = useState(null);

  // Dynamic View Grid slots (array of stream IDs e.g. ['mgptz', 'exit_gate'])
  const [activeSlots, setActiveSlots] = useState(() => {
    try {
      const saved = localStorage.getItem('vehicle_tracker_view_slots');
      if (saved) return JSON.parse(saved);
    } catch { }
    return ['mgptz', 'mg_outside', 'exit_gate', 'egtmp'];
  });

  // Live stream HUD overlay toggle (ON = draw zones/bboxes/plates, OFF = raw clean video to cut CPU draw load)
  const [hudEnabled, setHudEnabled] = useState(() => {
    try {
      const saved = localStorage.getItem('vehicle_tracker_hud_enabled');
      if (saved !== null) return saved === '1' || saved === 'true';
    } catch { }
    return true;
  });
  const toggleHud = useCallback(() => {
    setHudEnabled(prev => {
      const next = !prev;
      try { localStorage.setItem('vehicle_tracker_hud_enabled', next ? '1' : '0'); } catch { }
      return next;
    });
  }, []);


  // Modals
  const [fullscreenStream, setFullscreenStream] = useState(null);
  const [selectedSightingModal, setSelectedSightingModal] = useState(null);
  const [vehicleCounts, setVehicleCounts] = useState(null);
  const [vcRange, setVcRange] = useState('today');
  const [vcCustomStart, setVcCustomStart] = useState(() => {
    const d = new Date(Date.now() - 86400000);
    return d.toISOString().slice(0, 16);
  });
  const [vcCustomEnd, setVcCustomEnd] = useState(() => new Date().toISOString().slice(0, 16));
  const [historyScope, setHistoryScope] = useState(null);
  const [ambulanceData, setAmbulanceData] = useState(null);
  const [ambHours, setAmbHours] = useState('24');
  const [dispatchAmbulance, setDispatchAmbulance] = useState(null);
  const [overcrowdingData, setOvercrowdingData] = useState(null);
  const [crowdRange, setCrowdRange] = useState('168');
  const [crowdStreamFilter, setCrowdStreamFilter] = useState('all');
  const [selectedCrowdModal, setSelectedCrowdModal] = useState(null);
  const [crowdLoading, setCrowdLoading] = useState(true);
  const [longStayData, setLongStayData] = useState(null);
  const [alertsData, setAlertsData] = useState(null);
  const [zoneData, setZoneData] = useState(null);
  const [speedData, setSpeedData] = useState(null);
  const [complianceTab, setComplianceTab] = useState('long_stay');
  const [popups, setPopups] = useState([]);
  const [popupHistory, setPopupHistory] = useState([]);
  const [unreadPopups, setUnreadPopups] = useState(0);
  const [soundEnabled, setSoundEnabled] = useState(() => {
    try { return localStorage.getItem('vt_alert_sound') !== '0'; } catch { return true; }
  });
  const [longStayDays, setLongStayDays] = useState('1');
  const prevLongStayDaysRef = useRef('1');
  const [longStayMinFilter, setLongStayMinFilter] = useState('cam');
  const [longStayStatus, setLongStayStatus] = useState('on_site');
  const [longStayPage, setLongStayPage] = useState(1);
  const [longStayPageSize, setLongStayPageSize] = useState(25);
  const [longStaySearch, setLongStaySearch] = useState('');
  const handleSetLongStayDays = useCallback((v) => { if (v !== 'custom') setLongStayPage(1); setLongStayDays(v); }, []);
  const handleSetLongStayMinFilter = useCallback((v) => { if (v !== 'custom') setLongStayPage(1); setLongStayMinFilter(v); }, []);
  const handleSetLongStayStatus = useCallback((v) => { setLongStayPage(1); setLongStayStatus(v); }, []);
  const handleSetLongStayPageSize = useCallback((sz) => { setLongStayPage(1); setLongStayPageSize(sz); }, []);
  const handleSetLongStaySearch = useCallback((q) => { setLongStayPage(1); setLongStaySearch(q); }, []);

  const [zoneDays, setZoneDays] = useState('1');
  const prevZoneDaysRef = useRef('1');
  const [zoneStatus, setZoneStatus] = useState('all');
  const [zonePage, setZonePage] = useState(1);
  const [zoneSearch, setZoneSearch] = useState('');
  const [speedDays, setSpeedDays] = useState('1');
  const prevSpeedDaysRef = useRef('1');
  const [speedStatus, setSpeedStatus] = useState('all');
  const [speedPage, setSpeedPage] = useState(1);
  const [speedSearch, setSpeedSearch] = useState('');
  const [alertPageSize, setAlertPageSize] = useState(10);
  const [zoneLoading, setZoneLoading] = useState(false);
  const [speedLoading, setSpeedLoading] = useState(false);

  const [watchlistData, setWatchlistData] = useState(null);
  const [wlTab, setWlTab] = useState('notify');
  const [wlEventsData, setWlEventsData] = useState(null);
  const [wlLiveData, setWlLiveData] = useState(null);
  const [wlHistType, setWlHistType] = useState('all');
  const [wlHistStatus, setWlHistStatus] = useState('all');
  const [wlHistDays, setWlHistDays] = useState('7');
  const prevWlHistDaysRef = useRef('7');
  const [wlHistPage, setWlHistPage] = useState(1);
  const [wlHistPageSize, setWlHistPageSize] = useState(15);
  const [wlHistSearch, setWlHistSearch] = useState('');
  const [wlLoading, setWlLoading] = useState(false);
  const [wlEventsLoading, setWlEventsLoading] = useState(false);

  const handleSetWlHistType = useCallback((v) => { setWlHistPage(1); setWlHistType(v); }, []);
  const handleSetWlHistStatus = useCallback((v) => { setWlHistPage(1); setWlHistStatus(v); }, []);
  const handleSetWlHistDays = useCallback((v) => { if (v !== 'custom') setWlHistPage(1); setWlHistDays(v); }, []);
  const handleSetWlHistPageSize = useCallback((sz) => { setWlHistPage(1); setWlHistPageSize(sz); }, []);
  const handleSetWlHistSearch = useCallback((q) => { setWlHistPage(1); setWlHistSearch(q); }, []);

  const handleSetZoneDays = useCallback((v) => { if (v !== 'custom') setZonePage(1); setZoneDays(v); }, []);
  const handleSetZoneStatus = useCallback((v) => { setZonePage(1); setZoneStatus(v); }, []);
  const handleSetZoneSearch = useCallback((q) => { setZonePage(1); setZoneSearch(q); }, []);
  const handleSetSpeedDays = useCallback((v) => { if (v !== 'custom') setSpeedPage(1); setSpeedDays(v); }, []);
  const handleSetSpeedStatus = useCallback((v) => { setSpeedPage(1); setSpeedStatus(v); }, []);
  const handleSetSpeedSearch = useCallback((q) => { setSpeedPage(1); setSpeedSearch(q); }, []);
  const handleSetAlertPageSize = useCallback((sz) => { setZonePage(1); setSpeedPage(1); setAlertPageSize(sz); }, []);
  const [compLoading, setCompLoading] = useState(true);
  const [vcLoading, setVcLoading] = useState(true);
  const [jtLoading, setJtLoading] = useState(true);
  const [anLoading, setAnLoading] = useState(true);
  const [ambLoading, setAmbLoading] = useState(true);

  const handleSetTimeFilter = useCallback((v) => { setCurrentPage(1); setTimeFilter(v); }, []);
  const handleSetCameraFilter = useCallback((v) => { setCurrentPage(1); setSelectedCameraFilter(v); }, []);
  const handleSetStatusFilter = useCallback((v) => { setCurrentPage(1); setSelectedStatusFilter(v); }, []);
  const handleSetTypeFilter = useCallback((v) => { setCurrentPage(1); setSelectedTypeFilter(v); }, []);
  const handleSetPageSize = useCallback((sz) => { setCurrentPage(1); setPageSize(sz); }, []);

  const vcReqRef = useRef(0);
  const anReqRef = useRef(0);
  const jtReqRef = useRef(0);
  const jtAbortRef = useRef(null);
  const jtBgInFlightRef = useRef(false);
  const anBgInFlightRef = useRef(false);
  const stateFailStreakRef = useRef(0);
  const ambReqRef = useRef(0);
  const crowdReqRef = useRef(0);
  const compReqRef = useRef(0);
  const alReqRef = useRef(0);
  const zoneReqRef = useRef(0);
  const speedReqRef = useRef(0);
  const wlReqRef = useRef(0);
  const wlEvReqRef = useRef(0);
  const wlLiveReqRef = useRef(0);
  const pollInFlightRef = useRef(false);
  const pollTickRef = useRef(0);
  const seenPopupKeysRef = useRef(new Set());
  const baselineReadyRef = useRef({ amb: false, alerts: false, longStay: false, crowd: false, watchlist: false, mode: null });

  const devices = state?.devices || [];
  const rules = state?.rules;
  const engine = state?.engine;

  const deviceMap = useMemo(() => {
    const m = {};
    (devices || []).forEach(d => { m[d.stream] = d; });
    return m;
  }, [devices]);

  // Save viewSlots to localStorage
  const updateActiveSlots = useCallback((newSlots) => {
    setActiveSlots(newSlots);
    try {
      localStorage.setItem('vehicle_tracker_view_slots', JSON.stringify(newSlots));
    } catch { }
  }, []);

  // Presets
  const setPreset = useCallback((preset) => {
    if (preset === '1-focus') {
      updateActiveSlots(['mgptz']);
    } else if (preset === 'entry-exit') {
      updateActiveSlots(['mgptz', 'exit_gate']);
    } else if (preset === 'entry-pair') {
      updateActiveSlots(['mgptz', 'mg_outside']);
    } else if (preset === 'exit-pair') {
      updateActiveSlots(['exit_gate', 'egtmp']);
    } else if (preset === 'all-4') {
      updateActiveSlots(['mgptz', 'mg_outside', 'exit_gate', 'egtmp']);
    }
  }, [updateActiveSlots]);

  const handleSlotChange = useCallback((slotIndex, stream) => {
    const next = [...activeSlots];
    if (stream) {
      next[slotIndex] = stream;
    } else {
      next[slotIndex] = null;
    }
    updateActiveSlots(next);
  }, [activeSlots, updateActiveSlots]);

  const handleRemoveSlot = useCallback((slotIndex) => {
    if (activeSlots.length <= 1) return;
    const next = activeSlots.filter((_, idx) => idx !== slotIndex);
    updateActiveSlots(next);
  }, [activeSlots, updateActiveSlots]);

  const handleAddSlot = useCallback(() => {
    // Pick the first registered camera that is not yet visible in activeSlots
    const inUse = new Set(activeSlots.filter(Boolean));
    const nextAvailable = devices.find(d => !inUse.has(d.stream));
    const toAdd = nextAvailable ? nextAvailable.stream : (devices[0]?.stream || null);
    updateActiveSlots([...activeSlots, toAdd]);
  }, [activeSlots, devices, updateActiveSlots]);

  const handleToggleViewSlot = useCallback((stream) => {
    if (activeSlots.includes(stream)) {
      if (activeSlots.length > 1) {
        updateActiveSlots(activeSlots.filter(s => s !== stream));
      }
    } else {
      updateActiveSlots([...activeSlots, stream]);
    }
  }, [activeSlots, updateActiveSlots]);

  // Data fetching with per-section filter loading states & stale-response/cancellation guards
  const fetchAnalytics = useCallback(async (showLoader = false) => {
    if (!showLoader && anBgInFlightRef.current) return;
    const reqId = ++anReqRef.current;
    if (showLoader) setAnLoading(true);
    else anBgInFlightRef.current = true;
    try {
      const jtWindowQs = buildJourneyWindowQs(timeFilter, customStart, customEnd);
      const analyticsData = await api('/analytics?' + jtWindowQs, null, { priority: showLoader ? 'high' : 'normal' });
      if (reqId === anReqRef.current) {
        setAnalytics(analyticsData);
        if (timeFilter === 'today' && analyticsData) setTodayAnalytics(analyticsData);
      }
    } catch {
      // /analytics errors do not overwrite main connection state unless /state also fails
    } finally {
      if (!showLoader) anBgInFlightRef.current = false;
      if (reqId === anReqRef.current) setAnLoading(false);
    }
  }, [timeFilter, customStart, customEnd]);

  const fetchJourneys = useCallback(async (showLoader = false) => {
    if (!showLoader && jtBgInFlightRef.current) return;
    const reqId = ++jtReqRef.current;
    let ctrl = null;
    if (showLoader) {
      if (jtAbortRef.current) {
        try { jtAbortRef.current.abort(); } catch { }
      }
      ctrl = typeof AbortController !== 'undefined' ? new AbortController() : null;
      jtAbortRef.current = ctrl;
      setJtLoading(true);
    } else {
      jtBgInFlightRef.current = true;
    }
    try {
      const params = new URLSearchParams(buildJourneyWindowQs(timeFilter, customStart, customEnd));
      params.set('page', String(currentPage || 1));
      params.set('limit', String(pageSize || 25));
      if (debouncedSearchPlate) params.set('plate', debouncedSearchPlate);
      if (selectedCameraFilter && selectedCameraFilter !== 'all') params.set('camera', selectedCameraFilter);
      if (selectedStatusFilter && selectedStatusFilter !== 'all') params.set('status', selectedStatusFilter);
      if (selectedTypeFilter && selectedTypeFilter !== 'all') params.set('type', selectedTypeFilter);
      const journeyRes = await api('/journeys?' + params.toString(), null, {
        priority: showLoader ? 'high' : 'normal',
        timeoutMs: 30000,
        signal: ctrl?.signal || null,
      });
      if (reqId === jtReqRef.current) {
        const list = journeyRes.journeys || [];
        const total = journeyRes.pagination?.total ?? journeyRes.count ?? list.length;
        const winTotal = journeyRes.total_in_window ?? total;
        setJourneyData(list);
        setJourneyTotal(total);
        setJourneyWindowTotal(winTotal);
        setError(null);
      }
    } catch (err) {
      if (err?.isCancelled) return;
      if (reqId === jtReqRef.current && (showLoader || !err?.isTimeout)) {
        setError(err.message);
      }
    } finally {
      if (!showLoader) jtBgInFlightRef.current = false;
      if (reqId === jtReqRef.current) setJtLoading(false);
    }
  }, [timeFilter, customStart, customEnd, debouncedSearchPlate, selectedCameraFilter, selectedStatusFilter, selectedTypeFilter, currentPage, pageSize]);

  const fetchVehicleCounts = useCallback(async (showLoader = false) => {
    const reqId = ++vcReqRef.current;
    if (showLoader) setVcLoading(true);
    try {
      let vcQuery = 'hours=today';
      if (vcRange === '1h') vcQuery = 'hours=1';
      else if (vcRange === '24h') vcQuery = 'hours=24';
      else if (vcRange === '7d') vcQuery = 'hours=168';
      else if (vcRange === 'all') vcQuery = 'hours=all';
      else if (vcRange === 'custom') {
        const fMs = new Date(vcCustomStart).getTime() || 0;
        const tMs = new Date(vcCustomEnd).getTime() || Date.now();
        vcQuery = `from_ts=${fMs}&to_ts=${tMs}`;
      }
      const vcRes = await api('/vehicle-counts?' + vcQuery).catch(() => null);
      if (reqId === vcReqRef.current && vcRes) {
        setVehicleCounts(vcRes);
        if (vcRange === 'today') setTodayVehicleCounts(vcRes);
      }
    } finally {
      if (reqId === vcReqRef.current) setVcLoading(false);
    }
  }, [vcRange, vcCustomStart, vcCustomEnd]);

  const fetchAmbulances = useCallback(async (showLoader = false) => {
    const reqId = ++ambReqRef.current;
    if (showLoader) setAmbLoading(true);
    try {
      const ambHoursParam = ambHours === 'today' ? 'today' : ambHours;
      const ambRes = await api('/ambulances?hours=' + ambHoursParam).catch(() => null);
      if (reqId === ambReqRef.current && ambRes) setAmbulanceData(ambRes);
    } finally {
      if (reqId === ambReqRef.current) setAmbLoading(false);
    }
  }, [ambHours]);

  const fetchOvercrowding = useCallback(async (showLoader = false) => {
    const reqId = ++crowdReqRef.current;
    if (showLoader) setCrowdLoading(true);
    try {
      const qs = `hours=${encodeURIComponent(crowdRange)}` + (crowdStreamFilter !== 'all' ? `&stream=${encodeURIComponent(crowdStreamFilter)}` : '');
      const res = await api('/overcrowding?' + qs).catch(() => null);
      if (reqId === crowdReqRef.current && res) setOvercrowdingData(res);
    } finally {
      if (reqId === crowdReqRef.current) setCrowdLoading(false);
    }
  }, [crowdRange, crowdStreamFilter]);

  const fetchAlerts = useCallback(async () => {
    const reqId = ++alReqRef.current;
    try {
      const alRes = await api('/alerts?status=active&hours=24&limit=100', null, 12000).catch(() => null);
      if (alRes && reqId === alReqRef.current) setAlertsData(alRes);
      return alRes;
    } catch {
      return null;
    }
  }, []);

  const fetchAlertPage = useCallback(async (atype, showLoader = false) => {
    const isZone = atype === 'zone_violation';
    if (isZone) {
      if (zoneDays !== 'custom') prevZoneDaysRef.current = zoneDays || '1';
    } else {
      if (speedDays !== 'custom') prevSpeedDaysRef.current = speedDays || '1';
    }
    const activeDays = isZone
      ? (zoneDays === 'custom' ? (prevZoneDaysRef.current || '1') : (zoneDays || '1'))
      : (speedDays === 'custom' ? (prevSpeedDaysRef.current || '1') : (speedDays || '1'));
    const stVal = isZone ? zoneStatus : speedStatus;
    const pgVal = isZone ? zonePage : speedPage;
    const qVal = isZone ? zoneSearch : speedSearch;
    const reqRef = isZone ? zoneReqRef : speedReqRef;
    const setData = isZone ? setZoneData : setSpeedData;
    const setLdg = isZone ? setZoneLoading : setSpeedLoading;
    const reqId = ++reqRef.current;
    if (showLoader) setLdg(true);
    try {
      const qs = new URLSearchParams({
        type: atype,
        days: String(activeDays),
        status: String(stVal || 'all'),
        page: String(pgVal || 1),
        limit: String(alertPageSize || 10),
      });
      if (qVal && qVal.trim()) qs.set('q', qVal.trim());
      const res = await api('/alerts?' + qs.toString(), null, 15000).catch(() => null);
      if (reqId === reqRef.current && res) setData(res);
      return res;
    } finally {
      if (reqId === reqRef.current) setLdg(false);
    }
  }, [zoneDays, zoneStatus, zonePage, zoneSearch, speedDays, speedStatus, speedPage, speedSearch, alertPageSize]);

  useEffect(() => {
    if (complianceTab === 'zone_violation') {
      fetchAlertPage('zone_violation', true);
    }
  }, [complianceTab, zoneDays, zoneStatus, zonePage, zoneSearch, alertPageSize, fetchAlertPage]);

  useEffect(() => {
    if (complianceTab === 'overspeed') {
      fetchAlertPage('overspeed', true);
    }
  }, [complianceTab, speedDays, speedStatus, speedPage, speedSearch, alertPageSize, fetchAlertPage]);

  useEffect(() => {
    const maxPz = zoneData?.pagination?.total_pages;
    if (maxPz && zonePage > maxPz) setZonePage(Math.max(1, maxPz));
  }, [zoneData, zonePage]);

  useEffect(() => {
    const maxPs = speedData?.pagination?.total_pages;
    if (maxPs && speedPage > maxPs) setSpeedPage(Math.max(1, maxPs));
  }, [speedData, speedPage]);

  const fetchWatchlist = useCallback(async (showLoader = false) => {
    const reqId = ++wlReqRef.current;
    if (showLoader) setWlLoading(true);
    try {
      const res = await api('/watchlist', null, 12000).catch(() => null);
      if (reqId === wlReqRef.current && res) setWatchlistData(res);
      return res;
    } finally {
      if (reqId === wlReqRef.current) setWlLoading(false);
    }
  }, []);

  const fetchWatchlistLive = useCallback(async () => {
    const reqId = ++wlLiveReqRef.current;
    try {
      const res = await api('/watchlist/events?days=1&limit=30', null, 12000).catch(() => null);
      if (reqId === wlLiveReqRef.current && res) setWlLiveData(res);
      return res;
    } catch {
      return null;
    }
  }, []);

  const fetchWatchlistHistory = useCallback(async (showLoader = false) => {
    if (wlHistDays !== 'custom') prevWlHistDaysRef.current = wlHistDays || '7';
    const activeDays = wlHistDays === 'custom' ? (prevWlHistDaysRef.current || '7') : (wlHistDays || '7');
    const reqId = ++wlEvReqRef.current;
    if (showLoader) setWlEventsLoading(true);
    try {
      const qs = new URLSearchParams({
        list_type: String(wlHistType || 'all'),
        status: String(wlHistStatus || 'all'),
        days: String(activeDays),
        page: String(wlHistPage || 1),
        limit: String(wlHistPageSize || 15),
      });
      if (wlHistSearch && wlHistSearch.trim()) qs.set('q', wlHistSearch.trim());
      const res = await api('/watchlist/events?' + qs.toString(), null, 15000).catch(() => null);
      if (reqId === wlEvReqRef.current && res) setWlEventsData(res);
      return res;
    } finally {
      if (reqId === wlEvReqRef.current) setWlEventsLoading(false);
    }
  }, [wlHistType, wlHistStatus, wlHistDays, wlHistPage, wlHistPageSize, wlHistSearch]);

  useEffect(() => {
    fetchWatchlistHistory(true);
  }, [wlTab, wlHistType, wlHistStatus, wlHistDays, wlHistPage, wlHistPageSize, wlHistSearch, fetchWatchlistHistory]);

  useEffect(() => {
    const maxPw = wlEventsData?.pagination?.total_pages;
    if (maxPw && wlHistPage > maxPw) setWlHistPage(Math.max(1, maxPw));
  }, [wlEventsData, wlHistPage]);

  const handleSaveWatchlistVehicle = useCallback(async (payload) => {
    const res = await api('/watchlist', payload);
    if (res?.items) {
      setWatchlistData({ items: res.items, counts: res.counts });
    } else {
      fetchWatchlist(false);
    }
    return res;
  }, [fetchWatchlist]);

  const handleToggleWatchlistVehicle = useCallback(async (id, enabled) => {
    const res = await api('/watchlist/toggle', { id, enabled });
    if (res?.items) {
      setWatchlistData({ items: res.items, counts: res.counts });
    } else {
      fetchWatchlist(false);
    }
  }, [fetchWatchlist]);

  const handleDeleteWatchlistVehicle = useCallback(async (id) => {
    const res = await api('/watchlist/delete', { id });
    if (res?.items) {
      setWatchlistData({ items: res.items, counts: res.counts });
    } else {
      fetchWatchlist(false);
    }
  }, [fetchWatchlist]);

  const fetchCompliance = useCallback(async (showLoader = false, includeAlerts = true) => {
    const reqId = ++compReqRef.current;
    if (showLoader) setCompLoading(true);
    try {
      if (longStayDays !== 'custom') prevLongStayDaysRef.current = longStayDays || '1';
      const activeDays = longStayDays === 'custom' ? (prevLongStayDaysRef.current || '1') : (longStayDays || '1');
      const qs = new URLSearchParams({
        days: String(activeDays),
        status: String(longStayStatus || 'on_site'),
        page: String(longStayPage || 1),
        limit: String(longStayPageSize || 25),
      });
      if (longStayMinFilter && longStayMinFilter !== 'cam' && longStayMinFilter !== 'custom') {
        qs.set('min_minutes', String(longStayMinFilter));
      }
      if (longStaySearch && longStaySearch.trim()) {
        qs.set('q', longStaySearch.trim());
      }
      const lsPromise = api('/long-stay?' + qs.toString(), null, 20000).catch(() => null);
      const [lsRes] = await Promise.all([
        lsPromise,
        includeAlerts ? fetchAlerts() : Promise.resolve(null),
      ]);
      if (reqId === compReqRef.current && lsRes) {
        setLongStayData(lsRes);
      }
    } finally {
      if (reqId === compReqRef.current) setCompLoading(false);
    }
  }, [longStayDays, longStayMinFilter, longStayStatus, longStayPage, longStayPageSize, longStaySearch, fetchAlerts]);

  useEffect(() => {
    const maxP = longStayData?.pagination?.total_pages;
    if (maxP && longStayPage > maxP) {
      setLongStayPage(Math.max(1, maxP));
    }
  }, [longStayData, longStayPage]);

  const handleResolveAlert = useCallback(async (payload) => {
    try {
      if (payload?.alert_type === 'overcrowding') {
        if (payload?.id) {
          setOvercrowdingData(prev => prev ? {
            ...prev,
            active_count: Math.max(0, (prev.events || []).filter(e => e.id !== payload.id && e.status === 'active').length),
            events: (prev.events || []).filter(e => e.id !== payload.id),
          } : prev);
        }
        await api('/overcrowding/resolve', payload);
        fetchOvercrowding(false);
      } else {
        if (payload?.alert_type === 'standing' && payload?.id) {
          setAlertsData(prev => prev ? {
            ...prev,
            alerts: (prev.alerts || []).filter(a => a.id !== payload.id),
          } : prev);
        } else if ((payload?.alert_type === 'watchlist_notify' || payload?.alert_type === 'watchlist_blocked') && payload?.id) {
          const nextSt = payload.status === 'resolved' ? 'resolved' : 'cleared';
          setWlLiveData(prev => prev ? {
            ...prev,
            events: (prev.events || []).map(a => a.id === payload.id ? { ...a, status: nextSt } : a),
          } : prev);
          setWlEventsData(prev => prev ? {
            ...prev,
            events: (prev.events || []).map(a => a.id === payload.id ? { ...a, status: nextSt } : a),
          } : prev);
          await api('/alerts/resolve', payload);
          fetchWatchlistLive();
          if (wlTab === 'history') fetchWatchlistHistory(false);
          return;
        } else if ((payload?.alert_type === 'zone_violation' || payload?.alert_type === 'overspeed') && payload?.id) {
          const nextSt = payload.status === 'resolved' ? 'resolved' : 'cleared';
          setAlertsData(prev => prev ? {
            ...prev,
            alerts: (prev.alerts || []).filter(a => a.id !== payload.id),
          } : prev);
          const updater = payload.alert_type === 'zone_violation' ? setZoneData : setSpeedData;
          updater(prev => prev ? {
            ...prev,
            alerts: (prev.alerts || []).map(a => a.id === payload.id ? { ...a, status: nextSt } : a),
          } : prev);
        }
        await api('/alerts/resolve', payload);
        if (complianceTab === 'zone_violation' || complianceTab === 'overspeed') {
          fetchAlertPage(complianceTab, false);
        }
        fetchCompliance(false, true);
      }
    } catch (err) {
      console.error('Resolve alert error:', err);
    }
  }, [fetchCompliance, fetchOvercrowding, complianceTab, fetchAlertPage]);

  const fetchTodayKpis = useCallback(async () => {
    try {
      const needAn = timeFilter !== 'today';
      const needVc = vcRange !== 'today';
      if (!needAn && !needVc) return;
      const [todayAn, todayVc] = await Promise.all([
        needAn ? api('/analytics?hours=today').catch(() => null) : Promise.resolve(null),
        needVc ? api('/vehicle-counts?hours=today').catch(() => null) : Promise.resolve(null),
      ]);
      if (todayAn) setTodayAnalytics(todayAn);
      if (todayVc) setTodayVehicleCounts(todayVc);
    } catch { }
  }, [timeFilter, vcRange]);

  const pollAll = useCallback(async (showLoaders = false, forceAll = false) => {
    const isBgTick = !showLoaders && !forceAll;
    if (isBgTick && typeof document !== 'undefined' && document.hidden) return;
    if (isBgTick && pollInFlightRef.current) return;
    if (isBgTick) pollInFlightRef.current = true;
    try {
      const tick = isBgTick ? (++pollTickRef.current) : 0;
      const isJtVeryHeavy = (timeFilter === '7d' || timeFilter === 'custom');
      const isJtMedHeavy = (timeFilter === 'today' || timeFilter === '24h' || timeFilter === '12h');
      const isVcHeavy = (vcRange === '7d' || vcRange === 'all' || vcRange === 'custom');
      const isAmbHeavy = (String(ambHours) === '168');

      // Apply fast /state immediately so camera/rule edits reflect without waiting on heavy historical analytics
      const statePromise = api('/state', null, { priority: 'high', timeoutMs: 15000 })
        .then(stateData => {
          stateFailStreakRef.current = 0;
          if (stateData?.feed_mode) setFeedSource(stateData.feed_mode);
          setState(stateData);
          setError(null);
          return stateData;
        })
        .catch(err => {
          if (err?.isCancelled) return null;
          stateFailStreakRef.current += 1;
          if (!isBgTick || stateFailStreakRef.current >= 2) {
            setError(err.message);
          }
          return null;
        });

      const tasks = [statePromise, fetchTodayKpis(), fetchOvercrowding(showLoaders)];
      if (!isBgTick || (tick % 2 === 0)) tasks.push(fetchAlerts(), fetchWatchlistLive());
      if (!isBgTick || (tick % 4 === 0)) tasks.push(fetchWatchlist(showLoaders));
      if ((!isBgTick || (tick % 2 === 1)) && wlTab === 'history') tasks.push(fetchWatchlistHistory(showLoaders));
      if (!isBgTick || (!isJtVeryHeavy && !isJtMedHeavy && (tick % 2 === 0)) || (isJtMedHeavy && (tick % 4 === 0)) || (isJtVeryHeavy && (tick % 8 === 0))) {
        tasks.push(fetchAnalytics(showLoaders), fetchJourneys(showLoaders));
      }
      if (!isBgTick || (!isVcHeavy && (tick % 2 === 0)) || (isVcHeavy && (tick % 8 === 0))) {
        tasks.push(fetchVehicleCounts(showLoaders));
      }
      if (!isBgTick || (!isAmbHeavy && (tick % 2 === 1)) || (isAmbHeavy && (tick % 8 === 0))) {
        tasks.push(fetchAmbulances(showLoaders));
      }
      if (!isBgTick || (tick % 2 === 1)) {
        if (!isBgTick || complianceTab === 'long_stay') {
          tasks.push(fetchCompliance(showLoaders, false));
        }
        if (complianceTab === 'zone_violation' || complianceTab === 'overspeed') {
          tasks.push(fetchAlertPage(complianceTab, showLoaders));
        }
      }

      await Promise.allSettled(tasks);
    } catch (err) {
      setError(err.message);
    } finally {
      if (isBgTick) pollInFlightRef.current = false;
    }
  }, [fetchAlerts, fetchWatchlist, fetchWatchlistLive, fetchWatchlistHistory, wlTab, fetchTodayKpis, fetchOvercrowding, fetchAnalytics, fetchJourneys, fetchVehicleCounts, fetchAmbulances, fetchCompliance, fetchAlertPage, complianceTab, timeFilter, vcRange, ambHours]);

  const loadState = useCallback(() => pollAll(false, true), [pollAll]);

  const toggleAlertSound = useCallback(() => {
    setSoundEnabled(prev => {
      const next = !prev;
      try { localStorage.setItem('vt_alert_sound', next ? '1' : '0'); } catch { }
      if (next) playAlertChime('emergency');
      return next;
    });
  }, []);

  const dismissPopup = useCallback((key) => {
    setPopups(prev => prev.filter(p => p.key !== key));
  }, []);

  const clearAllPopups = useCallback(() => {
    setPopups([]);
  }, []);

  const enqueuePopup = useCallback((item) => {
    const seen = seenPopupKeysRef.current;
    if (seen.has(item.key) || (item.altKey && seen.has(item.altKey))) return;
    seen.add(item.key);
    if (item.altKey) seen.add(item.altKey);
    if (seen.size > 1200) {
      const dropList = Array.from(seen).slice(0, 300);
      dropList.forEach(k => seen.delete(k));
    }
    setPopups(prev => [item, ...prev.filter(p => p.key !== item.key)].slice(0, 12));
    setPopupHistory(prev => [item, ...prev.filter(p => p.key !== item.key)].slice(0, 40));
    setUnreadPopups(n => n + 1);
    if (soundEnabled) playAlertChime(item.severity);
  }, [soundEnabled]);

  const handleInspectPopup = useCallback((p) => {
    if (p.section === 'ambulance') {
      document.getElementById('ambulance-registry-section')?.scrollIntoView({ behavior: 'smooth' });
      return;
    }
    if (p.section === 'watchlist') {
      setWlTab('history');
      document.getElementById('vehicle-watchlist-section')?.scrollIntoView({ behavior: 'smooth' });
      return;
    }
    if (p.tabTarget) setComplianceTab(p.tabTarget);
    document.getElementById('compliance-alerts-section')?.scrollIntoView({ behavior: 'smooth' });
  }, []);

  useEffect(() => {
    if (feedSource && baselineReadyRef.current.mode && baselineReadyRef.current.mode !== feedSource) {
      baselineReadyRef.current = { amb: false, alerts: false, longStay: false, crowd: false, watchlist: false, mode: feedSource };
      seenPopupKeysRef.current.clear();
    } else if (feedSource && !baselineReadyRef.current.mode) {
      baselineReadyRef.current.mode = feedSource;
    }
  }, [feedSource]);

  useEffect(() => {
    const rows = ambulanceData?.ambulances;
    if (!Array.isArray(rows)) return;
    if (!baselineReadyRef.current.amb) {
      rows.forEach(a => {
        seenPopupKeysRef.current.add(`amb:${a.id}`);
        if (a.plate) seenPopupKeysRef.current.add(`amb_p:${a.plate}:${a.first_at || ''}`);
      });
      baselineReadyRef.current.amb = true;
      return;
    }
    const cutoff = Date.now() - 20 * 60000;
    rows.forEach(a => {
      if (a.status !== 'on_site') return;
      const evTs = Number(a.entry?.at || a.first_at || 0);
      if (evTs && evTs < cutoff) return;
      const plateDisp = a.plate || 'Unplated Ambulance';
      const camName = a.entry?.device || a.cameras?.[0]?.name || 'Gate Camera';
      enqueuePopup({
        key: `amb:${a.id}`,
        altKey: a.plate ? `amb_p:${a.plate}:${a.first_at || ''}` : null,
        severity: 'emergency',
        badgeText: '🚑 AMBULANCE ENTERED',
        badgeBg: '#e0f2fe',
        badgeColor: '#0369a1',
        badgeBorder: '#7dd3fc',
        title: `${plateDisp} Entered Premises`,
        message: `Detected on ${camName}${a.reads ? ` • ${a.reads} read(s)` : ''}`,
        plate: a.plate || '',
        ts: evTs || Date.now(),
        section: 'ambulance',
        photo_url: a.photo_url || null,
        emailPayload: buildAmbulancePopupDispatch(a),
        sightingModal: a.photo_url ? {
          id: a.entry_sighting_id || a.id,
          stream: a.entry?.stream,
          plate: a.plate || 'UNPLATED',
          ts: evTs || Date.now(),
          photo_url: a.photo_url,
          plate_url: a.plate_url || null,
          vehicle_type: 'ambulance',
        } : null,
        expiresAt: Date.now() + 20000,
      });
    });
  }, [ambulanceData, enqueuePopup]);

  useEffect(() => {
    const items = alertsData?.alerts;
    if (!Array.isArray(items)) return;
    const activeAlertKeys = new Set(
      items
        .filter(a => a.status === 'active' && a.alert_type !== 'long_stay')
        .map(a => `al:${a.id}`)
    );
    setPopups(prev => prev.filter(p => !String(p.key).startsWith('ls:') && (!String(p.key).startsWith('al:') || activeAlertKeys.has(p.key))));
    if (!baselineReadyRef.current.alerts) {
      const freshBootCutoff = Date.now() - 5 * 60000;
      const showcasedTypes = new Set();
      items.forEach(a => {
        const atype = a.alert_type || 'standing';
        if (atype === 'long_stay') return;
        const trigTs = Number(a.triggered_at || a.started_at || 0);
        const isFirstOfType = a.status === 'active' && !showcasedTypes.has(atype);
        const isFreshActive = a.status === 'active' && trigTs && trigTs >= freshBootCutoff;
        if (isFirstOfType || isFreshActive) {
          showcasedTypes.add(atype);
          return;
        }
        seenPopupKeysRef.current.add(`al:${a.id}`);
      });
      baselineReadyRef.current.alerts = true;
    }
    const cutoff = Date.now() - 24 * 3600000;
    items.forEach(a => {
      if (a.status !== 'active' || a.alert_type === 'long_stay') return;
      const trigTs = Number(a.triggered_at || a.started_at || 0);
      if (trigTs && trigTs < cutoff) return;
      const det = a.details || {};
      const vType = String(a.vehicle_type || 'car').toUpperCase();
      let meta;
      if (a.alert_type === 'zone_violation') {
        const zName = det.zone_name || 'Reserved Zone';
        const allowedStr = (det.allowed_types || []).map(x => String(x).toUpperCase()).join('/') || 'RESERVED';
        meta = {
          key: `al:${a.id}`,
          severity: 'critical',
          badgeText: '🚧 WRONG VEHICLE PARKED',
          badgeBg: '#fef2f2',
          badgeColor: '#b91c1c',
          badgeBorder: '#fca5a5',
          title: `${vType} parked in ${zName}`,
          message: `Allowed: ${allowedStr} ONLY • ${a.camera_name} (${formatDurationSecs(det.elapsed_sec, a.measured_val)})`,
          tabTarget: 'zone_violation',
          resolvePayload: { id: a.id, status: 'resolved' },
          resolveLabel: 'Clear',
        };
      } else if (a.alert_type === 'overspeed') {
        meta = {
          key: `al:${a.id}`,
          severity: 'critical',
          badgeText: '🚨 SPEED VIOLATION',
          badgeBg: '#fee2e2',
          badgeColor: '#b91c1c',
          badgeBorder: '#fca5a5',
          title: `${Number(a.peak_val || a.measured_val || 0).toFixed(1)} km/h (Limit ${Number(a.limit_val || 20).toFixed(0)})`,
          message: `${vType} speeding on ${a.camera_name}`,
          tabTarget: 'overspeed',
          resolvePayload: { id: a.id, status: 'resolved' },
          resolveLabel: 'Dismiss',
        };
      } else {
        meta = {
          key: `al:${a.id}`,
          severity: 'high',
          badgeText: '⏸️ STANDING TOO LONG',
          badgeBg: '#ffedd5',
          badgeColor: '#c2410c',
          badgeBorder: '#fdba74',
          title: `${vType} Standing > ${formatMinsLabel(a.limit_val)}`,
          message: `Stationary on ${a.camera_name} for ${formatMinsLabel(a.measured_val)}`,
          tabTarget: 'standing',
          resolvePayload: { id: a.id, status: 'resolved' },
          resolveLabel: 'Clear',
        };
      }
      enqueuePopup({
        ...meta,
        plate: a.plate || '',
        ts: trigTs || Date.now(),
        photo_url: a.photo_url || null,
        emailPayload: buildViolationDispatchPayload(a, rules),
        sightingModal: a.photo_url ? {
          id: a.id,
          source: 'alert',
          track_id: det.track_id,
          stream: a.stream,
          plate: a.plate || 'UNPLATED',
          ts: a.triggered_at,
          photo_url: a.photo_url,
          plate_url: a.plate_url,
          vehicle_type: a.vehicle_type,
        } : null,
        expiresAt: Date.now() + ((a.alert_type === 'zone_violation' || a.alert_type === 'overspeed') ? 25000 : 18000),
      });
    });
  }, [alertsData, rules, enqueuePopup]);

  useEffect(() => {
    const rows = wlLiveData?.events;
    if (!Array.isArray(rows)) return;
    const activeWlKeys = new Set(
      rows
        .filter(a => a.status === 'active')
        .map(a => `wl:${a.id}`)
    );
    setPopups(prev => prev.filter(p => !String(p.key).startsWith('wl:') || activeWlKeys.has(p.key)));
    if (!baselineReadyRef.current.watchlist) {
      const freshCutoff = Date.now() - 2 * 60000;
      rows.forEach(a => {
        const trigTs = Number(a.triggered_at || a.started_at || 0);
        if (a.status !== 'active' || !trigTs || trigTs < freshCutoff) {
          seenPopupKeysRef.current.add(`wl:${a.id}`);
        }
      });
      baselineReadyRef.current.watchlist = true;
    }
    let hasFreshHit = false;
    const cutoff = Date.now() - 20 * 60000;
    rows.forEach(a => {
      if (a.status !== 'active') return;
      const trigTs = Number(a.triggered_at || a.started_at || 0);
      if (trigTs && trigTs < cutoff) return;
      const popupKey = `wl:${a.id}`;
      if (!seenPopupKeysRef.current.has(popupKey)) hasFreshHit = true;
      const det = a.details || {};
      const isBlk = a.alert_type === 'watchlist_blocked';
      const person = String(det.person_name || '').trim();
      const reason = String(det.reason || '').trim();
      enqueuePopup({
        key: popupKey,
        severity: isBlk ? 'blocked' : 'vip',
        badgeText: isBlk ? '🚫 BLOCKED / BANNED VEHICLE' : '⭐ VIP / PRIORITY ARRIVAL',
        badgeBg: isBlk ? '#fef2f2' : '#ecfdf5',
        badgeColor: isBlk ? '#b91c1c' : '#047857',
        badgeBorder: isBlk ? '#fca5a5' : '#6ee7b7',
        title: isBlk
          ? `${a.plate || 'Vehicle'}${person ? ` — ${person}` : ' — Blocked Vehicle'}`
          : `${a.plate || 'Vehicle'}${person ? ` — ${person}` : ' — Priority Notify'}`,
        message: `${reason ? `${reason} • ` : ''}${isBlk ? 'Detected at' : 'Arrived at'} ${a.camera_name || a.stream}`,
        plate: a.plate || '',
        ts: trigTs || Date.now(),
        section: 'watchlist',
        photo_url: a.photo_url || null,
        emailPayload: buildViolationDispatchPayload(a, rules),
        resolvePayload: { id: a.id, alert_type: a.alert_type, status: 'resolved' },
        resolveLabel: 'Acknowledge',
        sightingModal: a.photo_url ? {
          id: a.id,
          source: 'alert',
          stream: a.stream,
          plate: a.plate || 'UNPLATED',
          ts: a.triggered_at,
          photo_url: a.photo_url,
          plate_url: a.plate_url,
          vehicle_type: a.vehicle_type,
        } : null,
        expiresAt: Date.now() + (isBlk ? 35000 : 30000),
      });
    });
    if (hasFreshHit) {
      fetchWatchlist(false);
      if (wlTab === 'history') fetchWatchlistHistory(false);
    }
  }, [wlLiveData, rules, enqueuePopup, fetchWatchlist, fetchWatchlistHistory, wlTab]);


  useEffect(() => {
    const rows = overcrowdingData?.events;
    if (!Array.isArray(rows)) return;
    const activeIds = new Set(rows.filter(e => e.status === 'active').map(e => `crowd:${e.id}`));
    setPopups(prev => prev.filter(p => !String(p.key).startsWith('crowd:') || activeIds.has(p.key)));
    if (!baselineReadyRef.current.crowd) {
      const firstActive = rows.find(e => e.status === 'active');
      rows.forEach(ev => {
        if (ev.status !== 'active' || (firstActive && ev.id !== firstActive.id)) {
          seenPopupKeysRef.current.add(`crowd:${ev.id}`);
        }
      });
      baselineReadyRef.current.crowd = true;
    }
    const cutoff = Date.now() - 24 * 3600000;
    rows.forEach(ev => {
      if (ev.status !== 'active') return;
      if (ev.ts && Number(ev.ts) < cutoff) return;
      const camName = ev.camera_name || ev.stream;
      const bd = ev.breakdown || {};
      const shownCount = Math.max(ev.peak_count || 0, ev.vehicle_count || 0);
      enqueuePopup({
        key: `crowd:${ev.id}`,
        severity: 'critical',
        badgeText: '🚦 OVERCROWDING ALERT',
        badgeBg: '#fef2f2',
        badgeColor: '#b91c1c',
        badgeBorder: '#fca5a5',
        title: `${shownCount} Vehicles Detected (Limit > ${ev.threshold})`,
        message: `${camName} • 🚗 ${bd.car || 0} • 🏍️ ${bd.bike || 0} • 🛺 ${bd.auto || 0} • 🚑 ${bd.ambulance || 0}`,
        plate: '',
        ts: ev.ts || Date.now(),
        tabTarget: 'overcrowding',
        photo_url: ev.photo_url || null,
        emailPayload: buildCrowdDispatchPayload(ev),
        crowdModal: ev,
        resolvePayload: { id: ev.id, alert_type: 'overcrowding', stream: ev.stream, status: 'resolved' },
        resolveLabel: 'Clear',
        expiresAt: Date.now() + 25000,
      });
    });
  }, [overcrowdingData, enqueuePopup]);

  const handleToggleFeedSource = async () => {
    const nextMode = feedSource === 'demo' ? 'live' : 'demo';
    try {
      const res = await api('/feed-source', { mode: nextMode });
      if (res?.mode) {
        setFeedSource(res.mode);
        pollAll(true);
      }
    } catch (e) {
      console.error("Toggle feed source error:", e);
    }
  };

  const pollSilentRef = useRef(null);
  useEffect(() => {
    pollSilentRef.current = () => pollAll(false);
  }, [pollAll]);

  useEffect(() => {
    pollAll(true);
    const iv = setInterval(() => {
      if (pollSilentRef.current) pollSilentRef.current();
    }, POLL_INTERVAL);
    return () => clearInterval(iv);
  }, []);

  const anMountRef = useRef(false);
  useEffect(() => {
    if (!anMountRef.current) { anMountRef.current = true; return; }
    fetchAnalytics(true);
  }, [fetchAnalytics]);

  const jtMountRef = useRef(false);
  useEffect(() => {
    if (!jtMountRef.current) { jtMountRef.current = true; return; }
    fetchJourneys(true);
  }, [fetchJourneys]);

  const vcMountRef = useRef(false);
  useEffect(() => {
    if (!vcMountRef.current) { vcMountRef.current = true; return; }
    fetchVehicleCounts(true);
  }, [fetchVehicleCounts]);

  const ambMountRef = useRef(false);
  useEffect(() => {
    if (!ambMountRef.current) { ambMountRef.current = true; return; }
    fetchAmbulances(true);
  }, [fetchAmbulances]);

  const compMountRef = useRef(false);
  useEffect(() => {
    if (!compMountRef.current) { compMountRef.current = true; return; }
    if (complianceTab === 'long_stay' && longStayMinFilter !== 'custom') fetchCompliance(true, false);
  }, [complianceTab, fetchCompliance, longStayMinFilter]);

  const crowdMountRef = useRef(false);
  useEffect(() => {
    if (!crowdMountRef.current) { crowdMountRef.current = true; return; }
    fetchOvercrowding(true);
  }, [fetchOvercrowding]);

  const handleClearOvercrowding = useCallback(async () => {
    if (!window.confirm('Clear recorded vehicle overcrowding trigger events?')) return;
    await api('/overcrowding/clear', { stream: crowdStreamFilter === 'all' ? null : crowdStreamFilter });
    fetchOvercrowding(true);
  }, [crowdStreamFilter, fetchOvercrowding]);

  const handleToggleCameraEnabled = useCallback(async (stream, nextEnabled) => {
    if (!stream) return;
    try {
      const res = await api('/devices/toggle', { stream, enabled: Boolean(nextEnabled) });
      if (res?.devices) {
        setState(prev => (prev ? { ...prev, devices: res.devices } : prev));
      }
      loadState();
    } catch (err) {
      setError(err?.message || 'Failed to toggle camera stream');
    }
  }, [loadState]);

  // Download ONLY the filtered list matching current server filters
  const handleExportExcel = async () => {
    if (!journeyTotal) {
      alert('No vehicle journeys match the selected criteria to export.');
      return;
    }
    setIsExporting(true);
    try {
      const apiOrigin = window.location.port === '8190' ? 'http://124.123.89.162:31016' : window.location.origin;
      let rowsToExport = journeyData;
      if (journeyData.length < journeyTotal) {
        const params = new URLSearchParams(buildJourneyWindowQs(timeFilter, customStart, customEnd));
        params.set('limit', '50000');
        if (debouncedSearchPlate) params.set('plate', debouncedSearchPlate);
        if (selectedCameraFilter && selectedCameraFilter !== 'all') params.set('camera', selectedCameraFilter);
        if (selectedStatusFilter && selectedStatusFilter !== 'all') params.set('status', selectedStatusFilter);
        if (selectedTypeFilter && selectedTypeFilter !== 'all') params.set('type', selectedTypeFilter);
        const fullRes = await api('/journeys?' + params.toString(), null, { priority: 'high', timeoutMs: 45000 });
        rowsToExport = fullRes.journeys || [];
      }
      if (!rowsToExport.length) {
        alert('No vehicle journeys match the selected criteria to export.');
        return;
      }

      exportJourneysToExcel({
        journeys: rowsToExport,
        apiOrigin
      });

      setExportNotice(`✅ Downloaded Excel: ${rowsToExport.length} filtered vehicles!`);
      setTimeout(() => setExportNotice(null), 4000);
    } catch (err) {
      alert('Error exporting Excel: ' + err.message);
    } finally {
      setIsExporting(false);
    }
  };

  const handleClearFilters = () => {
    setCurrentPage(1);
    setSelectedCameraFilter('all');
    setSelectedStatusFilter('all');
    setSelectedTypeFilter('all');
    setSearchPlate('');
    setDebouncedSearchPlate('');
    setTimeFilter('1h');
  };

  const safeJourneyPage = Math.min(currentPage, Math.max(1, Math.ceil(journeyTotal / pageSize)));

  // Dynamic video height and grid template columns based on number of active camera slots
  const slotCount = activeSlots.length;
  let gridColumns = `repeat(auto-fit, minmax(280px, 1fr))`;
  let videoHeight = 220;

  if (slotCount === 1) {
    gridColumns = '1fr';
    videoHeight = 440; // Full enlargement when viewing only 1 camera
  } else if (slotCount === 2) {
    gridColumns = 'repeat(2, 1fr)';
    videoHeight = 330; // Medium enlargement when viewing 2 side-by-side
  } else if (slotCount === 3) {
    gridColumns = 'repeat(3, 1fr)';
    videoHeight = 260;
  } else if (slotCount >= 4) {
    gridColumns = 'repeat(4, 1fr)';
    videoHeight = 220;
  }

  return (
    <div className="shell">
      {/* ── Top Bar ── */}
      <div className="topbar">
        <div className="brand">
          <div className="brand-mark">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <rect x="1" y="3" width="15" height="13" rx="2" /><polygon points="23 7 16 12 16 7" /><path d="M3 19h18" /><circle cx="7" cy="19" r="2" /><circle cx="17" cy="19" r="2" />
            </svg>
          </div>
          <div>
            <h1>Medanta Operations</h1>
            <p>Hospital AI Suite • Vehicle Journey & ANPR Engine</p>
          </div>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
          <button
            type="button"
            onClick={handleToggleFeedSource}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '7px',
              padding: '6px 14px',
              borderRadius: '8px',
              fontSize: '12px',
              fontWeight: '700',
              cursor: 'pointer',
              border: feedSource === 'demo' ? '1.5px solid #8b5cf6' : '1.5px solid #10b981',
              backgroundColor: feedSource === 'demo' ? '#f5f3ff' : '#ecfdf5',
              color: feedSource === 'demo' ? '#6d28d9' : '#047857',
              boxShadow: '0 1px 2px rgba(0,0,0,0.04)',
              transition: 'all 0.2s ease'
            }}
            title={feedSource === 'demo' ? "Currently playing Demo Recordings. Click to switch to Live RTSP Feeds." : "Currently streaming Live RTSP Feeds. Click to switch to Demo Recordings."}
          >
            <span style={{
              width: '8px',
              height: '8px',
              borderRadius: '50%',
              backgroundColor: feedSource === 'demo' ? '#7c3aed' : '#10b981',
              boxShadow: feedSource === 'demo' ? '0 0 6px #7c3aed' : '0 0 6px #10b981'
            }}></span>
            <span>{feedSource === 'demo' ? '🎬 Demo Mode (Recordings)' : '🟢 Live Feeds Active'}</span>
            <span style={{ fontSize: '10px', opacity: 0.7, textDecoration: 'underline', marginLeft: '2px' }}>
              (Switch)
            </span>
          </button>
          <AlertBellControl
            history={popupHistory}
            unreadCount={unreadPopups}
            soundEnabled={soundEnabled}
            onToggleSound={toggleAlertSound}
            onOpenMenu={() => setUnreadPopups(0)}
            onInspect={handleInspectPopup}
            onClearHistory={() => { setPopupHistory([]); setUnreadPopups(0); }}
          />
          <span className={`status-pill ${engine?.running ? 'live' : 'down'}`}>
            <span className="dot" />
            GPU ANPR Engine • {engine?.running ? 'ACTIVE' : 'OFFLINE'}
          </span>
          <span style={{ fontSize: 12, fontWeight: 700, color: engine?.running ? '#22a06e' : '#c04848' }}>
            🟢 {clockTime}
          </span>
        </div>
      </div>

      {error && <div className="notice err">⚠ Connection error: {error}</div>}
      {engine?.model_error && <div className="notice err">⚠ Model error: {engine.model_error}</div>}

      {/* ── KPI Cards (Always locked to Today's IST data regardless of section filters) ── */}
      <div className="kpis">
        <KpiCard
          label="VEHICLES TODAY"
          value={todayAnalytics?.vehicles_today ?? '—'}
          sub="Today's total visits"
          color="var(--teal)"
          infoAlign="left"
          info="Total vehicle visits recorded today (IST) across all cameras (Entry, Basement, Porch, and Exit). If the same vehicle exits or returns after 30+ minutes, it counts as a new visit."
        />
        <KpiCard
          label="ON SITE NOW"
          value={todayAnalytics?.on_site ?? '—'}
          sub="Currently in premises"
          color="var(--blue)"
          info="Vehicles currently inside hospital premises — seen by any camera within the last 45 minutes with no exit camera read yet."
        />
        <BasementInKpiCard
          vehicleCounts={todayVehicleCounts}
          loading={!todayVehicleCounts}
          info="Cars counted entering the basement today using YOLO vehicle detection (counts cars even when no license plate is readable). The subtitle shows cars counted exiting the basement today."
        />
        <KpiCard
          label="UNIQUE PLATES"
          value={todayAnalytics?.unique_plates ?? '—'}
          sub="Today's unique plates"
          color="var(--purple)"
          info="Number of distinct license plates detected today (IST). Lower than Vehicles Today when repeat vehicles (ambulances, taxis, staff cars) enter more than once in the same day."
        />
      </div>

      {/* ── Live Camera Grid Card with Dynamic Add/Remove & Auto-Enlarge ── */}
      <div className="card span12" style={{ marginBottom: 16 }}>
        {/* Head Bar */}
        <div className="head" style={{ flexWrap: 'wrap', gap: 12, padding: '14px 18px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
            <h3 style={{ margin: 0 }}>
              Live Vehicle Camera Feeds ({slotCount}-Slot Grid)
            </h3>
            <span className="badge" style={{ background: '#e3f6ef', color: '#17835c', fontSize: 9 }}>
              ⚡ Inference active on {devices.filter(d => d.enabled !== false).length} / {devices.length} cameras
            </span>
          </div>

          {/* Quick Presets & Controls */}
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
            <span style={{ fontSize: 10, fontWeight: 700, color: '#8ca0bc', textTransform: 'uppercase' }}>Presets:</span>
            <button
              className={`preset-btn ${slotCount === 1 ? 'active' : ''}`}
              onClick={() => setPreset('1-focus')}
              title="Focus on single camera in large format"
            >
              1 Feed (Large)
            </button>
            <button
              className={`preset-btn ${slotCount === 2 && activeSlots.includes('mgptz') && activeSlots.includes('exit_gate') ? 'active' : ''}`}
              onClick={() => setPreset('entry-exit')}
              title="1 Entry + 1 Exit side by side"
            >
              1 Entry + 1 Exit
            </button>
            <button
              className={`preset-btn ${slotCount === 2 && activeSlots.includes('mgptz') && activeSlots.includes('mg_outside') ? 'active' : ''}`}
              onClick={() => setPreset('entry-pair')}
              title="Both Entry Cameras side by side"
            >
              Entry Pair
            </button>
            <button
              className={`preset-btn ${slotCount === 2 && activeSlots.includes('exit_gate') && activeSlots.includes('egtmp') ? 'active' : ''}`}
              onClick={() => setPreset('exit-pair')}
              title="Both Exit Cameras side by side"
            >
              Exit Pair
            </button>
            <button
              className={`preset-btn ${slotCount >= 4 ? 'active' : ''}`}
              onClick={() => setPreset('all-4')}
              title="All 4 camera feeds"
            >
              All 4 Feeds
            </button>
            <button
              className="btn sm"
              onClick={toggleHud}
              style={{
                background: hudEnabled ? '#17835c' : '#334155',
                color: '#fff',
                borderColor: hudEnabled ? '#17835c' : '#475569',
                fontWeight: 700,
              }}
              title={hudEnabled
                ? 'HUD ON: Drawing live bboxes & zones on stream. Click to switch OFF for lower CPU load (AI keeps running 24/7)'
                : 'HUD OFF: Clean raw camera feed (skips backend overlay drawing). Click to show live bboxes & zones'}
            >
              {hudEnabled ? 'HUD: ON' : 'HUD: OFF'}
            </button>
            <button
              className="btn sm"
              onClick={handleAddSlot}
              style={{ background: '#206e69', color: '#fff', borderColor: '#206e69', fontWeight: 700 }}
              title="Add another camera slot to grid"
            >
              + Add Slot
            </button>
            <button className="btn sm primary" onClick={() => setAddOpen(true)}>
              + Register Camera
            </button>
          </div>
        </div>

        {/* Dynamic Video Grid */}
        <div
          className="video-grid-scroll fixed-scroll"
          style={{
            display: 'grid',
            gridTemplateColumns: gridColumns,
            gap: 12,
            padding: 14,
            background: 'linear-gradient(180deg, #0f1925, #101e2e)',
            borderRadius: '0 0 14px 14px'
          }}
        >
          {(() => {
            let liveMjpegIdx = 0;
            return activeSlots.map((stream, i) => {
              const rank = stream ? (liveMjpegIdx++) : 999;
              const useSnapshot = Boolean(fullscreenStream) || rank >= 4;
              return (
                <CameraSlot
                  key={i + '-' + (stream || 'empty') + '-' + feedSource}
                  slotIndex={i}
                  stream={stream}
                  devices={devices}
                  activeSlots={activeSlots}
                  onChangeSlot={handleSlotChange}
                  onRemoveSlot={handleRemoveSlot}
                  onToggleCameraEnabled={handleToggleCameraEnabled}
                  onFullscreen={(s) => setFullscreenStream(s)}
                  canRemove={activeSlots.length > 1}
                  engineWorkers={engine?.workers}
                  videoHeight={videoHeight}
                  feedSource={feedSource}
                  hudEnabled={hudEnabled}
                  snapshotOnly={useSnapshot}
                  snapshotIntervalMs={fullscreenStream ? 2500 : 1200}
                />
              );
            });
          })()}
        </div>
      </div>

      {/* ── Main Content Grid ── */}
      <div className="grid">
        {/* Left: Gate Checkpoints + Journeys + Inflow Volume Timeline + Remaining Live Cameras */}
        <div className="span8" style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          {/* ── Gate Traffic & Camera Flow Analysis Card (Checkpoints) ── */}
          <GateAnalyticsCard
            analytics={analytics}
            devices={devices}
            timeFilter={timeFilter}
            setTimeFilter={handleSetTimeFilter}
            loading={anLoading}
          />

          {/* Journey Table Card */}
          <div className="card">
            {/* Header: Title & Download Filtered List Button */}
            <div className="head" style={{ flexWrap: 'wrap', gap: 10, padding: '14px 18px' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
                <h3 style={{ margin: 0, fontSize: 16 }}>🚗 Vehicle Journeys</h3>
                <span className="badge" style={{ background: '#eef2f9', color: '#37465e', fontSize: 11, fontWeight: 700 }}>
                  {journeyTotal} matching filter{journeyTotal !== 1 ? 's' : ''}
                </span>
                <LoadingPill show={jtLoading} text="Loading…" />
                {exportNotice && (
                  <span className="badge" style={{ background: '#e3f6ef', color: '#17835c', fontSize: 11, fontWeight: 700 }}>
                    {exportNotice}
                  </span>
                )}
              </div>

              {/* Prominent Download Button */}
              <button
                className="btn sm"
                onClick={handleExportExcel}
                disabled={isExporting || journeyTotal === 0}
                style={{
                  background: '#17835c',
                  color: '#fff',
                  borderColor: '#17835c',
                  fontWeight: 700,
                  fontSize: 11,
                  padding: '7px 16px',
                  display: 'flex',
                  alignItems: 'center',
                  gap: 8,
                  cursor: journeyTotal > 0 ? 'pointer' : 'not-allowed',
                  boxShadow: '0 2px 10px -2px rgba(23,131,92,0.55)'
                }}
                title="Download this exact filtered list as an Excel spreadsheet with photo links"
              >
                {isExporting ? <span className="spin-ring" /> : <span style={{ fontSize: 13 }}>📥</span>}
                <span>{isExporting ? 'Generating Excel…' : `Download Filtered Excel (${journeyTotal} Vehicles)`}</span>
              </button>
            </div>

            {/* Smart Filters Toolbar — Real-Time in front of the user */}
            <div style={{
              display: 'flex', alignItems: 'center', gap: 12, padding: '12px 18px',
              borderBottom: '1px solid #eef2f7', background: '#fafbfc', flexWrap: 'wrap'
            }}>
              {/* Time Filter */}
              <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                <span style={{ fontSize: 10, fontWeight: 700, color: '#8ca0bc', textTransform: 'uppercase' }}>⏱ Time:</span>
                <select
                  value={timeFilter}
                  onChange={e => handleSetTimeFilter(e.target.value)}
                  style={{ padding: '6px 10px', border: '1px solid #dfe6f0', borderRadius: 7, fontSize: 11, fontWeight: 700, background: '#fff' }}
                >
                  <option value="15m">Last 15 Mins</option>
                  <option value="30m">Last 30 Mins</option>
                  <option value="1h">Last 1 Hour (Default)</option>
                  <option value="2h">Last 2 Hours</option>
                  <option value="6h">Last 6 Hours</option>
                  <option value="12h">Last 12 Hours</option>
                  <option value="24h">Last 24 Hours</option>
                  <option value="today">Today (Since Midnight)</option>
                  <option value="7d">Last 7 Days (Daily Traffic)</option>
                  <option value="custom">📅 Custom Date & Time…</option>
                </select>
              </div>

              {/* Camera Filter */}
              <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                <span style={{ fontSize: 10, fontWeight: 700, color: '#8ca0bc', textTransform: 'uppercase' }}>📹 Camera:</span>
                <select
                  value={selectedCameraFilter}
                  onChange={e => handleSetCameraFilter(e.target.value)}
                  style={{ padding: '6px 10px', border: '1px solid #dfe6f0', borderRadius: 7, fontSize: 11, fontWeight: 700, background: '#fff' }}
                >
                  <option value="all">All Cameras ({devices.length})</option>
                  <option value="role_entry">🟢 Any Entry Gate</option>
                  <option value="role_exit">🔵 Any Exit Gate</option>
                  <option value="role_checkpoint">🟣 Any Checkpoint / Porch</option>
                  <optgroup label="Specific Camera">
                    {devices.map(d => (
                      <option key={d.stream} value={d.stream}>
                        📹 {d.name} ({d.role})
                      </option>
                    ))}
                  </optgroup>
                </select>
              </div>

              {/* Status Filter */}
              <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                <span style={{ fontSize: 10, fontWeight: 700, color: '#8ca0bc', textTransform: 'uppercase' }}>🚦 Status:</span>
                <select
                  value={selectedStatusFilter}
                  onChange={e => handleSetStatusFilter(e.target.value)}
                  style={{ padding: '6px 10px', border: '1px solid #dfe6f0', borderRadius: 7, fontSize: 11, fontWeight: 700, background: '#fff' }}
                >
                  <option value="all">All Statuses</option>
                  <option value="on_site">🟢 On Site Only</option>
                  <option value="exited">🔵 Exited Only</option>
                </select>
              </div>

              {/* Vehicle Type Filter */}
              <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                <span style={{ fontSize: 10, fontWeight: 700, color: '#8ca0bc', textTransform: 'uppercase' }}>🚘 Vehicle Type:</span>
                <select
                  value={selectedTypeFilter}
                  onChange={e => handleSetTypeFilter(e.target.value)}
                  style={{ padding: '6px 10px', border: '1px solid #dfe6f0', borderRadius: 7, fontSize: 11, fontWeight: 700, background: '#fff' }}
                >
                  <option value="all">All Vehicle Types</option>
                  {VEHICLE_TYPE_META.map(vt => (
                    <option key={vt.key} value={vt.key}>{vt.icon} {vt.singular}</option>
                  ))}
                </select>
              </div>

              {/* Plate Search */}
              <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                <input
                  placeholder="🔍 Plate (e.g. HR26)…"
                  value={searchPlate}
                  onChange={e => setSearchPlate(e.target.value.toUpperCase())}
                  style={{ padding: '6px 10px', border: '1px solid #dfe6f0', borderRadius: 7, fontSize: 11, fontWeight: 600, width: 140 }}
                />
              </div>

              {/* Reset Filters button */}
              {(selectedCameraFilter !== 'all' || selectedStatusFilter !== 'all' || selectedTypeFilter !== 'all' || searchPlate || timeFilter !== '1h') && (
                <button
                  className="btn sm"
                  onClick={handleClearFilters}
                  style={{ fontSize: 10, padding: '5px 10px', color: '#c04848', borderColor: '#f0b4b4', background: '#fff5f5' }}
                >
                  ✕ Reset Filters
                </button>
              )}
            </div>

            {/* Custom Date Range Picker (shown when custom is selected) */}
            {timeFilter === 'custom' && (
              <div style={{
                display: 'flex', alignItems: 'center', gap: 10, padding: '8px 18px',
                background: '#f0f9f5', borderBottom: '1px solid #cce8de', flexWrap: 'wrap'
              }}>
                <span style={{ fontSize: 11, fontWeight: 700, color: '#17835c' }}>📅 Custom Date/Time Range:</span>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <span style={{ fontSize: 10, color: '#5d7089', fontWeight: 600 }}>From:</span>
                  <input
                    type="datetime-local"
                    value={customStart}
                    onChange={e => { setCurrentPage(1); setCustomStart(e.target.value); }}
                    style={{ border: '1px solid #bfe2d4', borderRadius: 6, fontSize: 11, padding: '4px 6px', fontWeight: 600, background: '#fff' }}
                  />
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <span style={{ fontSize: 10, color: '#5d7089', fontWeight: 600 }}>To:</span>
                  <input
                    type="datetime-local"
                    value={customEnd}
                    onChange={e => { setCurrentPage(1); setCustomEnd(e.target.value); }}
                    style={{ border: '1px solid #bfe2d4', borderRadius: 6, fontSize: 11, padding: '4px 6px', fontWeight: 600, background: '#fff' }}
                  />
                </div>
                <button
                  className="btn sm"
                  onClick={() => {
                    const d = new Date();
                    d.setHours(d.getHours() - 1);
                    setCurrentPage(1);
                    setCustomStart(d.toISOString().slice(0, 16));
                    setCustomEnd(new Date().toISOString().slice(0, 16));
                  }}
                  style={{ fontSize: 10, padding: '3px 8px' }}
                >
                  Last 1 Hour
                </button>
                <button
                  className="btn sm"
                  onClick={() => {
                    const d = new Date();
                    d.setHours(0, 0, 0, 0);
                    setCurrentPage(1);
                    setCustomStart(d.toISOString().slice(0, 16));
                    setCustomEnd(new Date().toISOString().slice(0, 16));
                  }}
                  style={{ fontSize: 10, padding: '3px 8px' }}
                >
                  Today
                </button>
              </div>
            )}

            {/* List Overview Subbar with Rows Per Page */}
            <div style={{
              display: 'flex', alignItems: 'center', justifyContent: 'space-between',
              padding: '8px 18px', background: '#f8fafd', borderBottom: '1px solid #eef2f7',
              fontSize: 11, color: '#5d7089', fontWeight: 600
            }}>
              <div>
                Showing <b>{journeyData.length}</b> of <b>{journeyTotal}</b> vehicles
                {journeyTotal !== journeyWindowTotal && (
                  <span style={{ color: '#8ca0bc', marginLeft: 6 }}>
                    (filtered from {journeyWindowTotal} in database)
                  </span>
                )}
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                <span>Rows per page:</span>
                <select
                  value={pageSize}
                  onChange={e => handleSetPageSize(Number(e.target.value))}
                  style={{ padding: '3px 6px', border: '1px solid #dfe6f0', borderRadius: 5, fontSize: 11, fontWeight: 600, background: '#fff' }}
                >
                  <option value={15}>15</option>
                  <option value={25}>25</option>
                  <option value={50}>50</option>
                  <option value={100}>100</option>
                  <option value={10000}>All</option>
                </select>
              </div>
            </div>

            {/* Compact Scrollable Table Container */}
            <div className="loading-wrap">
              <LoadingOverlay show={jtLoading} text="Loading journeys…" />
              <div className="table-scroll fixed-scroll">
                <table className="tbl">
                  <thead style={{ position: 'sticky', top: 0, background: '#fff', zIndex: 2, boxShadow: 'inset 0 -1px 0 #e2e8f0' }}>
                    <tr>
                      <th>Plate</th>
                      <th>Vehicle Type</th>
                      <th>Status</th>
                      <th>Entry Camera</th>
                      <th>Entry Time</th>
                      <th>Exit Camera</th>
                      <th>Exit Time</th>
                      <th>Dwell</th>
                      <th>Cameras Seen</th>
                      <th style={{ textAlign: 'center' }}>Reads</th>
                    </tr>
                  </thead>
                  <tbody>
                    {journeyData.map((j, i) => {
                      const jKey = `${j.plate || ''}_${j.first_at || i}`;
                      return (
                        <JourneyFlow
                          key={jKey}
                          journey={j}
                          expanded={expandedJourney === jKey}
                          onToggle={() => setExpandedJourney(prev => (prev === jKey ? null : jKey))}
                          onOpenSightingPhoto={(info) => setSelectedSightingModal(info)}
                        />
                      );
                    })}
                    {journeyData.length === 0 && (
                      <tr><td colSpan={10} className="empty">No vehicle journeys match the selected criteria</td></tr>
                    )}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Pagination Controls */}
            <TablePaginator
              page={safeJourneyPage}
              pageSize={pageSize}
              totalItems={journeyTotal}
              onPageChange={setCurrentPage}
              onPageSizeChange={handleSetPageSize}
              pageSizeOptions={[15, 25, 50, 100]}
              itemLabel="journeys"
              extraInfo={journeyTotal !== journeyWindowTotal ? `(filtered from ${journeyWindowTotal} total)` : null}
              showWhenEmpty
            />
          </div>

          {/* ── Inflow Volume Timeline Card ── */}
          <InflowVolumeTimelineCard
            analytics={analytics}
            timeFilter={timeFilter}
            loading={anLoading}
          />

          {/* ── Remaining Cameras — Live Only (Never Saved to DB) ── */}
          <OtherCamerasLiveCard remaining={vehicleCounts?.remaining_cameras_live} />
        </div>

        {/* Right: Engine Status + Rules + Registered Cameras */}
        <div className="span4" style={{ display: 'grid', gap: 16, alignContent: 'start' }}>
          {/* Engine Status */}
          <div className="card">
            <div className="head">
              <h3>⚙️ Engine Status</h3>
              <span className={`badge ${engine?.running ? 'on_site' : 'err'}`}>
                {engine?.running ? 'RUNNING' : 'OFFLINE'}
              </span>
            </div>
            <div className="body" style={{ fontSize: 11 }}>
              <div style={{ display: 'grid', gap: 6 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span className="muted">Model</span>
                  <b>{engine?.model || '—'}</b>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span className="muted">Total Scans</span>
                  <b>{engine?.scans ?? '—'}</b>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span className="muted">Total Sightings</span>
                  <b>{engine?.sightings ?? '—'}</b>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span className="muted">Passages Recorded</span>
                  <b>{engine?.passages ?? '—'}</b>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span className="muted">Object Backends</span>
                  <b>{engine?.objects_backends ?? '—'}</b>
                </div>
              </div>
            </div>
          </div>

          {/* Journey, Compliance & Overcrowding Rules */}
          <div className="card">
            <div className="head"><h3>🔧 Rules &amp; Thresholds</h3></div>
            <div className="body">
              <RulesPanel
                rules={rules}
                onUpdate={(savedRules) => {
                  if (savedRules && !savedRules.error) {
                    setState(prev => (prev ? { ...prev, rules: savedRules } : prev));
                  }
                  fetchCompliance(true);
                  loadState();
                }}
              />
            </div>
          </div>

          {/* Registered Cameras */}
          <div className="card">
            <div className="head"><h3>📹 Cameras</h3></div>
            <div className="body">
              <RegisteredCameras
                devices={devices}
                activeSlots={activeSlots}
                onToggleViewSlot={handleToggleViewSlot}
                onToggleCameraEnabled={handleToggleCameraEnabled}
                onEditCamera={d => setEditDevice(d)}
                onOpenAdd={() => setAddOpen(true)}
              />
            </div>
          </div>

          {/* Gate Vehicle Type Breakdown (Saved DB History + Remaining Cameras Live Only) */}
          <SecurityVehicleCountsCard
            data={vehicleCounts}
            range={vcRange}
            setRange={setVcRange}
            customStart={vcCustomStart}
            setCustomStart={setVcCustomStart}
            customEnd={vcCustomEnd}
            setCustomEnd={setVcCustomEnd}
            loading={vcLoading}
            onOpenHistory={(scope) => setHistoryScope(scope || 'main')}
          />
        </div>
      </div>

      {/* ── Vehicle Watchlist: VIP Arrival Notify & Blocked Vehicles ── */}
      <VehicleWatchlistCard
        watchlistData={watchlistData}
        eventsData={wlEventsData}
        rules={rules}
        activeTab={wlTab}
        setActiveTab={setWlTab}
        historyTypeFilter={wlHistType}
        setHistoryTypeFilter={handleSetWlHistType}
        historyStatusFilter={wlHistStatus}
        setHistoryStatusFilter={handleSetWlHistStatus}
        historyDays={wlHistDays}
        setHistoryDays={handleSetWlHistDays}
        historyPage={wlHistPage}
        setHistoryPage={setWlHistPage}
        historyPageSize={wlHistPageSize}
        setHistoryPageSize={handleSetWlHistPageSize}
        historySearch={wlHistSearch}
        onHistorySearchChange={handleSetWlHistSearch}
        loading={wlLoading || wlEventsLoading}
        onSaveVehicle={handleSaveWatchlistVehicle}
        onToggleVehicle={handleToggleWatchlistVehicle}
        onDeleteVehicle={handleDeleteWatchlistVehicle}
        onRefresh={() => {
          fetchWatchlist(true);
          fetchWatchlistLive();
          fetchWatchlistHistory(true);
        }}
        onOpenPhoto={(info) => setSelectedSightingModal(info)}
        onOpenDispatchEmail={(payload) => setDispatchAmbulance(payload)}
        onResolve={handleResolveAlert}
      />

      {/* ── Long-Stay, Standing & Speed Compliance Section ── */}
      <ComplianceAlertsCard
        longStayData={longStayData}
        alertsData={alertsData}
        zoneData={zoneData}
        speedData={speedData}
        overcrowdingData={overcrowdingData}
        devices={devices}
        rules={rules}
        activeTab={complianceTab}
        setActiveTab={setComplianceTab}
        longStayDays={longStayDays}
        setLongStayDays={handleSetLongStayDays}
        longStayMinFilter={longStayMinFilter}
        setLongStayMinFilter={handleSetLongStayMinFilter}
        longStayStatus={longStayStatus}
        setLongStayStatus={handleSetLongStayStatus}
        longStayPage={longStayPage}
        setLongStayPage={setLongStayPage}
        longStayPageSize={longStayPageSize}
        setLongStayPageSize={handleSetLongStayPageSize}
        longStaySearch={longStaySearch}
        onLongStaySearchChange={handleSetLongStaySearch}
        zoneDays={zoneDays}
        setZoneDays={handleSetZoneDays}
        zoneStatus={zoneStatus}
        setZoneStatus={handleSetZoneStatus}
        zonePage={zonePage}
        setZonePage={setZonePage}
        zoneSearch={zoneSearch}
        onZoneSearchChange={handleSetZoneSearch}
        speedDays={speedDays}
        setSpeedDays={handleSetSpeedDays}
        speedStatus={speedStatus}
        setSpeedStatus={handleSetSpeedStatus}
        speedPage={speedPage}
        setSpeedPage={setSpeedPage}
        speedSearch={speedSearch}
        onSpeedSearchChange={handleSetSpeedSearch}
        alertPageSize={alertPageSize}
        setAlertPageSize={handleSetAlertPageSize}
        crowdStreamFilter={crowdStreamFilter}
        setCrowdStreamFilter={setCrowdStreamFilter}
        loading={compLoading || crowdLoading || zoneLoading || speedLoading}
        onRefresh={() => {
          fetchCompliance(true);
          fetchOvercrowding(true);
          if (complianceTab === 'zone_violation' || complianceTab === 'overspeed') {
            fetchAlertPage(complianceTab, true);
          }
        }}
        onClearOvercrowding={handleClearOvercrowding}
        onOpenPhoto={(info) => setSelectedSightingModal(info)}
        onOpenCrowdSnapshot={(ev) => setSelectedCrowdModal(ev)}
        onOpenDispatchEmail={(payload) => setDispatchAmbulance(payload)}
        onResolve={handleResolveAlert}
      />

      {/* ── Bottom Full-Width Ambulance Registry & Email Dispatch ── */}
      <AmbulanceRegistryCard
        data={ambulanceData}
        rangeHours={ambHours}
        setRangeHours={setAmbHours}
        loading={ambLoading}
        onRefresh={() => fetchAmbulances(true)}
        onOpenSightingPhoto={(info) => setSelectedSightingModal(info)}
        onOpenDispatch={(payload) => setDispatchAmbulance(payload)}
      />

      {/* ── Lightbox & Modals ── */}
      <CrowdSnapshotModal
        event={selectedCrowdModal}
        onClose={() => setSelectedCrowdModal(null)}
        onOpenDispatch={(payload) => setDispatchAmbulance(payload)}
      />
      <AmbulanceEmailDispatchModal
        alertData={dispatchAmbulance}
        onClose={() => setDispatchAmbulance(null)}
        onDispatched={() => { loadState(); fetchCompliance(false); fetchOvercrowding(false); }}
      />
      <VehicleHistoryModal
        open={!!historyScope}
        scope={historyScope || 'main'}
        onClose={() => setHistoryScope(null)}
        initialData={vehicleCounts}
      />
      <FullscreenModal
        stream={fullscreenStream}
        device={deviceMap[fullscreenStream]}
        worker={engine?.workers?.[fullscreenStream]}
        feedSource={feedSource}
        hudEnabled={hudEnabled}
        onToggleHud={toggleHud}
        onClose={() => setFullscreenStream(null)}
      />

      <SightingModal
        sighting={selectedSightingModal}
        deviceMap={deviceMap}
        onClose={() => setSelectedSightingModal(null)}
      />

      <AddCameraModal
        open={addOpen}
        rules={rules}
        onClose={() => setAddOpen(false)}
        onAdd={(res) => {
          if (res?.devices) {
            setState(prev => (prev ? { ...prev, devices: res.devices } : prev));
          }
          loadState();
        }}
      />

      <EditCameraModal
        key={editDevice?.stream || 'none'}
        device={editDevice}
        open={!!editDevice}
        rules={rules}
        onClose={() => setEditDevice(null)}
        onSave={(res) => {
          if (res?.devices) {
            setState(prev => (prev ? { ...prev, devices: res.devices } : prev));
          }
          setEditDevice(null);
          loadState();
        }}
        onDelete={(res) => {
          if (res?.devices) {
            setState(prev => (prev ? { ...prev, devices: res.devices } : prev));
          }
          setEditDevice(null);
          loadState();
        }}
      />

      {/* ── Live Security Alert Popups ── */}
      <AlertPopupStack
        popups={popups}
        onDismiss={dismissPopup}
        onClearAll={clearAllPopups}
        onInspect={handleInspectPopup}
        onOpenPhoto={(info) => setSelectedSightingModal(info)}
        onOpenCrowdSnapshot={(ev) => setSelectedCrowdModal(ev)}
        onDispatchEmail={(payload) => setDispatchAmbulance(payload)}
        onResolve={handleResolveAlert}
      />
    </div>
  );
}

class ErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, error: null };
  }
  static getDerivedStateFromError(error) {
    return { hasError: true, error };
  }
  componentDidCatch(error, errorInfo) {
    console.error('Vehicle Tracker UI Error:', error, errorInfo);
  }
  render() {
    if (this.state.hasError) {
      return (
        <div style={{ padding: 40, fontFamily: 'Inter, sans-serif', maxWidth: 640, margin: '60px auto', background: '#fff', borderRadius: 12, boxShadow: '0 4px 24px rgba(0,0,0,0.08)', border: '1px solid #fee2e2' }}>
          <h2 style={{ color: '#dc2626', margin: '0 0 10px 0', fontSize: 20 }}>Vehicle Tracker UI Encountered an Error</h2>
          <p style={{ color: '#475569', fontSize: 13, margin: '0 0 16px 0' }}>An unexpected error occurred during rendering:</p>
          <pre style={{ background: '#fef2f2', padding: 14, borderRadius: 8, overflowX: 'auto', fontSize: 12, color: '#991b1b', border: '1px solid #fecaca' }}>
            {this.state.error?.toString()}
          </pre>
          <button
            onClick={() => window.location.reload()}
            style={{ marginTop: 18, padding: '9px 18px', background: '#1d4ed8', color: '#fff', border: 'none', borderRadius: 7, cursor: 'pointer', fontWeight: 700, fontSize: 13 }}
          >
            🔄 Reload Dashboard
          </button>
        </div>
      );
    }
    return this.props?.children || null;
  }
}

ReactDOM.createRoot(document.getElementById('root')).render(
  <ErrorBoundary>
    <App />
  </ErrorBoundary>
);
