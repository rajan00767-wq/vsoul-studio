/* VSoul Annotation Studio — evaluation-only annotation UI.
 *
 * Coordinate contract: every stored vertex is in SOURCE-IMAGE pixel space.
 * Zoom and pan are display-only; screen coordinates are inverted through the
 * same transform before anything is stored, so a mask rasterised from the
 * saved JSON is identical regardless of the zoom used to draw it.
 */
'use strict';

const CLASSES = [
  { id: 'bow_outline', label: 'Genuine floral bow', c: '#ff28b4' },
  { id: 'bow_knot',          label: 'Bow knot',        c: '#ff00a0', parent: 'bow_complete' },
  { id: 'bow_loops',         label: 'Bow loops',       c: '#ff5ac8', parent: 'bow_complete' },
  { id: 'ribbon_tails',      label: 'Ribbon tails',    c: '#ffaadc', parent: 'bow_complete' },
  { id: 'legitimate_gaps',   label: 'Legitimate gaps', c: '#82005a', note: 'subtracts from bow' },
  { id: 'upper_braid',       label: 'Upper braid',     c: '#0078ff' },
  { id: 'lower_braid',       label: 'Lower braid',     c: '#00beff' },
  { id: 'scalp_hair',        label: 'Scalp hair',      c: '#0046b4' },
  { id: 'fine_hair_strands', label: 'Fine hair',       c: '#78c8ff' },
  { id: 'exposed_skin',      label: 'Exposed skin',    c: '#00dc78' },
  { id: 'original_dress',    label: 'Original dress',  c: '#ffd700' },
  { id: 'background',        label: 'Background',      c: '#5a5a5a' },
  { id: 'ambiguous',         label: 'Ambiguous',       c: '#ff3c3c' },
];

const S = {
  img: null, w: 0, h: 0,
  zoom: 1, panX: 0, panY: 0,
  tool: 'poly', holeMode: false, brush: 18,
  cls: 'bow_loops',
  shapes: {},            // class -> [{points:[[x,y]..], holes:[[[x,y]..]..]}]
  draft: null,           // in-progress polygon/freehand (source coords)
  strokes: {},         // class -> ordered paint and erase strokes
  raster: {},            // class -> offscreen canvas for brush strokes
  undo: [], redo: [],
  showOriginal: false, opacity: 0.55,
  panning: false, spaceDown: false, lastPt: null,
};

const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');
const stage = document.getElementById('stage');
const msg = document.getElementById('msg');
const hud = document.getElementById('hud');

function say(t, ms = 2600) { msg.textContent = t; if (ms) setTimeout(() => { if (msg.textContent === t) msg.textContent = ''; }, ms); }

/* ---------- coordinate transforms ---------- */
function toSource(sx, sy) {
  const r = cv.getBoundingClientRect();
  return [(sx - r.left - S.panX) / S.zoom, (sy - r.top - S.panY) / S.zoom];
}
function toScreen(x, y) { return [x * S.zoom + S.panX, y * S.zoom + S.panY]; }

/* ---------- history ---------- */
function snapshot() {
  const rasters = {};
  for (const k in S.raster) rasters[k] = S.raster[k].toDataURL();
  return JSON.stringify({ shapes: S.shapes, strokes: S.strokes, rasters });
}
function pushUndo() { S.undo.push(snapshot()); if (S.undo.length > 60) S.undo.shift(); S.redo.length = 0; }
function restore(blob) {
  const d = JSON.parse(blob);
  S.shapes = d.shapes || {};
  S.strokes = d.strokes || {};
  S.vertex = null;
  S.painting = null;
  S.raster = {};
  const pend = Object.entries(d.rasters || {});
  if (!pend.length) { draw(); return; }
  let left = pend.length;
  for (const [k, url] of pend) {
    const c = document.createElement('canvas'); c.width = S.w; c.height = S.h;
    const im = new Image();
    im.onload = () => { c.getContext('2d').drawImage(im, 0, 0); S.raster[k] = c; if (--left === 0) draw(); };
    im.src = url;
  }
}
function undo() { if (!S.undo.length) return; S.redo.push(snapshot()); restore(S.undo.pop()); }
function redo() { if (!S.redo.length) return; S.undo.push(snapshot()); restore(S.redo.pop()); }

/* ---------- raster (brush) layers ---------- */
function drawStroke(g, stroke) {
  const [x, y] = stroke.points[0];
  g.globalCompositeOperation = stroke.erase ? 'destination-out' : 'source-over';
  g.beginPath();
  g.arc(x, y, stroke.width / 2, 0, Math.PI * 2);
  g.fill();
  g.beginPath();
  g.moveTo(x, y);
  for (const [px, py] of stroke.points.slice(1)) g.lineTo(px, py);
  g.lineCap = g.lineJoin = 'round';
  g.lineWidth = stroke.width;
  g.stroke();
  g.globalCompositeOperation = 'source-over';
}

const overlay = document.createElement('canvas');

function rings(shape) { return [shape.points, ...(shape.holes || [])]; }

function contains(ring, [x, y]) {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [ax, ay] = ring[i], [bx, by] = ring[j];
    if ((ay > y) !== (by > y) && x < (bx - ax) * (y - ay) / (by - ay) + ax) inside = !inside;
  }
  return inside;
}

/* ---------- rendering ---------- */
function colourOf(id) { return (CLASSES.find(c => c.id === id) || {}).c || '#fff'; }

function draw() {
  cv.width = stage.clientWidth; cv.height = stage.clientHeight;
  ctx.fillStyle = '#0d0f12'; ctx.fillRect(0, 0, cv.width, cv.height);
  if (!S.img) return;

  ctx.save();
  ctx.translate(S.panX, S.panY); ctx.scale(S.zoom, S.zoom);
  ctx.imageSmoothingEnabled = S.zoom < 1;
  ctx.drawImage(S.img, 0, 0);

  if (!S.showOriginal) {
    ctx.globalAlpha = S.opacity;
    if (overlay.width !== S.w || overlay.height !== S.h) {
      overlay.width = S.w; overlay.height = S.h;
    }
    const g = overlay.getContext('2d');
    for (const {id} of CLASSES) {
      const shapes = S.shapes[id] || [];
      const strokes = S.strokes[id] || [];
      if (!shapes.length && !strokes.length && !S.raster[id]) continue;
      g.clearRect(0, 0, S.w, S.h);
      if (S.raster[id]) g.drawImage(S.raster[id], 0, 0);
      g.fillStyle = g.strokeStyle = colourOf(id);
      for (const shape of shapes) {
        g.beginPath();
        for (const ring of rings(shape)) {
          ring.forEach(([x, y], i) => i ? g.lineTo(x, y) : g.moveTo(x, y));
          g.closePath();
        }
        g.fill('evenodd');
      }
      for (const stroke of strokes) drawStroke(g, stroke);
      g.globalCompositeOperation = 'source-in';
      g.fillRect(0, 0, S.w, S.h);
      g.globalCompositeOperation = 'source-over';
      ctx.drawImage(overlay, 0, 0);
    }
    ctx.globalAlpha = 1;
  }

  if (S.tool === 'edit') {
    ctx.fillStyle = '#fff';
    for (const shape of S.shapes[S.cls] || []) {
      for (const ring of rings(shape)) {
        for (const [x, y] of ring) ctx.fillRect(x - 3 / S.zoom, y - 3 / S.zoom, 6 / S.zoom, 6 / S.zoom);
      }
    }
  }

  if (S.draft && S.draft.points.length) {
    ctx.strokeStyle = S.holeMode ? '#ff4040' : '#fff';
    ctx.lineWidth = Math.max(1, 1.6 / S.zoom);
    ctx.beginPath();
    S.draft.points.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]));
    ctx.stroke();
    const r = Math.max(2, 3.5 / S.zoom);
    ctx.fillStyle = '#fff';
    for (const p of S.draft.points) { ctx.beginPath(); ctx.arc(p[0], p[1], r, 0, 6.3); ctx.fill(); }
  }
  ctx.restore();
  refreshCounts();
}

function refreshCounts() {
  for (const c of CLASSES) {
    const el = document.getElementById('ct-' + c.id);
    if (!el) continue;
    const n = (S.shapes[c.id] || []).length;
    const hasRaster = !!S.raster[c.id] || !!S.strokes[c.id]?.length;
    el.textContent = n ? `${n}` : (hasRaster ? '~' : '');
  }
  hud.textContent = `zoom ${(S.zoom * 100).toFixed(0)}%  ·  ${S.w}×${S.h}  ·  ${S.cls}`
    + (S.holeMode ? '  ·  HOLE' : '');
}

/* ---------- sidebar ---------- */
function buildSidebar() {
  const box = document.getElementById('classes');
  for (const c of CLASSES) {
    const d = document.createElement('div');
    d.className = 'cls' + (c.parent ? ' child' : '') + (c.id === S.cls ? ' on' : '');
    d.id = 'cls-' + c.id;
    d.innerHTML = `<span class="sw" style="background:${c.c}"></span>`
      + `<span class="n">${c.label}</span><span class="ct" id="ct-${c.id}"></span>`;
    d.title = c.note || (c.parent ? 'part of bow_complete' : '');
    d.onclick = () => {
      S.cls = c.id;
      document.querySelectorAll('.cls').forEach(e => e.classList.remove('on'));
      d.classList.add('on'); draw();
    };
    box.appendChild(d);
  }
}

/* ---------- interaction ---------- */
function commitDraft() {
  if (!S.draft || S.draft.points.length < 3) { S.draft = null; draw(); return; }
  const cls = S.draft.cls;
  S.shapes[cls] = S.shapes[cls] || [];
  if (S.holeMode) {
    const list = S.shapes[cls];
    const tgt = [...list].reverse().find(shape => S.draft.points.every(point => contains(shape.points, point)));
    if (!tgt) { say('Draw the hole inside a polygon of this class.'); S.draft = null; draw(); return; }
    pushUndo();
    tgt.holes = tgt.holes || [];
    tgt.holes.push(S.draft.points);
  } else {
    pushUndo();
    S.shapes[cls].push({ points: S.draft.points, holes: [] });
  }
  S.draft = null; draw();
}

stage.addEventListener('mousedown', e => {
  if (!S.img) return;
  const [x, y] = toSource(e.clientX, e.clientY);
  if (e.button === 1 || S.spaceDown) { S.panning = true; S.lastPt = [e.clientX, e.clientY]; e.preventDefault(); return; }
  if (e.button !== 0) return;
  if (S.tool === 'poly') {
    if (!S.draft) S.draft = { cls: S.cls, points: [] };
    S.draft.points.push([x, y]);
  } else if (S.tool === 'free') {
    S.draft = { cls: S.cls, points: [[x, y]], freehand: true };
  } else if (S.tool === 'edit') {
    let nearest = 9 / S.zoom;
    for (const shape of S.shapes[S.cls] || []) {
      for (const ring of rings(shape)) {
        ring.forEach(([px, py], index) => {
          const distance = Math.hypot(px - x, py - y);
          if (distance < nearest) {
            nearest = distance;
            S.vertex = {ring, index};
          }
        });
      }
    }
    if (S.vertex) pushUndo();
  } else {
    pushUndo();
    S.painting = {points: [[x, y]], width: S.brush, erase: S.tool === 'erase'};
    (S.strokes[S.cls] ||= []).push(S.painting);
  }
  draw();
});

stage.addEventListener('mousemove', e => {
  if (S.panning) {
    S.panX += e.clientX - S.lastPt[0]; S.panY += e.clientY - S.lastPt[1];
    S.lastPt = [e.clientX, e.clientY]; draw(); return;
  }
  const [x, y] = toSource(e.clientX, e.clientY);
  if (S.draft && S.draft.freehand && e.buttons & 1) { S.draft.points.push([x, y]); draw(); }
  else if (S.painting && e.buttons & 1) { S.painting.points.push([x, y]); draw(); }
  else if (S.vertex && e.buttons & 1) { S.vertex.ring[S.vertex.index] = [x, y]; draw(); }
  hud.textContent = `x ${x.toFixed(1)}  y ${y.toFixed(1)}  ·  zoom ${(S.zoom * 100).toFixed(0)}%  ·  ${S.cls}`
    + (S.holeMode ? '  ·  HOLE' : '');
});

window.addEventListener('mouseup', () => {
  S.panning = false; S.painting = null; S.vertex = null;
  if (S.draft && S.draft.freehand) commitDraft();
});

stage.addEventListener('wheel', e => {
  e.preventDefault();
  const [bx, by] = toSource(e.clientX, e.clientY);
  S.zoom = Math.max(0.05, Math.min(24, S.zoom * (e.deltaY < 0 ? 1.15 : 1 / 1.15)));
  const r = cv.getBoundingClientRect();
  S.panX = e.clientX - r.left - bx * S.zoom;
  S.panY = e.clientY - r.top - by * S.zoom;
  draw();
}, { passive: false });

window.addEventListener('keydown', e => {
  if (e.code === 'Space') { S.spaceDown = true; e.preventDefault(); }
  if (e.key === 'Enter') commitDraft();
  if (e.key === 'Escape') { S.draft = null; draw(); }
  if (e.ctrlKey && e.key.toLowerCase() === 'z') { undo(); e.preventDefault(); }
  if (e.ctrlKey && e.key.toLowerCase() === 'y') { redo(); e.preventDefault(); }
});
window.addEventListener('keyup', e => { if (e.code === 'Space') S.spaceDown = false; });

/* ---------- controls ---------- */
function setTool(t, btn) {
  S.tool = t; S.draft = null;
  ['t-poly', 't-free', 't-edit', 't-brush', 't-erase'].forEach(i => document.getElementById(i).classList.remove('pri'));
  btn.classList.add('pri'); draw();
}
document.getElementById('t-poly').onclick = e => setTool('poly', e.target);
document.getElementById('t-edit').onclick = e => setTool('edit', e.target);
document.getElementById('t-free').onclick = e => setTool('free', e.target);
document.getElementById('t-brush').onclick = e => setTool('brush', e.target);
document.getElementById('t-erase').onclick = e => setTool('erase', e.target);
document.getElementById('t-hole').onclick = e => {
  S.holeMode = !S.holeMode;
  e.target.textContent = 'Hole mode: ' + (S.holeMode ? 'ON' : 'off');
  e.target.classList.toggle('pri', S.holeMode); draw();
};
document.getElementById('undo').onclick = undo;
document.getElementById('redo').onclick = redo;
document.getElementById('brush').oninput = e => { S.brush = +e.target.value; document.getElementById('bs').textContent = S.brush; };
document.getElementById('op').oninput = e => { S.opacity = e.target.value / 100; document.getElementById('opv').textContent = e.target.value; draw(); };
document.getElementById('toggle').onclick = e => {
  S.showOriginal = !S.showOriginal;
  e.target.textContent = S.showOriginal ? 'Show annotation' : 'Show original'; draw();
};
function fit() {
  const sx = stage.clientWidth / S.w, sy = stage.clientHeight / S.h;
  S.zoom = Math.min(sx, sy) * 0.95;
  S.panX = (stage.clientWidth - S.w * S.zoom) / 2;
  S.panY = (stage.clientHeight - S.h * S.zoom) / 2;
  draw();
}
document.getElementById('fit').onclick = fit;
document.getElementById('z1').onclick = () => { S.zoom = 1; fitCenter(); };
function fitCenter() {
  S.panX = (stage.clientWidth - S.w * S.zoom) / 2;
  S.panY = (stage.clientHeight - S.h * S.zoom) / 2; draw();
}
window.addEventListener('resize', draw);

/* ---------- persistence ---------- */
async function rasterPayload() {
  const out = {};
  for (const k in S.raster) out[k] = S.raster[k].toDataURL('image/png');
  return out;
}
document.getElementById('save').onclick = async () => {
  const body = { classes: S.shapes, strokes: S.strokes, rasters: await rasterPayload(), approval_status: 'PROVISIONAL' };
  const r = await fetch('/api/save', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  say(r.ok ? 'Saved (PROVISIONAL).' : 'Save failed.');
};
document.getElementById('load').onclick = loadAnnotation;
document.getElementById('export').onclick = async () => {
  say('Exporting…', 0);
  const body = { classes: S.shapes, strokes: S.strokes, rasters: await rasterPayload(), approval_status: 'PROVISIONAL' };
  const r = await fetch('/api/export', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const d = await r.json();
  say(r.ok ? `Exported to ${d.out_dir}` : ('Export failed: ' + (d.detail || '')), 7000);
};

async function loadAnnotation() {
  const r = await fetch('/api/annotation');
  if (!r.ok) return;
  const d = await r.json();
  S.undo.length = S.redo.length = 0;
  S.shapes = d.classes || {};
  S.raster = {};
  const ents = Object.entries(d.rasters || {});
  let left = ents.length;
  if (!left) { draw(); say('Loaded saved annotation.'); return; }
  for (const [k, url] of ents) {
    const c = document.createElement('canvas'); c.width = S.w; c.height = S.h;
    const im = new Image();
    im.onload = () => { c.getContext('2d').drawImage(im, 0, 0); S.raster[k] = c; if (--left === 0) { draw(); say('Loaded saved annotation.'); } };
    im.src = url;
  }
}

/* ---------- boot ---------- */
(async function boot() {
  buildSidebar();
  const meta = await (await fetch('/api/source')).json();
  S.w = meta.width; S.h = meta.height;
  const im = new Image();
  im.onload = () => {
    S.img = im; fit();
    say(`${meta.name} — ${S.w}×${S.h}. Annotations are PROVISIONAL and evaluation-only.`, 6000);
    loadAnnotation();
  };
  im.src = '/api/source/image';
})();
