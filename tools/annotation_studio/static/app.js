/* VSoul Annotation Studio — evaluation-only annotation UI.
 *
 * Coordinate contract: every stored vertex is in SOURCE-IMAGE pixel space.
 * Zoom and pan are display-only; screen coordinates are inverted through the
 * same transform before anything is stored, so a mask rasterised from the
 * saved JSON is identical regardless of the zoom used to draw it.
 */
'use strict';

const CLASSES = [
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
  return JSON.stringify({ shapes: S.shapes, rasters });
}
function pushUndo() { S.undo.push(snapshot()); if (S.undo.length > 60) S.undo.shift(); S.redo.length = 0; }
function restore(blob) {
  const d = JSON.parse(blob);
  S.shapes = d.shapes || {};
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
function rasterFor(cls) {
  if (!S.raster[cls]) {
    const c = document.createElement('canvas'); c.width = S.w; c.height = S.h;
    S.raster[cls] = c;
  }
  return S.raster[cls];
}
function paint(x, y, erase) {
  const c = rasterFor(S.cls), g = c.getContext('2d');
  g.globalCompositeOperation = erase ? 'destination-out' : 'source-over';
  g.fillStyle = '#fff';
  g.beginPath(); g.arc(x, y, S.brush / 2, 0, Math.PI * 2); g.fill();
  g.globalCompositeOperation = 'source-over';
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
    for (const k in S.raster) {
      const tint = document.createElement('canvas');
      tint.width = S.w; tint.height = S.h;
      const tg = tint.getContext('2d');
      tg.drawImage(S.raster[k], 0, 0);
      tg.globalCompositeOperation = 'source-in';
      tg.fillStyle = colourOf(k); tg.fillRect(0, 0, S.w, S.h);
      ctx.drawImage(tint, 0, 0);
    }
    for (const k in S.shapes) {
      ctx.fillStyle = colourOf(k);
      for (const sh of S.shapes[k]) {
        ctx.beginPath();
        sh.points.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]));
        ctx.closePath();
        for (const hole of (sh.holes || [])) {
          ctx.moveTo(hole[0][0], hole[0][1]);
          for (let i = hole.length - 1; i >= 0; i--) ctx.lineTo(hole[i][0], hole[i][1]);
          ctx.closePath();
        }
        ctx.fill('evenodd');
      }
    }
    ctx.globalAlpha = 1;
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
    const hasRaster = !!S.raster[c.id];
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
      d.classList.add('on'); refreshCounts();
    };
    box.appendChild(d);
  }
}

/* ---------- interaction ---------- */
function commitDraft() {
  if (!S.draft || S.draft.points.length < 3) { S.draft = null; draw(); return; }
  pushUndo();
  const cls = S.draft.cls;
  S.shapes[cls] = S.shapes[cls] || [];
  if (S.holeMode) {
    const list = S.shapes[cls];
    if (!list.length) { say('No shape in this class to cut a hole in.'); S.draft = null; draw(); return; }
    const tgt = list[list.length - 1];
    tgt.holes = tgt.holes || [];
    tgt.holes.push(S.draft.points);
  } else {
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
  } else {
    pushUndo(); paint(x, y, S.tool === 'erase'); S.painting = true;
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
  else if (S.painting && e.buttons & 1) { paint(x, y, S.tool === 'erase'); draw(); }
  hud.textContent = `x ${x.toFixed(1)}  y ${y.toFixed(1)}  ·  zoom ${(S.zoom * 100).toFixed(0)}%  ·  ${S.cls}`
    + (S.holeMode ? '  ·  HOLE' : '');
});

window.addEventListener('mouseup', () => {
  S.panning = false; S.painting = false;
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
  ['t-poly', 't-free', 't-brush', 't-erase'].forEach(i => document.getElementById(i).classList.remove('pri'));
  btn.classList.add('pri'); draw();
}
document.getElementById('t-poly').onclick = e => setTool('poly', e.target);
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
  const body = { classes: S.shapes, rasters: await rasterPayload(), approval_status: 'PROVISIONAL' };
  const r = await fetch('/api/save', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  say(r.ok ? 'Saved (PROVISIONAL).' : 'Save failed.');
};
document.getElementById('load').onclick = loadAnnotation;
document.getElementById('export').onclick = async () => {
  say('Exporting…', 0);
  const body = { classes: S.shapes, rasters: await rasterPayload(), approval_status: 'PROVISIONAL' };
  const r = await fetch('/api/export', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const d = await r.json();
  say(r.ok ? `Exported to ${d.out_dir}` : ('Export failed: ' + (d.detail || '')), 7000);
};

async function loadAnnotation() {
  const r = await fetch('/api/annotation');
  if (!r.ok) return;
  const d = await r.json();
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
