import { $, $$, clamp, formatPct } from './utils.js';
import { t, getLang } from './i18n.js';
import { COCO_CLASSES } from './data/coco-classes.js';
import { composeMask } from './segmenter.js';

/* --------------------------------------------------------------------------
 * 03 掩码解剖台：32 张原型 + 实例的 32 个系数 → 重建掩码与 IoU
 * -------------------------------------------------------------------------- */
const PROTO = 160;
const PROTO_AREA = PROTO * PROTO;
const NUM_COEFFS = 32;

const INSTANCE_PALETTE = [
  '#FF5B2E',
  '#0C8F7B',
  '#2E63E7',
  '#B65CE8',
  '#E0457B',
  '#12A150',
  '#D98A0B',
  '#0E7FA8',
  '#7A5AF8',
  '#EF4444',
  '#0891B2',
  '#C026D3',
];
const instanceColor = (i) => INSTANCE_PALETTE[i % INSTANCE_PALETTE.length];

const state = {
  protos: null,
  protosRef: null,
  dets: [],
  selected: -1,
  k: 32,
  thr: 0.5,
  protoCells: [],
  coefCols: [],
  topk: new Set(),
  active: -1,
  letterbox: { scale: 1, padX: 0, padY: 0 },
  image: null,
  ready: false,
};

function className(cls) {
  return getLang() === 'zh' ? COCO_CLASSES[cls][1] : COCO_CLASSES[cls][0];
}

function hexToRgb(hex) {
  const h = hex.replace('#', '');
  return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
}

/* ---------- 32 张原型缩略图 ---------- */
function buildProtoCells() {
  const grid = $('#protoGrid');
  if (!grid) return;
  grid.innerHTML = '';
  state.protoCells = [];
  for (let c = 0; c < NUM_COEFFS; c++) {
    const cell = document.createElement('button');
    cell.type = 'button';
    cell.className = 'proto-cell';
    cell.dataset.p = String(c);
    cell.innerHTML = `<canvas width="64" height="64" aria-hidden="true"></canvas><span>P${c}</span>`;
    const canvas = cell.querySelector('canvas');
    grid.appendChild(cell);
    state.protoCells.push({ cell, ctx: canvas.getContext('2d') });
  }
}

function drawProtos(protos) {
  if (!protos) {
    state.protoCells.forEach(({ ctx }) => {
      ctx.fillStyle = '#101c1a';
      ctx.fillRect(0, 0, 64, 64);
    });
    return;
  }
  const off = state.protoOff || (state.protoOff = document.createElement('canvas'));
  off.width = PROTO;
  off.height = PROTO;
  const offCtx = off.getContext('2d');
  const tmp = new ImageData(PROTO, PROTO);
  const d = tmp.data;
  for (let c = 0; c < NUM_COEFFS; c++) {
    const base = c * PROTO_AREA;
    for (let p = 0; p < PROTO_AREA; p++) {
      // 原型是原始 logits（大约 -0.3 ~ 3）：把 0 ~ 1.6 拉伸成深色 → 琥珀色
      const s = clamp(protos[base + p] / 1.6, 0, 1);
      const q = p * 4;
      d[q] = Math.round(16 + (248 - 16) * s);
      d[q + 1] = Math.round(28 + (206 - 28) * s);
      d[q + 2] = Math.round(26 + (110 - 26) * s);
      d[q + 3] = 255;
    }
    offCtx.putImageData(tmp, 0, 0);
    const { ctx } = state.protoCells[c];
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(off, 0, 0, PROTO, PROTO, 0, 0, 64, 64);
  }
}

/* ---------- 32 根系数柱 ---------- */
function buildCoefCols() {
  const chart = $('#coefChart');
  if (!chart) return;
  chart.innerHTML = '';
  state.coefCols = [];
  for (let c = 0; c < NUM_COEFFS; c++) {
    const col = document.createElement('span');
    col.className = 'coef-col';
    col.dataset.c = String(c);
    col.innerHTML = `<i class="coef-bar" aria-hidden="true"></i>`;
    chart.appendChild(col);
    state.coefCols.push(col);
  }
}

function drawCoefs(coeffs) {
  if (!coeffs) {
    state.coefCols.forEach((col) => {
      col.classList.remove('is-used');
      const bar = col.querySelector('.coef-bar');
      bar.style.setProperty('--h', '0');
      bar.classList.remove('is-neg');
      col.removeAttribute('title');
    });
    return;
  }
  let maxAbs = 0;
  for (let c = 0; c < NUM_COEFFS; c++) maxAbs = Math.max(maxAbs, Math.abs(coeffs[c]));
  maxAbs = maxAbs || 1;
  state.coefCols.forEach((col, c) => {
    const v = coeffs[c];
    const bar = col.querySelector('.coef-bar');
    bar.style.setProperty('--h', clamp(Math.abs(v) / maxAbs, 0, 1).toFixed(3));
    bar.classList.toggle('is-neg', v < 0);
    const sign = v >= 0 ? '+' : '';
    col.title = `c${c} = ${sign}${v.toFixed(2)}`;
  });
}

function applyUsedHighlight() {
  state.coefCols.forEach((col, c) => col.classList.toggle('is-used', state.topk.has(c)));
  state.protoCells.forEach(({ cell }, c) => cell.classList.toggle('is-used', state.topk.has(c)));
}

/* ---------- 掩码绘制 ---------- */
function drawMask(canvas, prob, crop, thr, rgb, alpha) {
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#0f1a18';
  ctx.fillRect(0, 0, PROTO, PROTO);
  if (!prob) return;
  const img = new ImageData(PROTO, PROTO);
  const d = img.data;
  const a = Math.round(alpha * 255);
  for (let y = crop.y1; y < crop.y2; y++) {
    const row = y * PROTO;
    for (let x = crop.x1; x < crop.x2; x++) {
      if (prob[row + x] > thr) {
        const p = (row + x) * 4;
        d[p] = rgb[0];
        d[p + 1] = rgb[1];
        d[p + 2] = rgb[2];
        d[p + 3] = a;
      }
    }
  }
  ctx.putImageData(img, 0, 0);
}

function cropOf(det) {
  return {
    x1: clamp(Math.floor((det.cx - det.w / 2) / 4), 0, PROTO),
    y1: clamp(Math.floor((det.cy - det.h / 2) / 4), 0, PROTO),
    x2: clamp(Math.ceil((det.cx + det.w / 2) / 4), 0, PROTO),
    y2: clamp(Math.ceil((det.cy + det.h / 2) / 4), 0, PROTO),
  };
}

function countMask(prob, crop, thr) {
  let n = 0;
  for (let y = crop.y1; y < crop.y2; y++) {
    const row = y * PROTO;
    for (let x = crop.x1; x < crop.x2; x++) {
      if (prob[row + x] > thr) n++;
    }
  }
  return n;
}

function topKIndices(coeffs, k) {
  const order = Array.from({ length: NUM_COEFFS }, (_, i) => i).sort(
    (a, b) => Math.abs(coeffs[b]) - Math.abs(coeffs[a])
  );
  return order.slice(0, k);
}

/* ---------- 随模型切换：YOLO 用原型解剖台，Mask R-CNN / DeepLabV3 换成说明卡片 ---------- */
function syncModelSection(snap) {
  const id = snap.modelId || 'yolov8n-seg';
  const lab = document.querySelector('.anatomy-lab');
  if (lab) lab.hidden = id !== 'yolov8n-seg';
  const altM = $('#anatomyAltMaskrcnn');
  const altD = $('#anatomyAltDeeplab');
  if (altM) altM.hidden = id !== 'maskrcnn';
  if (altD) altD.hidden = id !== 'deeplabv3';
  const title = $('#anatomyTitle');
  const lead = $('#anatomyLead');
  const key = id === 'maskrcnn' ? 'mrcnn' : id === 'deeplabv3' ? 'deeplab' : null;
  if (title) title.innerHTML = t(key ? `anatomy.${key}TitleHtml` : 'anatomy.titleHtml');
  if (lead) lead.innerHTML = t(key ? `anatomy.${key}LeadHtml` : 'anatomy.leadHtml');
  const kSlider = $('#kSlider');
  const mSlider = $('#mSlider');
  if (kSlider && id !== 'yolov8n-seg') kSlider.disabled = true;
  if (mSlider && id !== 'yolov8n-seg') mSlider.disabled = true;
}

/* ---------- 主更新 ---------- */
function setEmpty(empty) {
  const kSlider = $('#kSlider');
  const mSlider = $('#mSlider');
  if (kSlider) kSlider.disabled = empty;
  if (mSlider) mSlider.disabled = empty;
  const target = $('#anatTarget');
  if (target && empty) target.textContent = t('anatomy.empty');
  if (empty) {
    state.active = -1;
    state.topk = new Set();
    drawCoefs(null);
    applyUsedHighlight();
    drawMask($('#reconTruth'), null);
    drawMask($('#reconRecon'), null);
    $('#truthArea').textContent = '—';
    $('#reconArea').textContent = '—';
    $('#reconAreaPct').textContent = '—';
    $('#truthPixels').textContent = '—';
    $('#reconIou').textContent = '—';
    $('#reconLabel').textContent = t('anatomy.reconLabelK', { k: state.k });
  }
}

function update(referenceChanged = false) {
  const snap = state.detector ? state.detector.getSnapshot() : null;
  if (!snap) return;
  syncModelSection(snap);
  state.protos = snap.protos;
  state.dets = snap.detections;
  state.selected = snap.selected;
  state.letterbox = snap.letterbox;
  state.image = snap.image;

  const dets = snap.detections || [];
  let idx = snap.selected >= 0 && dets[snap.selected] && dets[snap.selected].mask ? snap.selected : -1;
  if (idx < 0) idx = dets.findIndex((d) => d.mask && d.coeffs);

  if (idx < 0 || !snap.protos) {
    if (state.protosRef !== snap.protos || state.active !== -1) {
      state.protosRef = snap.protos;
      drawProtos(snap.protos && snap.protos.length ? snap.protos : null);
    }
    setEmpty(true);
    return;
  }

  const det = dets[idx];
  const color = instanceColor(idx);
  const rgb = hexToRgb(color);

  // 原型缩略图只在图片/推理结果变化时重画
  if (state.protosRef !== snap.protos || referenceChanged) {
    state.protosRef = snap.protos;
    drawProtos(snap.protos);
  }

  state.active = idx;
  const kEl = $('#kSlider');
  const mEl = $('#mSlider');
  if (kEl) kEl.disabled = false;
  if (mEl) mEl.disabled = false;
  const target = $('#anatTarget');
  if (target) {
    target.textContent = t('anatomy.target', {
      i: idx + 1,
      name: className(det.cls),
      pct: formatPct(det.score, 0),
    });
  }

  // 系数柱
  drawCoefs(det.coeffs);

  // 选中的前 k 张原型
  const keep = topKIndices(det.coeffs, clamp(state.k, 1, NUM_COEFFS));
  state.topk = new Set(keep);
  applyUsedHighlight();

  // 真值（32 张全用）与重建（前 k 张）
  const thr = state.thr;
  const crop = cropOf(det);
  const truth = det.mask;
  const recon = keep.length >= NUM_COEFFS ? truth : composeMask(det.coeffs, snap.protos, keep);

  drawMask($('#reconTruth'), truth, crop, thr, rgb, 0.92);
  drawMask($('#reconRecon'), recon, crop, thr, [244, 197, 91], 0.92);

  const nTruth = countMask(truth, crop, thr);
  const nRecon = countMask(recon, crop, thr);
  const inter = (() => {
    let n = 0;
    for (let y = crop.y1; y < crop.y2; y++) {
      const row = y * PROTO;
      for (let x = crop.x1; x < crop.x2; x++) {
        const p = row + x;
        if (truth[p] > thr && recon[p] > thr) n++;
      }
    }
    return n;
  })();
  const union = nTruth + nRecon - inter;
  const iou = union > 0 ? inter / union : 1;

  // 换算到原图像素
  const img = snap.image;
  const srcW = img ? img.naturalWidth || img.width : 1;
  const srcH = img ? img.naturalHeight || img.height : 1;
  const k4 = 4 / (snap.letterbox.scale || 1);
  const unit = k4 * k4;
  const srcArea = srcW * srcH || 1;
  const pxTruth = Math.round(nTruth * unit);
  const pxRecon = Math.round(nRecon * unit);

  $('#truthArea').textContent = t('anatomy.areaMeta', {
    pct: formatPct(pxTruth / srcArea, 1),
    px: pxTruth.toLocaleString('en-US'),
  });
  $('#reconArea').textContent = t('anatomy.areaMeta', {
    pct: formatPct(pxRecon / srcArea, 1),
    px: pxRecon.toLocaleString('en-US'),
  });
  $('#reconAreaPct').textContent = formatPct(pxRecon / srcArea, 1);
  $('#truthPixels').textContent = pxTruth.toLocaleString('en-US');
  $('#reconIou').textContent = iou.toFixed(3);
  $('#reconLabel').textContent = t('anatomy.reconLabelK', { k: keep.length });
  const thrSpan = $('.anat-formula .af-thr');
  if (thrSpan) thrSpan.textContent = thr.toFixed(2);
}

export function initAnatomy(detector) {
  state.detector = detector;
  buildProtoCells();
  buildCoefCols();
  drawProtos(null);
  drawCoefs(null);

  const kSlider = $('#kSlider');
  const mSlider = $('#mSlider');
  kSlider?.addEventListener('input', () => {
    state.k = clamp(parseInt(kSlider.value, 10) || NUM_COEFFS, 1, NUM_COEFFS);
    $('#kValue').textContent = String(state.k);
    update();
  });
  mSlider?.addEventListener('input', () => {
    state.thr = clamp(parseFloat(mSlider.value) || 0.5, 0.1, 0.9);
    $('#mValue').textContent = state.thr.toFixed(2);
    update();
  });

  detector.subscribe(() => update());
  window.addEventListener('seg-lab:lang', () => update(true));
  update(true);
}
