import * as ort from 'onnxruntime-web/wasm';
import { COCO_CLASSES } from './data/coco-classes.js';
import { $, $$, clamp, formatPct, toast, loadImage, wait, readFileAsDataURL, fitCanvas } from './utils.js';
import { t, getLang } from './i18n.js';
import { initLabs, takeArrival, fetchArrivalImage, makeShareDataUrl, labLabel, clearArrivalUrl } from './labs.js';

/* --------------------------------------------------------------------------
 * 常量
 * -------------------------------------------------------------------------- */
const MODEL_URL = 'model/yolov8n-seg.onnx';
const INPUT = 640;
const NUM_CLASSES = 80;
const NUM_ANCHORS = 8400; // 80×80 + 40×40 + 20×20
const NUM_COEFFS = 32; // 每个实例 32 个掩码系数
const PROTO = 160; // 原型掩码分辨率 = 640 / 4
const PROTO_AREA = PROTO * PROTO; // 25,600
const PRED_DIM = 4 + NUM_CLASSES + NUM_COEFFS; // 116
const HEADS = [
  { n: 80, stride: 8, offset: 0 },
  { n: 40, stride: 16, offset: 6400 },
  { n: 20, stride: 32, offset: 8000 },
];
const DEFAULT_CONF = 0.25;
const DEFAULT_IOU = 0.45;
const DEFAULT_MASK_THR = 0.5;
const MAX_KEEP = 60; // NMS 开启时最多保留的实例数
const MAX_DRAW = 80; // NMS 关闭时最多展示的候选框数
const MAX_MASKS = 48; // 最多为前多少个实例计算掩码（控制耗时）
const MAX_ROWS = 60; // 列表最多渲染的行数

// 实例配色：按实例序号取色，同类不同实例颜色也不同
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
function instanceColor(i) {
  return INSTANCE_PALETTE[i % INSTANCE_PALETTE.length];
}

const SAMPLES = [
  { id: 'street', file: 'samples/street.jpg', nameKey: 'dyn.sampleStreet' },
  { id: 'bear', file: 'samples/bear.jpg', nameKey: 'dyn.sampleBear' },
  { id: 'bedroom', file: 'samples/bedroom.jpg', nameKey: 'dyn.sampleBedroom' },
  { id: 'skis', file: 'samples/skis.jpg', nameKey: 'dyn.sampleSkis' },
  { id: 'living', file: 'samples/living.jpg', nameKey: 'dyn.sampleLiving' },
  { id: 'tennis', file: 'samples/tennis.jpg', nameKey: 'dyn.sampleTennis' },
  { id: 'dining', file: 'samples/dining.jpg', nameKey: 'dyn.sampleDining' },
  { id: 'crowd', file: 'samples/crowd.jpg', nameKey: 'dyn.sampleCrowd' },
];

/* --------------------------------------------------------------------------
 * 状态
 * -------------------------------------------------------------------------- */
const state = {
  session: null,
  inputName: 'images',
  outputNames: ['output0', 'output1'],
  ready: false,
  busy: false,
  pendingInfer: false,

  image: null,
  tagKind: 'sample',
  tagSample: SAMPLES[0],
  bridgeFrom: null, // 跨站带入的来源实验室 id
  share: null, // 当前图片如何传给另外两站：{kind:'url',url} | {kind:'data',dataUrl} | null
  variant: 'normal',
  letterbox: { scale: 1, padX: 0, padY: 0, drawW: INPUT, drawH: INPUT },
  timing: { pre: 0, infer: 0 },

  work: null,
  workCtx: null,
  inputData: null,

  // 每个候选框（8400 个）各取分数最高的那一类
  ix: null,
  predData: null,
  predDims: null,
  protos: null, // Float32Array(32 × 160 × 160)，原型 logits（原始值，未过 sigmoid）

  params: { conf: DEFAULT_CONF, iou: DEFAULT_IOU, nms: true, boxes: true, maskThr: DEFAULT_MASK_THR },

  filteredCount: 0,
  detections: [],
  selected: -1,
  maskCache: new Map(), // anchor → Float32Array(25,600) 原始概率
  maskCv: null,

  subscribers: [],
};

let labsCtl = null; // 跨站联动控制器，在 initSegmenter() 里赋值

/* --------------------------------------------------------------------------
 * 模型状态与错误
 * -------------------------------------------------------------------------- */
function setModelBadge(kind) {
  const badge = $('#modelBadge');
  const text = $('#modelStatusText');
  const pill = $('#navModelPill');
  const pillText = $('#navModelText');
  const keyMap = {
    loading: 'nav.modelLoading',
    ready: 'nav.modelReady',
    running: 'nav.modelRunning',
    error: 'nav.modelError',
  };
  if (badge) badge.dataset.state = kind;
  if (pill) pill.dataset.state = kind;
  const label = t(keyMap[kind] || keyMap.loading);
  if (text) text.textContent = label;
  if (pillText) pillText.textContent = label;
}

function showError(message) {
  $('#resultLoading').hidden = true;
  $('#resultLive').hidden = true;
  const errorBox = $('#resultError');
  errorBox.hidden = false;
  $('#errorText').textContent = message;
}

function showLive() {
  $('#resultLoading').hidden = true;
  $('#resultError').hidden = true;
  $('#resultLive').hidden = false;
}

function notifySubscribers() {
  state.subscribers.forEach((fn) => {
    try {
      fn();
    } catch (err) {
      console.warn('[seg-lab] subscriber error', err);
    }
  });
}

/* --------------------------------------------------------------------------
 * 模型加载（onnxruntime-web / wasm 后端）
 * -------------------------------------------------------------------------- */
async function loadModel() {
  setModelBadge('loading');
  try {
    ort.env.logLevel = 'error';
    ort.env.wasm.numThreads = 1; // 单线程：无需跨源隔离头（GitHub Pages 默认没有 COOP/COEP）
    ort.env.wasm.proxy = false;
    ort.env.wasm.wasmPaths = new URL('vendor/ort/', document.baseURI).href;

    const res = await fetch(MODEL_URL);
    if (!res.ok) throw new Error('model fetch failed: HTTP ' + res.status);
    const buf = await res.arrayBuffer();
    const session = await ort.InferenceSession.create(buf, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    state.session = session;
    state.inputName = session.inputNames[0];
    state.outputNames = session.outputNames;
    state.ready = true;
    setModelBadge('ready');
  } catch (err) {
    console.error('[seg-lab] model load failed:', err);
    state.ready = false;
    setModelBadge('error');
    showError(t('dyn.errModel'));
    throw err;
  }
}

/* --------------------------------------------------------------------------
 * 预处理：letterbox → 640×640 → NCHW Float32
 * -------------------------------------------------------------------------- */
function prepareInput() {
  const img = state.image;
  const w = img.naturalWidth || img.width;
  const h = img.naturalHeight || img.height;
  const scale = Math.min(INPUT / w, INPUT / h);
  const drawW = Math.max(1, Math.round(w * scale));
  const drawH = Math.max(1, Math.round(h * scale));
  const padX = Math.floor((INPUT - drawW) / 2);
  const padY = Math.floor((INPUT - drawH) / 2);

  const ctx = state.workCtx;
  ctx.filter = 'none';
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.fillStyle = '#727272'; // YOLO 官方 letterbox 的补边灰 (114,114,114)
  ctx.fillRect(0, 0, INPUT, INPUT);

  if (state.variant === 'blur') ctx.filter = 'blur(5px)';
  if (state.variant !== 'pixel') {
    ctx.drawImage(img, padX, padY, drawW, drawH);
    ctx.filter = 'none';
  } else {
    ctx.filter = 'none';
    // 马赛克：先缩到 32×32，再放大回补边后的区域
    const tiny = document.createElement('canvas');
    tiny.width = 32;
    tiny.height = 32;
    const tctx = tiny.getContext('2d');
    tctx.imageSmoothingEnabled = true;
    tctx.drawImage(img, 0, 0, 32, 32);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(tiny, 0, 0, 32, 32, padX, padY, drawW, drawH);
    ctx.imageSmoothingEnabled = true;
  }

  if (state.variant === 'gray') {
    const region = ctx.getImageData(padX, padY, drawW, drawH);
    const d = region.data;
    for (let i = 0; i < d.length; i += 4) {
      const g = Math.round(0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]);
      d[i] = g;
      d[i + 1] = g;
      d[i + 2] = g;
    }
    ctx.putImageData(region, padX, padY);
  }

  // 读出像素 → NCHW，归一化到 [0, 1]
  const rgba = ctx.getImageData(0, 0, INPUT, INPUT).data;
  const out = state.inputData;
  const plane = INPUT * INPUT;
  for (let i = 0, n = plane, p = 0; i < n; i++, p += 4) {
    out[i] = rgba[p] / 255;
    out[n + i] = rgba[p + 1] / 255;
    out[2 * n + i] = rgba[p + 2] / 255;
  }
  return { scale, padX, padY, drawW, drawH };
}

/* --------------------------------------------------------------------------
 * 解码：[1, 116, 8400] → 每个候选框的 (cx, cy, w, h, 最高类别, 分数)
 * 116 = 4 坐标 + 80 类分数 + 32 掩码系数
 * -------------------------------------------------------------------------- */
function decodeOutput(data, dims) {
  const channelFirst = dims.length === 3 && dims[1] === PRED_DIM;
  const chStride = channelFirst ? dims[2] : 1;
  const anStride = channelFirst ? 1 : PRED_DIM;
  const anchors = channelFirst ? dims[2] : dims[1];
  const count = Math.min(anchors, NUM_ANCHORS);

  const ix = state.ix;
  for (let i = 0; i < count; i++) {
    const base = i * anStride;
    ix.cx[i] = data[base];
    ix.cy[i] = data[base + chStride];
    ix.w[i] = data[base + 2 * chStride];
    ix.h[i] = data[base + 3 * chStride];
    let bestCls = 0;
    let bestScore = -1;
    for (let c = 0; c < NUM_CLASSES; c++) {
      const s = data[base + (4 + c) * chStride];
      if (s > bestScore) {
        bestScore = s;
        bestCls = c;
      }
    }
    ix.score[i] = bestScore;
    ix.cls[i] = bestCls;
  }
  for (let i = count; i < NUM_ANCHORS; i++) ix.score[i] = 0;

  state.predData = data;
  state.predDims = dims;
  state.predChannelFirst = channelFirst;
  state.predChStride = chStride;
  state.predAnStride = anStride;
}

/* --------------------------------------------------------------------------
 * 原型掩码：output1 [1, 32, 160, 160] → 原始 logits
 * -------------------------------------------------------------------------- */
function decodeProtos(data) {
  // output1 [1, 32, 160, 160] 是原型 logits（末层 SiLU 后的原始值，有正有负）。
  // 不要在这里提前过 sigmoid：YOLOv8 的算法是 sigmoid(Σ c_i · P_i)，sigmoid 只做一次，放在加权求和之后。
  const out = state.protos || new Float32Array(NUM_COEFFS * PROTO_AREA);
  const n = Math.min(out.length, data.length);
  for (let i = 0; i < n; i++) out[i] = data[i];
  state.protos = out;
}

/* --------------------------------------------------------------------------
 * 掩码合成：32 个系数 × 32 张原型 → sigmoid → 每个像素 0–1 的概率
 * -------------------------------------------------------------------------- */
function coeffsOf(anchor) {
  const { predData, predChStride, predAnStride } = state;
  const coeffs = new Float32Array(NUM_COEFFS);
  for (let c = 0; c < NUM_COEFFS; c++) {
    coeffs[c] = predData[(4 + NUM_CLASSES + c) * predChStride + anchor * predAnStride];
  }
  return coeffs;
}

export function composeMask(coeffs, protos, indices = null) {
  const logits = new Float32Array(PROTO_AREA);
  for (let c = 0; c < NUM_COEFFS; c++) {
    if (indices && !indices.includes(c)) continue;
    const k = coeffs[c];
    if (k === 0) continue;
    const off = c * PROTO_AREA;
    for (let p = 0; p < PROTO_AREA; p++) logits[p] += k * protos[off + p];
  }
  for (let p = 0; p < PROTO_AREA; p++) {
    logits[p] = 1 / (1 + Math.exp(-logits[p]));
  }
  return logits;
}

function maskFor(anchor, coeffs) {
  let mask = state.maskCache.get(anchor);
  if (!mask) {
    mask = composeMask(coeffs, state.protos);
    state.maskCache.set(anchor, mask);
  }
  return mask;
}

/* --------------------------------------------------------------------------
 * 锚点索引 → 所属网格（80/40/20）与行列
 * -------------------------------------------------------------------------- */
export function anchorToCell(anchor) {
  for (const head of HEADS) {
    if (anchor < head.offset + head.n * head.n) {
      const local = anchor - head.offset;
      return { n: head.n, stride: head.stride, row: Math.floor(local / head.n), col: local % head.n };
    }
  }
  return null;
}

/* --------------------------------------------------------------------------
 * 过滤 + NMS（同类之间比较 IoU），并为保留的实例合成掩码
 * -------------------------------------------------------------------------- */
function iouXYWH(a, b) {
  const ax1 = a.cx - a.w / 2;
  const ay1 = a.cy - a.h / 2;
  const ax2 = a.cx + a.w / 2;
  const ay2 = a.cy + a.h / 2;
  const bx1 = b.cx - b.w / 2;
  const by1 = b.cy - b.h / 2;
  const bx2 = b.cx + b.w / 2;
  const by2 = b.cy + b.h / 2;
  const iw = Math.max(0, Math.min(ax2, bx2) - Math.max(ax1, bx1));
  const ih = Math.max(0, Math.min(ay2, by2) - Math.max(ay1, by1));
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const areaA = Math.max(0, ax2 - ax1) * Math.max(0, ay2 - ay1);
  const areaB = Math.max(0, bx2 - bx1) * Math.max(0, by2 - by1);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

function computeDetections() {
  const { conf, iou, nms } = state.params;
  const ix = state.ix;
  const filtered = [];
  for (let i = 0; i < NUM_ANCHORS; i++) {
    if (ix.score[i] >= conf) {
      filtered.push({
        anchor: i,
        cls: ix.cls[i],
        score: ix.score[i],
        cx: ix.cx[i],
        cy: ix.cy[i],
        w: ix.w[i],
        h: ix.h[i],
      });
    }
  }
  filtered.sort((a, b) => b.score - a.score);

  let kept;
  if (nms) {
    kept = [];
    const byClass = new Map();
    for (const cand of filtered) {
      const prev = byClass.get(cand.cls);
      let duplicate = false;
      if (prev) {
        for (const k of prev) {
          if (iouXYWH(cand, k) > iou) {
            duplicate = true;
            break;
          }
        }
      }
      if (duplicate) continue;
      kept.push(cand);
      if (prev) prev.push(cand);
      else byClass.set(cand.cls, [cand]);
      if (kept.length >= MAX_KEEP) break;
    }
  } else {
    kept = filtered.slice(0, MAX_DRAW);
  }

  // 为前 MAX_MASKS 个框合成掩码（其余只画框，节省时间）
  kept.forEach((det, i) => {
    if (i >= MAX_MASKS || !state.protos || !state.predData) {
      det.coeffs = null;
      det.mask = null;
      return;
    }
    det.coeffs = coeffsOf(det.anchor);
    det.mask = maskFor(det.anchor, det.coeffs);
  });

  state.filteredCount = filtered.length;
  state.detections = kept;
  state.selected = -1;
}

/* --------------------------------------------------------------------------
 * 掩码统计：某个实例在给定阈值下的像素数与面积占比
 * -------------------------------------------------------------------------- */
function cropBounds160(det, pad = 0) {
  const x1 = clamp(Math.floor((det.cx - det.w / 2) / 4) - pad, 0, PROTO);
  const y1 = clamp(Math.floor((det.cy - det.h / 2) / 4) - pad, 0, PROTO);
  const x2 = clamp(Math.ceil((det.cx + det.w / 2) / 4) + pad, 0, PROTO);
  const y2 = clamp(Math.ceil((det.cy + det.h / 2) / 4) + pad, 0, PROTO);
  return { x1, y1, x2, y2 };
}

function srcArea() {
  const img = state.image;
  const w = img.naturalWidth || img.width;
  const h = img.naturalHeight || img.height;
  return w * h;
}

// 160×160 的一个像素对应原图多少个像素
function protoPixelArea() {
  const k = 4 / state.letterbox.scale;
  return k * k;
}

function maskStats(det, thr) {
  if (!det.mask) return { px: 0, pct: 0, proto: 0 };
  const { x1, y1, x2, y2 } = cropBounds160(det);
  let n = 0;
  for (let y = y1; y < y2; y++) {
    const row = y * PROTO;
    for (let x = x1; x < x2; x++) {
      if (det.mask[row + x] > thr) n++;
    }
  }
  const px = Math.round(n * protoPixelArea());
  return { px, pct: px / srcArea(), proto: n };
}

function computeCoverage() {
  const thr = state.params.maskThr;
  const union = new Uint8Array(PROTO_AREA);
  for (const det of state.detections) {
    if (!det.mask) continue;
    const { x1, y1, x2, y2 } = cropBounds160(det);
    for (let y = y1; y < y2; y++) {
      const row = y * PROTO;
      for (let x = x1; x < x2; x++) {
        if (det.mask[row + x] > thr) union[row + x] = 1;
      }
    }
  }
  let n = 0;
  for (let i = 0; i < PROTO_AREA; i++) n += union[i];
  return (n * protoPixelArea()) / srcArea();
}

/* --------------------------------------------------------------------------
 * 绘制工具
 * -------------------------------------------------------------------------- */
function roundRect(ctx, x, y, w, h, r) {
  const rr = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.arcTo(x + w, y, x + w, y + h, rr);
  ctx.arcTo(x + w, y + h, x, y + h, rr);
  ctx.arcTo(x, y + h, x, y, rr);
  ctx.arcTo(x, y, x + w, y, rr);
  ctx.closePath();
}

function className(cls) {
  return getLang() === 'zh' ? COCO_CLASSES[cls][1] : COCO_CLASSES[cls][0];
}

function displayBox(det) {
  const lb = state.letterbox;
  const srcW = state.image.naturalWidth || state.image.width;
  const srcH = state.image.naturalHeight || state.image.height;
  const x1 = clamp((det.cx - det.w / 2 - lb.padX) / lb.scale, 0, srcW);
  const y1 = clamp((det.cy - det.h / 2 - lb.padY) / lb.scale, 0, srcH);
  const x2 = clamp((det.cx + det.w / 2 - lb.padX) / lb.scale, 0, srcW);
  const y2 = clamp((det.cy + det.h / 2 - lb.padY) / lb.scale, 0, srcH);
  return [x1, y1, x2, y2];
}

function hexToRgb(hex) {
  const h = hex.replace('#', '');
  return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
}

/* --------------------------------------------------------------------------
 * 画布渲染：原图 + 每个实例的遮罩（160×160 着色后放大贴回）+ 可选检测框
 * -------------------------------------------------------------------------- */
function renderStage() {
  if (!state.image) return;
  const wrap = $('#stageWrap');
  const canvas = $('#stageCanvas');
  const srcW = state.image.naturalWidth || state.image.width;
  const srcH = state.image.naturalHeight || state.image.height;
  if (!wrap || !canvas || wrap.clientWidth < 10) return;

  let dw = Math.max(200, wrap.clientWidth);
  let dh = dw * (srcH / srcW);
  const maxH = 540;
  if (dh > maxH) {
    dh = maxH;
    dw = maxH * (srcW / srcH);
  }
  const ctx = fitCanvas(canvas, Math.round(dw), Math.round(dh));
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(state.image, 0, 0, dw, dh);

  const S = dh / srcH; // 源图坐标 → 显示坐标
  const dets = state.detections;
  const { nms, boxes, maskThr } = state.params;
  const sel = state.selected;
  const lb = state.letterbox;

  // 0) 选中实例的来源网格
  if (sel >= 0 && dets[sel]) {
    const cell = anchorToCell(dets[sel].anchor);
    if (cell) {
      const cx1 = ((cell.col * cell.stride - lb.padX) / lb.scale) * S;
      const cy1 = ((cell.row * cell.stride - lb.padY) / lb.scale) * S;
      const cw = (cell.stride / lb.scale) * S;
      ctx.save();
      ctx.fillStyle = 'rgba(244, 197, 91, 0.16)';
      ctx.strokeStyle = '#F4C55B';
      ctx.lineWidth = 1.6;
      ctx.setLineDash([5, 4]);
      ctx.fillRect(cx1, cy1, cw, cw);
      ctx.strokeRect(cx1, cy1, cw, cw);
      ctx.setLineDash([]);
      const tag = `${cell.n}×${cell.n}`;
      ctx.font = '700 11px "Space Grotesk", sans-serif';
      const tw = ctx.measureText(tag).width + 10;
      roundRect(ctx, cx1, cy1 - 18, tw, 16, 4);
      ctx.fillStyle = '#F4C55B';
      ctx.fill();
      ctx.fillStyle = '#13211F';
      ctx.textBaseline = 'middle';
      ctx.fillText(tag, cx1 + 5, cy1 - 9.5);
      ctx.restore();
    }
  }

  // 1) 遮罩：低分先画，选中实例最后画
  const maskCv = state.maskCv;
  const mctx = maskCv.getContext('2d');
  const destX = (-lb.padX / lb.scale) * S;
  const destY = (-lb.padY / lb.scale) * S;
  const destW = (INPUT / lb.scale) * S;
  const destH = (INPUT / lb.scale) * S;

  for (let i = dets.length - 1; i >= 0; i--) {
    const det = dets[i];
    if (!det.mask) continue;
    const isSel = i === sel;
    const alpha = sel >= 0 ? (isSel ? 0.74 : 0.14) : nms ? 0.56 : 0.34;
    const [r, g, b] = hexToRgb(instanceColor(i));
    const { x1, y1, x2, y2 } = cropBounds160(det);
    const img = new ImageData(PROTO, PROTO);
    const data = img.data;
    const aVal = Math.round(alpha * 255);
    for (let y = y1; y < y2; y++) {
      const row = y * PROTO;
      for (let x = x1; x < x2; x++) {
        if (det.mask[row + x] > maskThr) {
          const p = (row + x) * 4;
          data[p] = r;
          data[p + 1] = g;
          data[p + 2] = b;
          data[p + 3] = aVal;
        }
      }
    }
    mctx.clearRect(0, 0, PROTO, PROTO);
    mctx.putImageData(img, 0, 0);
    ctx.drawImage(maskCv, 0, 0, PROTO, PROTO, destX, destY, destW, destH);
  }

  // 2) 检测框与标签
  for (let i = dets.length - 1; i >= 0; i--) {
    const det = dets[i];
    const isSel = i === sel;
    if (!boxes && !isSel) continue;
    const [x1, y1, x2, y2] = displayBox(det);
    const x = x1 * S;
    const y = y1 * S;
    const w = Math.max(1, (x2 - x1) * S);
    const h = Math.max(1, (y2 - y1) * S);
    const color = instanceColor(i);
    const isCand = !nms;

    ctx.save();
    ctx.lineWidth = isSel ? 3.4 : isCand ? 1.3 : 2;
    ctx.strokeStyle = isSel ? '#F4C55B' : color;
    if (isSel) {
      ctx.shadowColor = 'rgba(244, 197, 91, 0.75)';
      ctx.shadowBlur = 10;
    }
    roundRect(ctx, x, y, w, h, 4);
    ctx.stroke();
    ctx.restore();

    if (isCand && !isSel && i >= 14) continue; // 候选模式只标注前 14 个，避免刷屏
    const label = `${className(det.cls)} ${Math.round(det.score * 100)}%`;
    ctx.font = '700 12px "Space Grotesk", "Noto Sans SC Variable", sans-serif';
    const tw = ctx.measureText(label).width + 14;
    const lh = 20;
    let lx = clamp(x, 2, Math.max(2, dw - tw - 2));
    let ly = y - lh - 3;
    if (ly < 2) ly = y + 3;
    ctx.save();
    roundRect(ctx, lx, ly, tw, lh, 5);
    ctx.fillStyle = isSel ? '#F4C55B' : color;
    ctx.fill();
    ctx.fillStyle = isSel ? '#13211F' : '#FFFFFF';
    ctx.textBaseline = 'middle';
    ctx.fillText(label, lx + 7, ly + lh / 2 + 0.5);
    ctx.restore();
  }
}

/* 输入区右下角的 160×160 原生掩码预览（灰度，展示真实分辨率） */
function renderNative() {
  const canvas = $('#nativeMask');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#16201e';
  ctx.fillRect(0, 0, PROTO, PROTO);
  const dets = state.detections;
  const idx = state.selected >= 0 && dets[state.selected] ? state.selected : 0;
  const det = dets[idx];
  if (!det || !det.mask) return;
  const img = new ImageData(PROTO, PROTO);
  const d = img.data;
  const { x1, y1, x2, y2 } = cropBounds160(det);
  for (let y = y1; y < y2; y++) {
    const row = y * PROTO;
    for (let x = x1; x < x2; x++) {
      const v = Math.round(det.mask[row + x] * 255);
      const p = (row + x) * 4;
      d[p] = v;
      d[p + 1] = v;
      d[p + 2] = v;
      d[p + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

/* --------------------------------------------------------------------------
 * 界面更新
 * -------------------------------------------------------------------------- */
function stageTagText() {
  if (state.tagKind === 'sample') {
    const name = t(state.tagSample.nameKey);
    return t('dyn.sampleTag', { name });
  }
  if (state.tagKind === 'bridge') return t('dyn.bridgeTag', { from: labLabel(state.bridgeFrom) });
  return t('dyn.uploadTag');
}

function inputMetaText() {
  const img = state.image;
  if (!img) return '';
  const w = img.naturalWidth || img.width;
  const h = img.naturalHeight || img.height;
  const key = state.tagKind === 'sample' ? 'dyn.sampleMeta' : state.tagKind === 'bridge' ? 'dyn.bridgeMeta' : 'dyn.uploadMeta';
  return t(key, { w, h });
}

function selInfoHTML(i) {
  const det = state.detections[i];
  if (!det) return '';
  const cell = anchorToCell(det.anchor);
  const [x1, y1, x2, y2] = displayBox(det);
  const color = instanceColor(i);
  const zh = COCO_CLASSES[det.cls][1];
  const en = COCO_CLASSES[det.cls][0];
  const gridText = cell ? t('dyn.selGrid', { n: cell.n, row: cell.row, col: cell.col }) : '';
  const stats = maskStats(det, state.params.maskThr);
  return `
    <span class="sel-dot" style="background:${color}"></span>
    <div class="sel-text">
      <b>${zh} <small>${en}</small></b>
      <span>${t('dyn.selAnchor', { n: det.anchor })} · ${gridText}</span>
      <span>${t('dyn.selBox', { x1: Math.round(x1), y1: Math.round(y1), x2: Math.round(x2), y2: Math.round(y2) })} · ${formatPct(det.score, 0)}</span>
      <span>${t('dyn.selMask', { px: stats.px.toLocaleString('en-US'), pct: formatPct(stats.pct, 1) })}</span>
    </div>`;
}

function renderList() {
  const list = $('#instList');
  const empty = $('#instEmpty');
  const meta = $('#instCountMeta');
  const selInfo = $('#selInfo');
  const dets = state.detections;
  const nms = state.params.nms;
  const thr = state.params.maskThr;

  list.innerHTML = '';
  const rows = dets.slice(0, MAX_ROWS);
  rows.forEach((det, i) => {
    const li = document.createElement('li');
    li.className = 'det-item' + (i === state.selected ? ' is-active' : '');
    li.dataset.idx = String(i);
    li.tabIndex = 0;
    li.setAttribute('role', 'button');
    const stats = maskStats(det, thr);
    const areaText = !det.mask ? '—' : stats.px > 0 && stats.pct < 0.005 ? '<1%' : formatPct(stats.pct, 0);
    li.innerHTML = `
      <span class="det-chip" style="background:${instanceColor(i)}"></span>
      <span class="det-name"><b>${COCO_CLASSES[det.cls][1]}</b><small>${COCO_CLASSES[det.cls][0]}</small></span>
      <span class="det-area">${areaText}</span>
      <span class="det-pct">${formatPct(det.score, 0)}</span>`;
    list.appendChild(li);
  });

  if (dets.length > rows.length) {
    const li = document.createElement('li');
    li.className = 'det-more';
    li.textContent = t('dyn.instMore', { n: dets.length - rows.length });
    list.appendChild(li);
  }

  empty.hidden = dets.length > 0;
  if (!dets.length) empty.textContent = t(nms ? 'demo.instEmpty' : 'demo.instEmptyCand');
  meta.textContent = t(nms ? 'demo.instCount' : 'demo.instCountCand', { n: dets.length });

  if (state.selected >= 0 && dets[state.selected]) {
    selInfo.hidden = false;
    selInfo.innerHTML = selInfoHTML(state.selected);
  } else {
    selInfo.hidden = true;
  }
}

function renderStats() {
  const { nms, conf, iou } = state.params;
  const nf = (n) => n.toLocaleString('en-US');
  $('#statRaw').textContent = nf(NUM_ANCHORS);
  $('#statFiltered').textContent = nf(state.filteredCount);
  $('#statKept').textContent = nf(state.detections.length);
  $('#statFilterLabel').textContent = t('demo.statFilter');
  $('#statKeepLabel').textContent = t(nms ? 'demo.statKeep' : 'demo.statKeepOff');
  $('#confValue').textContent = conf.toFixed(2);
  $('#iouValue').textContent = iou.toFixed(2);
  const total = state.timing.infer + state.timing.pre;
  $('#runMeta').textContent = t('dyn.runMeta', {
    s: (total / 1000).toFixed(2),
    n: state.detections.length,
    c: formatPct(computeCoverage(), 1),
  });
}

function refreshAll() {
  renderStats();
  renderList();
  renderStage();
  renderNative();
  const tag = $('#stageTag');
  if (tag) tag.textContent = stageTagText();
  const meta = $('#inputMeta');
  if (meta && state.image) meta.textContent = inputMetaText();
}

/* --------------------------------------------------------------------------
 * 推理
 * -------------------------------------------------------------------------- */
async function runInference() {
  if (!state.ready || !state.image) return;
  if (state.busy) {
    state.pendingInfer = true;
    return;
  }
  state.busy = true;
  state.pendingInfer = false;
  setModelBadge('running');
  document.body.classList.add('is-inferring');
  await wait(30);

  try {
    const t0 = performance.now();
    state.letterbox = prepareInput();
    const t1 = performance.now();
    const tensor = new ort.Tensor('float32', state.inputData, [1, 3, INPUT, INPUT]);
    const results = await state.session.run({ [state.inputName]: tensor });
    const t2 = performance.now();

    state.maskCache.clear();
    for (const name of state.outputNames) {
      const out = results[name];
      if (!out) continue;
      if (out.dims.length === 4) decodeProtos(out.data); // [1, 32, 160, 160]
      else decodeOutput(out.data, out.dims); // [1, 116, 8400]
    }

    state.timing = { pre: t1 - t0, infer: t2 - t1 };
    computeDetections();
    showLive();
    refreshAll();
    notifySubscribers();
  } catch (err) {
    console.error('[seg-lab] inference failed:', err);
    setModelBadge('ready');
    showError(t('dyn.errInfer'));
  } finally {
    state.busy = false;
    document.body.classList.remove('is-inferring');
    if ($('#resultError').hidden) {
      setModelBadge('ready');
      renderStats();
    }
    if (state.pendingInfer) runInference();
  }
}

/* --------------------------------------------------------------------------
 * 图片切换
 * -------------------------------------------------------------------------- */
function applyImage(img, meta) {
  state.image = img;
  state.tagKind = meta.kind;
  if (meta.sample) state.tagSample = meta.sample;
  state.bridgeFrom = meta.from || null;
  state.share = meta.share || null;
  state.variant = 'normal';
  state.selected = -1;
  state.detections = [];
  state.filteredCount = 0;
  state.timing = { pre: 0, infer: 0 };
  state.protos = null;
  state.maskCache.clear();

  // 高亮当前示例缩略图
  $$('#sampleStrip .sample-thumb').forEach((b) => {
    b.classList.toggle('is-active', meta.kind === 'sample' && b.dataset.sample === meta.sample.id);
  });

  // 同步“视力测试”分段按钮回原图
  $$('#modeControl .seg-btn').forEach((b) => {
    const active = b.dataset.mode === 'normal';
    b.classList.toggle('is-active', active);
    b.setAttribute('aria-pressed', active ? 'true' : 'false');
  });
  const modeDesc = $('#modeDesc');
  if (modeDesc) modeDesc.textContent = t('dyn.modeDescNormal');

  $('#dropPlaceholder').hidden = true;
  $('#stageTag').textContent = stageTagText();
  $('#inputMeta').textContent = inputMetaText();
  renderStage();
  renderNative();
  notifySubscribers();
  if (labsCtl) {
    if (meta.kind !== 'bridge') labsCtl.hideArrival();
    labsCtl.refresh();
  }
}

async function loadSample(sample) {
  try {
    const img = await loadImage(sample.file);
    applyImage(img, {
      kind: 'sample',
      sample,
      share: { kind: 'url', url: new URL(sample.file, location.href).href },
    });
    renderNativeMaskReset();
    await runInference();
  } catch (err) {
    console.warn('[seg-lab] sample failed:', err);
    toast(t('dyn.errSample'));
  }
}

function renderNativeMaskReset() {
  const canvas = $('#nativeMask');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#16201e';
  ctx.fillRect(0, 0, PROTO, PROTO);
}

async function handleFile(file) {
  if (!file) return;
  if (!/^image\//.test(file.type)) {
    toast(t('dyn.toastNotImage'));
    return;
  }
  if (file.size > 25 * 1024 * 1024) {
    toast(t('dyn.toastTooLarge'));
    return;
  }
  try {
    const url = await readFileAsDataURL(file);
    const img = await loadImage(url);
    const shared = makeShareDataUrl(img, img.naturalWidth, img.naturalHeight);
    applyImage(img, { kind: 'upload', share: shared ? { kind: 'data', dataUrl: shared } : null });
    renderNativeMaskReset();
    await runInference();
  } catch (err) {
    console.warn('[seg-lab] upload failed:', err);
    toast(t('dyn.toastUnreadable'));
  }
}

/* ---------- 跨站接力：加载从另外两个实验室带过来的同一张图片 ---------- */
async function loadArrival(arrival) {
  try {
    const img = await fetchArrivalImage(arrival);
    const share =
      arrival.kind === 'url' ? { kind: 'url', url: arrival.url } : { kind: 'data', dataUrl: arrival.url };
    applyImage(img, { kind: 'bridge', from: arrival.from, share });
    renderNativeMaskReset();
    return true;
  } catch (err) {
    console.warn('[seg-lab] shared image failed:', err);
    return false;
  }
}

/* --------------------------------------------------------------------------
 * 初始化
 * -------------------------------------------------------------------------- */
export function initSegmenter() {
  // 跨站联动：顶部系列条、结果区「同图接力」与到达横幅
  labsCtl = initLabs({
    getShare: () => state.share,
    getDefault: () => loadSample(SAMPLES[0]),
  });

  // 工作画布与缓冲
  state.work = document.createElement('canvas');
  state.work.width = INPUT;
  state.work.height = INPUT;
  state.workCtx = state.work.getContext('2d', { willReadFrequently: true });
  state.inputData = new Float32Array(3 * INPUT * INPUT);
  state.maskCv = document.createElement('canvas');
  state.maskCv.width = PROTO;
  state.maskCv.height = PROTO;
  state.ix = {
    cx: new Float32Array(NUM_ANCHORS),
    cy: new Float32Array(NUM_ANCHORS),
    w: new Float32Array(NUM_ANCHORS),
    h: new Float32Array(NUM_ANCHORS),
    score: new Float32Array(NUM_ANCHORS),
    cls: new Uint8Array(NUM_ANCHORS),
  };

  /* ---------- 文件选择与拖拽 ---------- */
  const fileInput = $('#fileInput');
  const openPicker = () => fileInput.click();
  $('#uploadBtn')?.addEventListener('click', openPicker);
  $('#heroUploadBtn')?.addEventListener('click', openPicker);
  fileInput.addEventListener('change', () => {
    handleFile(fileInput.files && fileInput.files[0]);
    fileInput.value = '';
  });

  const dropzone = $('#dropzone');
  dropzone.addEventListener('click', (e) => {
    if (e.target.closest('button, a, input')) return;
    openPicker();
  });
  dropzone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      openPicker();
    }
  });
  ['dragenter', 'dragover'].forEach((ev) =>
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.add('is-dragover');
    })
  );
  ['dragleave', 'drop'].forEach((ev) =>
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.remove('is-dragover');
    })
  );
  dropzone.addEventListener('drop', (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) handleFile(file);
  });

  /* ---------- 示例图 ---------- */
  const strip = $('#sampleStrip');
  SAMPLES.forEach((sample) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'sample-thumb';
    btn.dataset.sample = sample.id;
    btn.innerHTML = `<img src="${sample.file}" alt="" loading="lazy" width="96" height="72" /><span>${t(sample.nameKey)}</span>`;
    btn.addEventListener('click', () => {
      if (state.busy) return;
      loadSample(sample);
    });
    strip.appendChild(btn);
  });

  /* ---------- 阈值与开关 ---------- */
  const confSlider = $('#confSlider');
  const iouSlider = $('#iouSlider');
  const maskSlider = $('#maskSlider');
  const nmsToggle = $('#nmsToggle');
  const boxToggle = $('#boxToggle');

  // 置信度 / IoU / NMS：重算候选实例（需要重算掩码，但掩码按 anchor 缓存）
  const onParamChange = () => {
    state.params.conf = clamp(parseFloat(confSlider.value) || DEFAULT_CONF, 0.05, 0.95);
    state.params.iou = clamp(parseFloat(iouSlider.value) || DEFAULT_IOU, 0.1, 0.9);
    state.params.nms = nmsToggle.checked;
    if (state.image && state.predData) {
      computeDetections();
      refreshAll();
      notifySubscribers();
    } else {
      renderStats();
    }
    $('#iouRow').classList.toggle('is-muted', !state.params.nms);
  };
  confSlider.addEventListener('input', onParamChange);
  iouSlider.addEventListener('input', onParamChange);
  nmsToggle.addEventListener('change', onParamChange);

  // 掩码阈值：只影响遮罩的胖瘦与统计，不重算检测、不重跑模型
  const onMaskThrChange = () => {
    state.params.maskThr = clamp(parseFloat(maskSlider.value) || DEFAULT_MASK_THR, 0.1, 0.9);
    $('#maskValue').textContent = state.params.maskThr.toFixed(2);
    if (state.image && state.detections.length) {
      renderStats();
      renderList();
      renderStage();
      if (state.selected >= 0) renderNative();
    }
  };
  maskSlider.addEventListener('input', onMaskThrChange);

  // 显示检测框：只影响绘制
  boxToggle.addEventListener('change', () => {
    state.params.boxes = boxToggle.checked;
    renderStage();
  });

  /* ---------- 视力测试 ---------- */
  $$('#modeControl .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const mode = btn.dataset.mode;
      if (!mode || mode === state.variant) return;
      state.variant = mode;
      $$('#modeControl .seg-btn').forEach((b) => {
        const active = b === btn;
        b.classList.toggle('is-active', active);
        b.setAttribute('aria-pressed', active ? 'true' : 'false');
      });
      const descKey = {
        normal: 'dyn.modeDescNormal',
        pixel: 'dyn.modeDescPixel',
        gray: 'dyn.modeDescGray',
        blur: 'dyn.modeDescBlur',
      }[mode];
      $('#modeDesc').textContent = t(descKey);
      runInference();
    });
  });

  /* ---------- 点选实例（列表与画面联动） ---------- */
  const list = $('#instList');
  const toggleSelect = (idx) => {
    state.selected = state.selected === idx ? -1 : idx;
    renderList();
    renderStage();
    renderNative();
    notifySubscribers();
  };
  list.addEventListener('click', (e) => {
    const li = e.target.closest('.det-item');
    if (!li) return;
    toggleSelect(parseInt(li.dataset.idx, 10));
  });
  list.addEventListener('keydown', (e) => {
    if (e.key !== 'Enter' && e.key !== ' ') return;
    const li = e.target.closest('.det-item');
    if (!li) return;
    e.preventDefault();
    toggleSelect(parseInt(li.dataset.idx, 10));
  });

  // 在画布上点选：优先命中“遮罩内像素”，其次命中框
  const stageCanvas = $('#stageCanvas');
  stageCanvas.addEventListener('click', (e) => {
    if (!state.image || !state.detections.length) return;
    const rect = stageCanvas.getBoundingClientRect();
    const srcW = state.image.naturalWidth || state.image.width;
    const srcH = state.image.naturalHeight || state.image.height;
    const x = (e.clientX - rect.left) * (srcW / rect.width);
    const y = (e.clientY - rect.top) * (srcH / rect.height);
    const thr = state.params.maskThr;
    const lb = state.letterbox;

    // 转为 160×160 原型坐标
    const px = Math.floor(((x * lb.scale + lb.padX) / 4));
    const py = Math.floor(((y * lb.scale + lb.padY) / 4));

    let hit = -1;
    for (let i = 0; i < state.detections.length; i++) {
      const det = state.detections[i];
      if (det.mask && px >= 0 && px < PROTO && py >= 0 && py < PROTO) {
        const { x1, y1, x2, y2 } = cropBounds160(det);
        if (px >= x1 && px < x2 && py >= y1 && py < y2 && det.mask[py * PROTO + px] > thr) {
          hit = i;
          break;
        }
      }
    }
    if (hit < 0) {
      for (let i = 0; i < state.detections.length; i++) {
        const [x1, y1, x2, y2] = displayBox(state.detections[i]);
        if (x >= x1 && x <= x2 && y >= y1 && y <= y2) {
          hit = i;
          break;
        }
      }
    }
    if (hit >= 0) toggleSelect(hit);
  });

  /* ---------- 重试与布局 ---------- */
  $('#retryBtn')?.addEventListener('click', async () => {
    $('#resultError').hidden = true;
    $('#resultLoading').hidden = false;
    $('#resultLive').hidden = true;
    try {
      if (!state.ready) await loadModel();
      await runInference();
    } catch {
      /* 已在 loadModel 中展示错误 */
    }
  });

  if ('ResizeObserver' in window) {
    const ro = new ResizeObserver(() => renderStage());
    const wrap = $('#stageWrap');
    if (wrap) ro.observe(wrap);
  } else {
    window.addEventListener('resize', renderStage);
  }

  /* ---------- 语言切换：重绘所有动态文本 ---------- */
  window.addEventListener('seg-lab:lang', () => {
    setModelBadge(state.ready ? 'ready' : 'loading');
    if (labsCtl) labsCtl.refresh();
    SAMPLES.forEach((sample) => {
      const span = strip.querySelector(`[data-sample="${sample.id}"] span`);
      if (span) span.textContent = t(sample.nameKey);
    });
    if ($('#resultLive').hidden === false) refreshAll();
    else {
      const tag = $('#stageTag');
      if (tag) tag.textContent = stageTagText();
      const meta = $('#inputMeta');
      if (meta && state.image) meta.textContent = inputMetaText();
      const descKey = {
        normal: 'dyn.modeDescNormal',
        pixel: 'dyn.modeDescPixel',
        gray: 'dyn.modeDescGray',
        blur: 'dyn.modeDescBlur',
      }[state.variant];
      $('#modeDesc').textContent = t(descKey);
    }
  });

  /* ---------- 启动 ---------- */
  renderNativeMaskReset();
  setModelBadge('loading');
  $('#maskValue').textContent = DEFAULT_MASK_THR.toFixed(2);
  $('#iouValue').textContent = DEFAULT_IOU.toFixed(2);
  $('#confValue').textContent = DEFAULT_CONF.toFixed(2);

  (async () => {
    const arrival = takeArrival();
    let arrived = false;
    if (arrival) arrived = await loadArrival(arrival);
    if (arrived) {
      labsCtl.arriveFrom(arrival.from);
    } else {
      if (arrival) {
        toast(t('labs.loadFail'));
        clearArrivalUrl();
      }
      try {
        const img = await loadImage(SAMPLES[0].file);
        applyImage(img, {
          kind: 'sample',
          sample: SAMPLES[0],
          share: { kind: 'url', url: new URL(SAMPLES[0].file, location.href).href },
        });
      } catch (err) {
        console.warn('[seg-lab] default sample failed', err);
      }
    }
    try {
      await loadModel();
      if (state.image) await runInference();
    } catch {
      /* 错误状态已展示 */
    }
  })();

  return {
    subscribe(fn) {
      state.subscribers.push(fn);
    },
    getImage() {
      return state.image;
    },
    getVariant() {
      return state.variant;
    },
    getSnapshot() {
      return {
        protos: state.protos,
        detections: state.detections,
        selected: state.selected,
        letterbox: state.letterbox,
        maskThr: state.params.maskThr,
        image: state.image,
      };
    },
  };
}
