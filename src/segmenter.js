import * as ort from 'onnxruntime-web/wasm';
import { COCO_CLASSES } from './data/coco-classes.js';
import { VOC_CLASSES } from './data/voc-classes.js';
import { $, $$, clamp, formatPct, toast, loadImage, wait, readFileAsDataURL, fitCanvas } from './utils.js';
import { t, getLang } from './i18n.js';
import { initLabs, takeArrival, fetchArrivalImage, makeShareDataUrl, labLabel, clearArrivalUrl } from './labs.js';
import { SEG_MODELS, DEFAULT_SEG_MODEL_ID, getSegModel } from './models.js';

/* --------------------------------------------------------------------------
 * 常量
 * -------------------------------------------------------------------------- */
const NUM_CLASSES = 80;
const NUM_ANCHORS = 8400; // YOLOv8n-seg: 80×80 + 40×40 + 20×20
const NUM_COEFFS = 32; // 每个实例 32 个掩码系数（YOLO）
const PROTO = 160; // 内部统一掩码网格 160×160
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
const MAX_MASKS = 30; // 最多为前多少个实例计算掩码（控制耗时）
const MAX_ROWS = 60; // 列表最多渲染的行数

// Mask R-CNN 两阶段固定超参（与 TorchVision 默认值一致）
const RPN_POSITIVE_THR = 0.01;
const RPN_PRE_NMS = 2000;
const RPN_NMS_IOU = 0.7;
const MASK_M = 28; // 掩码头输出 28×28
const MASK_PAD = 1; // paste_masks_in_image 的补边圈数
const MASK_SCALE = (MASK_M + 2 * MASK_PAD) / MASK_M; // 展开系数 30/28

// ImageNet 归一化（TorchVision 模型的标准预处理）
const IMAGENET_MEAN = [0.485, 0.456, 0.406];
const IMAGENET_STD = [0.229, 0.224, 0.225];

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
  modelId: DEFAULT_SEG_MODEL_ID,
  model: getSegModel(DEFAULT_SEG_MODEL_ID),
  rt: null, // 当前模型运行时
  models: new Map(), // 已加载的运行时缓存
  ready: false,
  switching: false,
  pendingModel: null,
  busy: false,
  pendingInfer: false,
  maskBusy: false,
  maskQueued: false,
  imageSeq: 0,

  image: null,
  tagKind: 'sample',
  tagSample: SAMPLES[0],
  bridgeFrom: null, // 跨站带入的来源实验室 id
  share: null, // 当前图片如何传给另外两站：{kind:'url',url} | {kind:'data',dataUrl} | null
  variant: 'normal',
  letterbox: { scale: 1, padX: 0, padY: 0, drawW: 640, drawH: 640 },
  square: { sx: 0, sy: 0, side: 0 }, // DeepLabV3 的中心裁方形区域（源图坐标）
  timing: { pre: 0, infer: 0 },

  work: null,
  workCtx: null,
  inputData: null,

  // YOLOv8n-seg：每个候选框（8400 个）各取分数最高的那一类
  ix: null,
  predData: null,
  predDims: null,
  predChannelFirst: false,
  predChStride: 1,
  predAnStride: 1,
  protos: null, // Float32Array(32 × 160 × 160)，原型 logits（原始值，未过 sigmoid）

  // Mask R-CNN：RoI 头原始输出 + 掩码相关缓存
  raw: null, // { kind:'maskrcnn', boxes: Float32Array(B*80*4), scores: Float32Array(B*80), b, c }
  maskFeats: null, // FPN 特征张量（RPN 输出），掩码头复用
  maskStore: new Map(), // `${roi}_${cls}` → Float32Array(25,600) 掩码概率（160×160 网格）
  frcnn: { rpnAnchors: 0, roiCount: 0 },

  // DeepLabV3：160×160 类别网格
  semantic: null, // { labels: Uint8Array(25,600), counts: Int32Array(21), fgCells, fgClasses }

  params: { conf: DEFAULT_CONF, iou: DEFAULT_IOU, nms: true, boxes: true, maskThr: DEFAULT_MASK_THR },

  stats: { rawKey: 'demo.statRaw', rawValue: NUM_ANCHORS, filterKey: 'demo.statFilter', keepKey: 'demo.statKeep' },
  filteredCount: 0,
  detections: [],
  selected: -1,
  maskCache: new Map(), // YOLO: anchor → Float32Array(25,600) 原始概率
  maskCv: null,
  semCv: null,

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

function showLoading() {
  $('#resultError').hidden = true;
  $('#resultLive').hidden = true;
  $('#resultLoading').hidden = false;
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
let ortConfigured = false;
function configureOrt() {
  if (ortConfigured) return;
  ortConfigured = true;
  ort.env.logLevel = 'error';
  ort.env.wasm.numThreads = 1; // 单线程：无需跨源隔离头（GitHub Pages 默认没有 COOP/COEP）
  ort.env.wasm.proxy = false;
  ort.env.wasm.wasmPaths = new URL('vendor/ort/', document.baseURI).href;
}

async function fetchSession(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`model fetch failed: ${url} HTTP ${res.status}`);
  const buf = await res.arrayBuffer();
  return ort.InferenceSession.create(buf, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
}

async function loadRuntime(model) {
  configureOrt();
  if (model.kind === 'maskrcnn') {
    const [rpn, roi, mask] = await Promise.all([
      fetchSession(model.rpn),
      fetchSession(model.roi),
      fetchSession(model.mask),
    ]);
    return {
      kind: 'maskrcnn',
      rpn,
      roi,
      mask,
      rpnInput: rpn.inputNames[0],
      featNames: roi.inputNames.filter((n) => n.startsWith('feat')),
      maskOutName: mask.outputNames[0],
      input: model.input,
    };
  }
  const session = await fetchSession(model.files[0]);
  return {
    kind: model.kind,
    session,
    inputName: session.inputNames[0],
    outputNames: session.outputNames,
    input: model.input,
  };
}

async function ensureModel(id) {
  if (state.models.has(id)) return state.models.get(id);
  const model = getSegModel(id);
  const rt = await loadRuntime(model);
  state.models.set(id, rt);
  return rt;
}

/* --------------------------------------------------------------------------
 * 工作画布：尺寸随模型输入而变（640 / 320）
 * -------------------------------------------------------------------------- */
function setupWorkBuffers(model) {
  const S = model.input;
  if (state.work.width !== S || state.work.height !== S) {
    state.work.width = S;
    state.work.height = S;
  }
  state.workCtx = state.work.getContext('2d', { willReadFrequently: true });
  state.inputData = new Float32Array(3 * S * S);
  state.letterbox = { scale: 1, padX: 0, padY: 0, drawW: S, drawH: S };
}

function protoStride() {
  return state.model.input / PROTO;
}

/* --------------------------------------------------------------------------
 * 预处理 A（实例模型）：letterbox → S×S → NCHW Float32
 * -------------------------------------------------------------------------- */
function prepareInput(model) {
  const S = model.input;
  const img = state.image;
  const w = img.naturalWidth || img.width;
  const h = img.naturalHeight || img.height;
  const scale = Math.min(S / w, S / h);
  const drawW = Math.max(1, Math.round(w * scale));
  const drawH = Math.max(1, Math.round(h * scale));
  const padX = Math.floor((S - drawW) / 2);
  const padY = Math.floor((S - drawH) / 2);

  const ctx = state.workCtx;
  ctx.filter = 'none';
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.fillStyle = `rgb(${model.pad[0]}, ${model.pad[1]}, ${model.pad[2]})`;
  ctx.fillRect(0, 0, S, S);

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

  // 读出像素 → NCHW
  const rgba = ctx.getImageData(0, 0, S, S).data;
  const out = state.inputData;
  const plane = S * S;
  if (model.norm === 'imagenet') {
    const [mr, mg, mb] = IMAGENET_MEAN;
    const [sr, sg, sb] = IMAGENET_STD;
    for (let i = 0, p = 0; i < plane; i++, p += 4) {
      out[i] = (rgba[p] / 255 - mr) / sr;
      out[plane + i] = (rgba[p + 1] / 255 - mg) / sg;
      out[2 * plane + i] = (rgba[p + 2] / 255 - mb) / sb;
    }
  } else {
    for (let i = 0, p = 0; i < plane; i++, p += 4) {
      out[i] = rgba[p] / 255;
      out[plane + i] = rgba[p + 1] / 255;
      out[2 * plane + i] = rgba[p + 2] / 255;
    }
  }
  return { scale, padX, padY, drawW, drawH };
}

/* --------------------------------------------------------------------------
 * 预处理 B（语义分割 DeepLabV3）：中心裁正方形 → S×S → ImageNet 归一化
 * 不补边：语义分割只关心像素类别，裁掉两侧多余背景反而让主体占更多像素
 * -------------------------------------------------------------------------- */
function prepareSquareInput(model) {
  const S = model.input;
  const img = state.image;
  const w = img.naturalWidth || img.width;
  const h = img.naturalHeight || img.height;
  const side = Math.min(w, h);
  const sx = Math.floor((w - side) / 2);
  const sy = Math.floor((h - side) / 2);
  state.square = { sx, sy, side };

  const ctx = state.workCtx;
  ctx.filter = 'none';
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.fillStyle = `rgb(${model.pad[0]}, ${model.pad[1]}, ${model.pad[2]})`;
  ctx.fillRect(0, 0, S, S);

  if (state.variant === 'pixel') {
    const tiny = document.createElement('canvas');
    tiny.width = 32;
    tiny.height = 32;
    const tctx = tiny.getContext('2d');
    tctx.imageSmoothingEnabled = true;
    tctx.imageSmoothingQuality = 'high';
    tctx.drawImage(img, sx, sy, side, side, 0, 0, 32, 32);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(tiny, 0, 0, 32, 32, 0, 0, S, S);
    ctx.imageSmoothingEnabled = true;
  } else {
    if (state.variant === 'blur') {
      const bleed = Math.round(S * 0.06);
      ctx.filter = 'blur(5px)';
      ctx.drawImage(img, sx, sy, side, side, -bleed, -bleed, S + bleed * 2, S + bleed * 2);
      ctx.filter = 'none';
    } else {
      ctx.drawImage(img, sx, sy, side, side, 0, 0, S, S);
    }
    if (state.variant === 'gray') {
      const region = ctx.getImageData(0, 0, S, S);
      const d = region.data;
      for (let i = 0; i < d.length; i += 4) {
        const g = Math.round(0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]);
        d[i] = g;
        d[i + 1] = g;
        d[i + 2] = g;
      }
      ctx.putImageData(region, 0, 0);
    }
  }

  const rgba = ctx.getImageData(0, 0, S, S).data;
  const out = state.inputData;
  const plane = S * S;
  const [mr, mg, mb] = IMAGENET_MEAN;
  const [sr, sg, sb] = IMAGENET_STD;
  for (let i = 0, p = 0; i < plane; i++, p += 4) {
    out[i] = (rgba[p] / 255 - mr) / sr;
    out[plane + i] = (rgba[p + 1] / 255 - mg) / sg;
    out[2 * plane + i] = (rgba[p + 2] / 255 - mb) / sb;
  }
  return { scale: S / side, padX: 0, padY: 0, drawW: S, drawH: S };
}

/* --------------------------------------------------------------------------
 * YOLOv8n-seg 解码：[1, 116, 8400] → 每个候选框的 (cx, cy, w, h, 最高类别, 分数)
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
 * YOLO 掩码合成：32 个系数 × 32 张原型 → sigmoid → 每个像素 0–1 的概率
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
 * Mask R-CNN：RPN → JS 类无关 NMS → RoI 头（分类 + 回归）→ 掩码头 → 贴回网格
 * -------------------------------------------------------------------------- */
function iouXYXY(a, b) {
  const xx1 = Math.max(a[0], b[0]);
  const yy1 = Math.max(a[1], b[1]);
  const xx2 = Math.min(a[2], b[2]);
  const yy2 = Math.min(a[3], b[3]);
  const w = Math.max(0, xx2 - xx1);
  const h = Math.max(0, yy2 - yy1);
  const inter = w * h;
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

async function runMaskrcnn(rt, model, tensor) {
  const ro = await rt.rpn.run({ [rt.rpnInput]: tensor });
  state.maskCache.clear();
  state.maskStore.clear();
  state.maskFeats = null;

  const props = ro.proposals.data;
  const obj = ro.objectness.data;
  const N = obj.length;
  state.frcnn.rpnAnchors = N;

  // 1) objectness 过阈值 → 取前 2000
  const cand = [];
  for (let i = 0; i < N; i++) if (obj[i] > RPN_POSITIVE_THR) cand.push(i);
  cand.sort((a, b) => obj[b] - obj[a]);
  if (cand.length > RPN_PRE_NMS) cand.length = RPN_PRE_NMS;

  // 2) 类无关 NMS → 留 postNms 个 RoI
  const kept = [];
  for (const i of cand) {
    const b = [props[i * 4], props[i * 4 + 1], props[i * 4 + 2], props[i * 4 + 3]];
    let dup = false;
    for (const k of kept) {
      if (iouXYXY(b, k.b) > RPN_NMS_IOU) {
        dup = true;
        break;
      }
    }
    if (!dup) {
      kept.push({ b });
      if (kept.length >= model.postNms) break;
    }
  }
  state.frcnn.roiCount = kept.length;
  if (!kept.length) {
    state.raw = { kind: 'maskrcnn', boxes: new Float32Array(0), scores: new Float32Array(0), b: 0, c: NUM_CLASSES };
    return;
  }

  // 3) RoI 头：分类 + 回归
  const B = kept.length;
  const boxesIn = new Float32Array(B * 4);
  kept.forEach((k, j) => boxesIn.set(k.b, j * 4));
  const feats = {};
  for (const name of rt.featNames) feats[name] = ro[name];
  state.maskFeats = feats; // 掩码头还要再用一次这些 FPN 特征
  const feeds = { ...feats, boxes: new ort.Tensor('float32', boxesIn, [B, 4]) };
  const bo = await rt.roi.run(feeds);
  const boxesOut = bo.boxes_out; // [B, 80, 4]
  const scoresOut = bo.scores_out; // [B, 80]
  state.raw = {
    kind: 'maskrcnn',
    boxes: boxesOut.data,
    scores: scoresOut.data,
    b: boxesOut.dims[0],
    c: boxesOut.dims[1],
  };
}

function sigmoid(x) {
  return 1 / (1 + Math.exp(-x));
}

/**
 * 把掩码头的 28×28 logits 变成 160×160 网格上的概率图。
 * 贴法对齐 TorchVision paste_masks_in_image：
 *   1) sigmoid 得到 28×28 概率，四周各补 1 圈 0 → 30×30
 *   2) 检测框中心不变、宽高 × 30/28，再截断成整数坐标
 *   3) 把 30×30 掩码双线性放大到 (框宽, 框高) 并贴在输入坐标画布上
 * 这里不真的建 320×320 画布，而是在 160×160 网格的格子中心直接采样放大后的掩码。
 */
export function pasteMaskToGrid(logits, offset, box, strideGrid) {
  const PM = MASK_M + 2 * MASK_PAD; // 30
  const padded = new Float32Array(PM * PM);
  for (let y = 0; y < MASK_M; y++) {
    for (let x = 0; x < MASK_M; x++) {
      padded[(y + MASK_PAD) * PM + (x + MASK_PAD)] = sigmoid(logits[offset + y * MASK_M + x]);
    }
  }
  const [x1, y1, x2, y2] = box;
  const bw = x2 - x1;
  const bh = y2 - y1;
  const cx = (x1 + x2) / 2;
  const cy = (y1 + y2) / 2;
  const ex1 = Math.trunc(cx - (bw * MASK_SCALE) / 2);
  const ex2 = Math.trunc(cx + (bw * MASK_SCALE) / 2);
  const ey1 = Math.trunc(cy - (bh * MASK_SCALE) / 2);
  const ey2 = Math.trunc(cy + (bh * MASK_SCALE) / 2);
  const w = Math.max(ex2 - ex1 + 1, 1);
  const h = Math.max(ey2 - ey1 + 1, 1);

  const out = new Float32Array(PROTO_AREA);
  const gx1 = Math.max(0, Math.floor(ex1 / strideGrid));
  const gx2 = Math.min(PROTO, Math.ceil((ex1 + w) / strideGrid));
  const gy1 = Math.max(0, Math.floor(ey1 / strideGrid));
  const gy2 = Math.min(PROTO, Math.ceil((ey1 + h) / strideGrid));
  for (let gy = gy1; gy < gy2; gy++) {
    const Y = Math.floor((gy + 0.5) * strideGrid);
    const row = Y - ey1;
    if (row < 0 || row >= h) continue;
    const sy = ((row + 0.5) * PM) / h - 0.5;
    const y0 = Math.floor(sy);
    const fy = sy - y0;
    const yA = Math.min(PM - 1, Math.max(0, y0));
    const yB = Math.min(PM - 1, Math.max(0, y0 + 1));
    for (let gx = gx1; gx < gx2; gx++) {
      const X = Math.floor((gx + 0.5) * strideGrid);
      const col = X - ex1;
      if (col < 0 || col >= w) continue;
      const sx = ((col + 0.5) * PM) / w - 0.5;
      const x0 = Math.floor(sx);
      const fx = sx - x0;
      const xA = Math.min(PM - 1, Math.max(0, x0));
      const xB = Math.min(PM - 1, Math.max(0, x0 + 1));
      const v =
        (padded[yA * PM + xA] * (1 - fx) + padded[yA * PM + xB] * fx) * (1 - fy) +
        (padded[yB * PM + xA] * (1 - fx) + padded[yB * PM + xB] * fx) * fy;
      out[gy * PROTO + gx] = v;
    }
  }
  return out;
}

/**
 * 给当前列表里还没有掩码的实例补算掩码（最多 MAX_MASKS 个一批）。
 * 阈值 / IoU 滑块变化后列表会重建，这里按 `${roi}_${cls}` 缓存复用，避免重复跑掩码头。
 */
async function pumpMasks(seq) {
  if (state.maskBusy) {
    state.maskQueued = true;
    return;
  }
  state.maskBusy = true;
  let changed = false;
  try {
    const model = state.model;
    if (model.kind !== 'maskrcnn') return;
    const rt = state.rt;
    const strideGrid = model.input / PROTO;
    for (;;) {
      if (seq !== state.imageSeq || !rt || !state.raw || !state.maskFeats) break;
      for (const d of state.detections) {
        if (!d.mask && state.maskStore.has(d.key)) d.mask = state.maskStore.get(d.key);
      }
      const todo = [];
      for (let i = 0; i < state.detections.length && i < MAX_MASKS; i++) {
        const d = state.detections[i];
        if (!d.mask && !state.maskStore.has(d.key)) todo.push(d);
      }
      if (!todo.length) break;
      const M = todo.length;
      const boxes = new Float32Array(M * 4);
      const labels = new BigInt64Array(M);
      todo.forEach((d, k) => {
        const o = (d.roi * NUM_CLASSES + d.cls) * 4;
        boxes[k * 4] = state.raw.boxes[o];
        boxes[k * 4 + 1] = state.raw.boxes[o + 1];
        boxes[k * 4 + 2] = state.raw.boxes[o + 2];
        boxes[k * 4 + 3] = state.raw.boxes[o + 3];
        labels[k] = BigInt(d.cls);
      });
      const feeds = {
        boxes: new ort.Tensor('float32', boxes, [M, 4]),
        labels: new ort.Tensor('int64', labels, [M]),
      };
      for (const name of rt.featNames) feeds[name] = state.maskFeats[name];
      const mo = await rt.mask.run(feeds);
      if (seq !== state.imageSeq) break;
      const out = mo[rt.maskOutName]; // [M, 1, 28, 28] logits
      todo.forEach((d, k) => {
        const o = (d.roi * NUM_CLASSES + d.cls) * 4;
        const box = [state.raw.boxes[o], state.raw.boxes[o + 1], state.raw.boxes[o + 2], state.raw.boxes[o + 3]];
        state.maskStore.set(d.key, pasteMaskToGrid(out.data, k * MASK_M * MASK_M, box, strideGrid));
      });
      for (const d of state.detections) {
        if (!d.mask && state.maskStore.has(d.key)) d.mask = state.maskStore.get(d.key);
      }
      changed = true;
    }
  } catch (err) {
    console.warn('[seg-lab] mask head failed:', err);
  } finally {
    state.maskBusy = false;
    if (changed && seq === state.imageSeq) {
      refreshAll();
      notifySubscribers();
    }
    if (state.maskQueued) {
      state.maskQueued = false;
      pumpMasks(state.imageSeq);
    }
  }
}

/* --------------------------------------------------------------------------
 * DeepLabV3：输出 [1, 21, S, S] 得分图 → 160×160 类别网格（每格取 2×2 子像素的平均得分）
 * -------------------------------------------------------------------------- */
function decodeSemantic(data, dims, model) {
  const C = dims[1];
  const H = dims[2];
  const W = dims[3];
  const block = Math.max(1, H / PROTO);
  const labels = new Uint8Array(PROTO_AREA);
  const counts = new Int32Array(C);
  const sums = new Float32Array(C);
  const plane = H * W;
  for (let gy = 0; gy < PROTO; gy++) {
    for (let gx = 0; gx < PROTO; gx++) {
      sums.fill(0);
      for (let dy = 0; dy < block; dy++) {
        const y = gy * block + dy;
        for (let dx = 0; dx < block; dx++) {
          const p = y * W + gx * block + dx;
          for (let c = 0; c < C; c++) sums[c] += data[c * plane + p];
        }
      }
      let best = 0;
      let bv = sums[0];
      for (let c = 1; c < C; c++) {
        if (sums[c] > bv) {
          bv = sums[c];
          best = c;
        }
      }
      labels[gy * PROTO + gx] = best;
      counts[best]++;
    }
  }
  let fgCells = 0;
  let fgClasses = 0;
  for (let c = 1; c < C; c++) {
    fgCells += counts[c];
    if (counts[c] > 0) fgClasses++;
  }
  state.semantic = { labels, counts, fgCells, fgClasses, numClasses: C };
  state.raw = { kind: 'deeplab' };
}

/* --------------------------------------------------------------------------
 * 锚点索引 → 所属网格（80/40/20）与行列（仅 YOLOv8n-seg 使用）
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
 * 过滤 + NMS（同类之间比较 IoU），并为保留的实例准备掩码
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

function filterYolo(conf) {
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
  return filtered;
}

function filterMaskrcnn(conf) {
  const { boxes, scores, b, c } = state.raw;
  const filtered = [];
  for (let j = 0; j < b; j++) {
    for (let cls = 0; cls < c; cls++) {
      const s = scores[j * c + cls];
      if (s >= conf) {
        const o = (j * c + cls) * 4;
        const x1 = boxes[o];
        const y1 = boxes[o + 1];
        const x2 = boxes[o + 2];
        const y2 = boxes[o + 3];
        filtered.push({
          roi: j,
          cls,
          score: s,
          cx: (x1 + x2) / 2,
          cy: (y1 + y2) / 2,
          w: x2 - x1,
          h: y2 - y1,
          key: `${j}_${cls}`,
        });
      }
    }
  }
  return filtered;
}

function computeDetections() {
  const model = state.model;
  if (model.mode === 'semantic') {
    state.detections = [];
    state.filteredCount = 0;
    state.selected = -1;
    const sk = model.statKeys;
    state.stats = {
      rawKey: sk.raw,
      rawValue: PROTO_AREA,
      filterKey: sk.filter,
      filterValue: state.semantic ? state.semantic.fgCells : 0,
      keepKey: sk.keep,
      keepValue: state.semantic ? state.semantic.fgClasses : 0,
    };
    return;
  }

  const { conf, iou, nms } = state.params;
  const filtered = model.kind === 'yolo' ? filterYolo(conf) : filterMaskrcnn(conf);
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

  // 为前 MAX_MASKS 个实例准备掩码（其余只画框，节省时间）
  kept.forEach((det, i) => {
    det.coeffs = null;
    det.mask = null;
    if (i >= MAX_MASKS) return;
    if (model.kind === 'yolo') {
      if (!state.protos || !state.predData) return;
      det.coeffs = coeffsOf(det.anchor);
      det.mask = maskFor(det.anchor, det.coeffs);
    } else {
      det.mask = state.maskStore.get(det.key) || null;
    }
  });

  const sk = model.statKeys;
  let rawValue = NUM_ANCHORS;
  if (model.kind === 'maskrcnn') rawValue = state.frcnn.rpnAnchors;
  state.stats = {
    rawKey: sk.raw,
    rawValue,
    filterKey: sk.filter,
    filterValue: filtered.length,
    keepKey: nms ? sk.keep : sk.keepOff,
    keepValue: kept.length,
  };
  state.filteredCount = filtered.length;
  state.detections = kept;
  state.selected = -1;
}

/* --------------------------------------------------------------------------
 * 掩码统计：某个实例在给定阈值下的像素数与面积占比
 * -------------------------------------------------------------------------- */
function cropBounds160(det, pad = 0) {
  const k = protoStride();
  const x1 = clamp(Math.floor((det.cx - det.w / 2) / k) - pad, 0, PROTO);
  const y1 = clamp(Math.floor((det.cy - det.h / 2) / k) - pad, 0, PROTO);
  const x2 = clamp(Math.ceil((det.cx + det.w / 2) / k) + pad, 0, PROTO);
  const y2 = clamp(Math.ceil((det.cy + det.h / 2) / k) + pad, 0, PROTO);
  return { x1, y1, x2, y2 };
}

function srcArea() {
  const img = state.image;
  const w = img.naturalWidth || img.width;
  const h = img.naturalHeight || img.height;
  return w * h;
}

// 160×160 网格的一个格子对应原图多少个像素
function protoPixelArea() {
  const k = protoStride() / state.letterbox.scale;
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
  if (state.model.mode === 'semantic') {
    return state.semantic ? state.semantic.fgCells / PROTO_AREA : 0;
  }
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

/* 语义分割：把 160×160 类别网格按 VOC 调色板上色，贴回中心裁方形区域 */
function renderSemanticOverlay(ctx, S) {
  const sem = state.semantic;
  if (!sem) return;
  const sq = state.square;
  if (!state.semCv) {
    state.semCv = document.createElement('canvas');
    state.semCv.width = PROTO;
    state.semCv.height = PROTO;
  }
  const mctx = state.semCv.getContext('2d');
  const img = mctx.createImageData(PROTO, PROTO);
  const d = img.data;
  for (let i = 0; i < PROTO_AREA; i++) {
    const c = sem.labels[i];
    const o = i * 4;
    if (!c) {
      d[o + 3] = 0;
      continue;
    }
    const [r, g, b] = hexToRgb(VOC_CLASSES[c][2]);
    d[o] = r;
    d[o + 1] = g;
    d[o + 2] = b;
    d[o + 3] = 175;
  }
  mctx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(state.semCv, 0, 0, PROTO, PROTO, sq.sx * S, sq.sy * S, sq.side * S, sq.side * S);
}

/* --------------------------------------------------------------------------
 * 画布渲染
 *   实例模型：原图 + 每个实例的遮罩（160×160 着色后放大贴回）+ 可选检测框
 *   语义模型：原图 + 逐类别着色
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
  if (state.model.mode === 'semantic') {
    renderSemanticOverlay(ctx, S);
    return;
  }

  const dets = state.detections;
  const { nms, boxes, maskThr } = state.params;
  const sel = state.selected;
  const lb = state.letterbox;
  const IN = state.model.input;

  // 0) 选中实例的来源网格（仅 YOLOv8n-seg 的候选框绑定在网格上）
  if (sel >= 0 && dets[sel] && state.model.kind === 'yolo' && dets[sel].anchor != null) {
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
  const destW = (IN / lb.scale) * S;
  const destH = (IN / lb.scale) * S;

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

/* 输入区右下角的 160×160 原生网格预览 */
function renderNative() {
  const canvas = $('#nativeMask');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#16201e';
  ctx.fillRect(0, 0, PROTO, PROTO);

  if (state.model.mode === 'semantic') {
    const sem = state.semantic;
    if (!sem) return;
    const img = new ImageData(PROTO, PROTO);
    const d = img.data;
    for (let i = 0; i < PROTO_AREA; i++) {
      const c = sem.labels[i];
      const o = i * 4;
      if (!c) {
        d[o] = 22;
        d[o + 1] = 32;
        d[o + 2] = 30;
        d[o + 3] = 255;
        continue;
      }
      const [r, g, b] = hexToRgb(VOC_CLASSES[c][2]);
      d[o] = r;
      d[o + 1] = g;
      d[o + 2] = b;
      d[o + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    return;
  }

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
  const [x1, y1, x2, y2] = displayBox(det);
  const color = instanceColor(i);
  const zh = COCO_CLASSES[det.cls][1];
  const en = COCO_CLASSES[det.cls][0];
  let sourceText;
  if (state.model.kind === 'yolo') {
    const cell = anchorToCell(det.anchor);
    const gridText = cell ? t('dyn.selGrid', { n: cell.n, row: cell.row, col: cell.col }) : '';
    sourceText = `${t('dyn.selAnchor', { n: det.anchor })} · ${gridText}`;
  } else {
    sourceText = t('dyn.selRoi', { n: det.roi + 1 });
  }
  const stats = maskStats(det, state.params.maskThr);
  return `
    <span class="sel-dot" style="background:${color}"></span>
    <div class="sel-text">
      <b>${zh} <small>${en}</small></b>
      <span>${sourceText}</span>
      <span>${t('dyn.selBox', { x1: Math.round(x1), y1: Math.round(y1), x2: Math.round(x2), y2: Math.round(y2) })} · ${formatPct(det.score, 0)}</span>
      <span>${t('dyn.selMask', { px: stats.px.toLocaleString('en-US'), pct: formatPct(stats.pct, 1) })}</span>
    </div>`;
}

function renderSemanticList() {
  const list = $('#semList');
  const empty = $('#instEmpty');
  const meta = $('#instCountMeta');
  list.innerHTML = '';
  const sem = state.semantic;
  const rows = [];
  if (sem) {
    for (let c = 1; c < sem.numClasses; c++) {
      if (sem.counts[c] > 0) rows.push({ c, n: sem.counts[c] });
    }
    rows.sort((a, b) => b.n - a.n);
  }
  rows.forEach(({ c, n }) => {
    const li = document.createElement('li');
    li.className = 'det-item is-static';
    const zh = VOC_CLASSES[c][1];
    const en = VOC_CLASSES[c][0];
    li.innerHTML = `
      <span class="det-chip" style="background:${VOC_CLASSES[c][2]}"></span>
      <span class="det-name"><b>${zh}</b><small>${en}</small></span>
      <span class="det-pct">${formatPct(n / PROTO_AREA, 1)}</span>`;
    list.appendChild(li);
  });
  empty.hidden = rows.length > 0;
  if (!rows.length) empty.textContent = t('model.semEmpty');
  meta.textContent = t('model.semCount', { n: rows.length });
}

function renderList() {
  const list = $('#instList');
  const semList = $('#semList');
  const empty = $('#instEmpty');
  const meta = $('#instCountMeta');
  const selInfo = $('#selInfo');
  const head = $('#instHeadLabel');
  const semantic = state.model.mode === 'semantic';

  if (head) head.textContent = t(semantic ? 'model.semHead' : 'demo.instHead');
  list.hidden = semantic;
  if (semList) semList.hidden = !semantic;
  if (semantic) {
    selInfo.hidden = true;
    renderSemanticList();
    return;
  }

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
  const st = state.stats;
  $('#statRaw').textContent = nf(st.rawValue);
  $('#statFiltered').textContent = nf(st.filterValue ?? state.filteredCount);
  $('#statKept').textContent = nf(st.keepValue ?? state.detections.length);
  $('#statRawLabel').textContent = t(st.rawKey);
  $('#statFilterLabel').textContent = t(st.filterKey);
  $('#statKeepLabel').textContent = t(st.keepKey);
  $('#confValue').textContent = conf.toFixed(2);
  $('#iouValue').textContent = iou.toFixed(2);
  const total = state.timing.infer + state.timing.pre;
  if (state.model.mode === 'semantic') {
    $('#runMeta').textContent = t('model.runMetaSem', {
      s: (total / 1000).toFixed(2),
      n: state.semantic ? state.semantic.fgClasses : 0,
      c: formatPct(computeCoverage(), 1),
    });
  } else {
    $('#runMeta').textContent = t('dyn.runMeta', {
      s: (total / 1000).toFixed(2),
      n: state.detections.length,
      c: formatPct(computeCoverage(), 1),
    });
  }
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
 * 模型选择器界面
 * -------------------------------------------------------------------------- */
function updateLoadingTexts() {
  const title = $('#loadingTitleText');
  const sub = $('#loadingSubText');
  if (title) title.textContent = t('dyn.loadingModel', { name: state.model.name });
  if (sub) sub.textContent = t('dyn.loadingModelSub', { size: state.model.size });
}

const PIPELINES = {
  yolo: [
    'demo.step1Title',
    'demo.step1Text',
    'demo.step2Title',
    'demo.step2Text',
    'demo.step3Title',
    'demo.step3Text',
    'demo.step4Title',
    'demo.step4Text',
  ],
  maskrcnn: [
    'model.pipeMrcnn1T',
    'model.pipeMrcnn1X',
    'model.pipeMrcnn2T',
    'model.pipeMrcnn2X',
    'model.pipeMrcnn3T',
    'model.pipeMrcnn3X',
    'model.pipeMrcnn4T',
    'model.pipeMrcnn4X',
  ],
  deeplab: [
    'model.pipeDeeplab1T',
    'model.pipeDeeplab1X',
    'model.pipeDeeplab2T',
    'model.pipeDeeplab2X',
    'model.pipeDeeplab3T',
    'model.pipeDeeplab3X',
    'model.pipeDeeplab4T',
    'model.pipeDeeplab4X',
  ],
};

function updateModelUI() {
  const m = state.model;
  $$('#modelChips .model-chip').forEach((b) => {
    const on = b.dataset.model === m.id;
    b.classList.toggle('is-active', on);
    b.setAttribute('aria-checked', on ? 'true' : 'false');
    b.tabIndex = on ? 0 : -1;
  });
  const tag = $('#modelTag');
  if (tag) tag.textContent = t(m.tagKey);
  const desc = $('#modelDesc');
  if (desc) desc.textContent = t(m.descKey);
  const specs = $('#modelSpecs');
  if (specs) {
    const mapLabel = t(m.mode === 'semantic' ? 'model.specMiou' : 'model.specMap');
    specs.textContent = [
      `${t('model.specParams')} ${m.params}`,
      `${t('model.specInput')} ${m.input}×${m.input}`,
      `${mapLabel} ${m.map}`,
      `${t('model.specSize')} ${m.size}`,
    ].join(' · ');
  }
  const nativeTitle = $('#nativeTitle');
  if (nativeTitle) nativeTitle.textContent = t(m.nativeTitleKey);
  const seenNote = $('#seenNote');
  if (seenNote) seenNote.textContent = t(m.seenNoteKey);
  const clickHint = $('#clickHint');
  if (clickHint) clickHint.textContent = t(m.mode === 'semantic' ? 'model.hintSemantic' : 'demo.clickHint');
  const controls = $('#controls');
  if (controls) controls.hidden = m.mode === 'semantic';

  const pipeKeys = PIPELINES[m.pipelineKey] || PIPELINES.yolo;
  const items = $$('#pipeline > li');
  pipeKeys.forEach((key, i) => {
    const li = items[Math.floor(i / 2)];
    const el = li ? li.querySelector(i % 2 === 0 ? 'b' : 'p') : null;
    if (el) el.textContent = t(key);
  });
  updateLoadingTexts();
}

function buildModelChips() {
  const holder = $('#modelChips');
  if (!holder) return;
  holder.innerHTML = '';
  SEG_MODELS.forEach((m) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'model-chip';
    btn.dataset.model = m.id;
    btn.setAttribute('role', 'radio');
    btn.setAttribute('aria-checked', 'false');
    btn.innerHTML = '<b></b><small></small>';
    btn.querySelector('b').textContent = m.name;
    btn.querySelector('small').textContent = t(m.chipKey);
    btn.addEventListener('click', () => selectModel(m.id));
    holder.appendChild(btn);
  });
}

function resetInferenceState() {
  state.detections = [];
  state.filteredCount = 0;
  state.selected = -1;
  state.timing = { pre: 0, infer: 0 };
  state.raw = null;
  state.protos = null;
  state.predData = null;
  state.predDims = null;
  state.maskFeats = null;
  state.maskStore.clear();
  state.maskCache.clear();
  state.semantic = null;
  state.frcnn = { rpnAnchors: 0, roiCount: 0 };
}

async function selectModel(id) {
  if (getSegModel(id).id !== id) return;
  if (id === state.modelId && (state.ready || state.switching)) return;
  if (state.switching || state.busy) {
    state.pendingModel = id;
    return;
  }
  state.switching = true;
  try {
    state.modelId = id;
    state.model = getSegModel(id);
    state.imageSeq += 1;
    state.ready = false;
    resetInferenceState();
    setupWorkBuffers(state.model);
    updateModelUI();
    renderNativeMaskReset();
    showLoading();
    setModelBadge('loading');
    const rt = await ensureModel(id);
    if (state.modelId !== id) return;
    state.rt = rt;
    state.ready = true;
    setModelBadge('ready');
    if (state.image) {
      await runInference();
    } else {
      refreshAll();
      notifySubscribers();
    }
  } catch (err) {
    console.error('[seg-lab] model load failed:', err);
    state.ready = false;
    setModelBadge('error');
    showError(t('dyn.errModel'));
  } finally {
    state.switching = false;
    if (state.pendingModel) {
      const next = state.pendingModel;
      state.pendingModel = null;
      if (next !== state.modelId) selectModel(next);
    }
  }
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
    const model = state.model;
    const rt = state.rt;
    if (!rt) throw new Error('runtime not ready');
    const seq = state.imageSeq;
    const t0 = performance.now();
    if (model.kind === 'deeplab') {
      state.letterbox = prepareSquareInput(model);
    } else {
      state.letterbox = prepareInput(model);
    }
    const t1 = performance.now();
    const S = model.input;
    const tensor = new ort.Tensor('float32', state.inputData, [1, 3, S, S]);

    if (model.kind === 'yolo') {
      const results = await rt.session.run({ [rt.inputName]: tensor });
      state.maskCache.clear();
      for (const name of rt.outputNames) {
        const out = results[name];
        if (!out) continue;
        if (out.dims.length === 4) decodeProtos(out.data); // [1, 32, 160, 160]
        else decodeOutput(out.data, out.dims); // [1, 116, 8400]
      }
      state.raw = { kind: 'yolo' };
    } else if (model.kind === 'maskrcnn') {
      await runMaskrcnn(rt, model, tensor);
    } else {
      const results = await rt.session.run({ [rt.inputName]: tensor });
      const out = results[rt.outputNames[0]];
      decodeSemantic(out.data, out.dims, model);
    }
    if (seq !== state.imageSeq) return;

    computeDetections();
    if (model.kind === 'maskrcnn') {
      await pumpMasks(seq);
      if (seq !== state.imageSeq) return;
    }
    const t2 = performance.now();
    state.timing = { pre: t1 - t0, infer: t2 - t1 };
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
    if (state.pendingModel) {
      const next = state.pendingModel;
      state.pendingModel = null;
      if (next !== state.modelId) selectModel(next);
    } else if (state.pendingInfer) {
      runInference();
    }
  }
}

/* --------------------------------------------------------------------------
 * 图片切换
 * -------------------------------------------------------------------------- */
function applyImage(img, meta) {
  state.image = img;
  state.imageSeq += 1;
  state.tagKind = meta.kind;
  if (meta.sample) state.tagSample = meta.sample;
  state.bridgeFrom = meta.from || null;
  state.share = meta.share || null;
  state.variant = 'normal';
  resetInferenceState();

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
  setupWorkBuffers(state.model);

  /* ---------- 模型选择器 ---------- */
  buildModelChips();
  updateModelUI();
  const chips = $('#modelChips');
  chips?.addEventListener('keydown', (e) => {
    if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
    const current = document.activeElement?.closest?.('.model-chip');
    if (!current) return;
    e.preventDefault();
    const idx = SEG_MODELS.findIndex((x) => x.id === current.dataset.model);
    const next = SEG_MODELS[(idx + (e.key === 'ArrowRight' ? 1 : SEG_MODELS.length - 1)) % SEG_MODELS.length];
    const nextBtn = chips.querySelector(`[data-model="${next.id}"]`);
    if (nextBtn) {
      nextBtn.focus();
      selectModel(next.id);
    }
  });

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

  // 置信度 / IoU / NMS：重算候选实例（需要重算掩码，但掩码按实例缓存）
  const onParamChange = () => {
    state.params.conf = clamp(parseFloat(confSlider.value) || DEFAULT_CONF, 0.05, 0.95);
    state.params.iou = clamp(parseFloat(iouSlider.value) || DEFAULT_IOU, 0.1, 0.9);
    state.params.nms = nmsToggle.checked;
    if (state.image && state.raw && state.model.mode !== 'semantic') {
      computeDetections();
      refreshAll();
      notifySubscribers();
      if (state.model.kind === 'maskrcnn') pumpMasks(state.imageSeq);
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

  // 在画布上点选：优先命中“遮罩内像素”，其次命中框（仅实例模型）
  const stageCanvas = $('#stageCanvas');
  stageCanvas.addEventListener('click', (e) => {
    if (!state.image || !state.detections.length || state.model.mode === 'semantic') return;
    const rect = stageCanvas.getBoundingClientRect();
    const srcW = state.image.naturalWidth || state.image.width;
    const srcH = state.image.naturalHeight || state.image.height;
    const x = (e.clientX - rect.left) * (srcW / rect.width);
    const y = (e.clientY - rect.top) * (srcH / rect.height);
    const thr = state.params.maskThr;
    const lb = state.letterbox;
    const k = protoStride();

    // 转为 160×160 网格坐标
    const px = Math.floor((x * lb.scale + lb.padX) / k);
    const py = Math.floor((y * lb.scale + lb.padY) / k);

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
      if (!state.ready) {
        state.rt = await ensureModel(state.modelId);
        state.ready = true;
      }
      await runInference();
    } catch {
      /* 已在加载流程中展示错误 */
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
    buildModelChips();
    updateModelUI();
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
      state.rt = await ensureModel(state.modelId);
      state.ready = true;
      setModelBadge('ready');
      if (state.image) await runInference();
    } catch (err) {
      console.error('[seg-lab] model load failed:', err);
      state.ready = false;
      setModelBadge('error');
      showError(t('dyn.errModel'));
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
        modelId: state.modelId,
        model: state.model,
        protoStride: protoStride(),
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
