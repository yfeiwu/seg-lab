/**
 * 模型动物园 QA：在真实浏览器里切换 YOLOv8n-seg / Mask R-CNN / DeepLabV3，
 * 验证加载、推理、掩码贴回、语义列表、解剖台与文案联动。
 * 用法：先 npm run preview，再 node scripts/qa-models.mjs
 */
import { chromium } from 'playwright';
import { mkdirSync } from 'node:fs';

const BASE = process.env.QA_URL || 'http://127.0.0.1:4175/';
const EXE = process.env.CHROME_EXE || undefined;
const OUT = 'test-results';
mkdirSync(OUT, { recursive: true });

const results = [];
const check = (name, ok, detail = '') => {
  results.push({ name, ok: Boolean(ok), detail });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? '  — ' + detail : ''}`);
};

const errors = [];
const browser = await chromium.launch({ headless: true, ...(EXE ? { executablePath: EXE } : {}) });
const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
page.on('console', (msg) => {
  if (msg.type() === 'error') errors.push('console: ' + msg.text());
});
page.on('pageerror', (err) => errors.push('pageerror: ' + err.message));

const waitLive = () =>
  page.waitForFunction(
    () => {
      const live = document.querySelector('#resultLive');
      const err = document.querySelector('#resultError');
      return (live && !live.hidden) || (err && !err.hidden);
    },
    null,
    { timeout: 180000 }
  );

const snapshot = () =>
  page.evaluate(() => {
    const vis = (sel) => {
      const el = document.querySelector(sel);
      return Boolean(el) && !el.hidden;
    };
    const texts = (sel) => [...document.querySelectorAll(sel)].map((el) => el.textContent.trim());
    const nativePreview = (() => {
      const c = document.querySelector('#nativeMask');
      if (!c) return { colors: 0, nonBase: 0 };
      const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
      const set = new Set();
      let nonBase = 0;
      for (let i = 0; i < d.length; i += 4) {
        set.add(`${d[i]},${d[i + 1]},${d[i + 2]}`);
        if (Math.abs(d[i] - 22) + Math.abs(d[i + 1] - 32) + Math.abs(d[i + 2] - 30) > 24) nonBase++;
      }
      return { colors: set.size, nonBase };
    })();
    return {
      active: document.querySelector('.model-chip.is-active')?.dataset.model || '',
      chipCount: document.querySelectorAll('.model-chip').length,
      chipLabels: texts('.model-chip small'),
      tag: document.querySelector('#modelTag')?.textContent || '',
      desc: document.querySelector('#modelDesc')?.textContent || '',
      specs: document.querySelector('#modelSpecs')?.textContent || '',
      rawLabel: document.querySelector('#statRawLabel')?.textContent || '',
      raw: document.querySelector('#statRaw')?.textContent || '',
      filterLabel: document.querySelector('#statFilterLabel')?.textContent || '',
      keepLabel: document.querySelector('#statKeepLabel')?.textContent || '',
      kept: document.querySelector('#statKept')?.textContent || '',
      items: document.querySelectorAll('#instList .det-item').length,
      areas: texts('#instList .det-item .det-area'),
      firstItem: document.querySelector('#instList .det-item')?.textContent?.replace(/\s+/g, ' ').trim() || '',
      sel: document.querySelector('#selInfo')?.hidden ? '' : document.querySelector('#selInfo')?.textContent?.replace(/\s+/g, ' ').trim() || '',
      semRows: document.querySelectorAll('#semList .det-item').length,
      semFirst: document.querySelector('#semList .det-item')?.textContent?.replace(/\s+/g, ' ').trim() || '',
      semMeta: document.querySelector('#instCountMeta')?.textContent || '',
      semEmpty: !document.querySelector('#instEmpty')?.hidden,
      head: document.querySelector('#instHeadLabel')?.textContent || '',
      instHidden: document.querySelector('#instList')?.hidden ?? true,
      semHidden: document.querySelector('#semList')?.hidden ?? true,
      controlsHidden: document.querySelector('#controls')?.hidden ?? false,
      hint: document.querySelector('#clickHint')?.textContent || '',
      nativeTitle: document.querySelector('#nativeTitle')?.textContent || '',
      seenNote: document.querySelector('#seenNote')?.textContent || '',
      meta: document.querySelector('#runMeta')?.textContent || '',
      pipe2: document.querySelectorAll('#pipeline > li b')[1]?.textContent || '',
      anatomyLab: vis('.anatomy-lab'),
      altMrcnn: vis('#anatomyAltMaskrcnn'),
      altDeeplab: vis('#anatomyAltDeeplab'),
      kDisabled: document.querySelector('#kSlider')?.disabled ?? false,
      mDisabled: document.querySelector('#mSlider')?.disabled ?? false,
      anatomyTitle: document.querySelector('#anatomyTitle')?.textContent || '',
      preview: nativePreview,
      placeholder: /\{\w+\}/.test(document.querySelector('#modelBar')?.innerText || ''),
    };
  });

const state = () => ({
  active: document.querySelector('.model-chip.is-active')?.dataset.model || '',
  label: document.querySelector('#statRawLabel')?.textContent || '',
  live: !document.querySelector('#resultLive')?.hidden,
  err: !document.querySelector('#resultError')?.hidden,
});

await page.goto(BASE, { waitUntil: 'domcontentloaded' });
await waitLive();
const s0 = await snapshot();
check(
  '默认 YOLOv8n-seg 正常出结果、解剖台可用',
  s0.active === 'yolov8n-seg' && s0.chipCount === 3 && s0.items > 0 && s0.anatomyLab && !s0.altMrcnn && !s0.altDeeplab && !s0.kDisabled,
  `${s0.meta} · ${s0.items} 个实例 · 解剖台 ${s0.anatomyLab}`
);
check('YOLO 文案：候选框 8,400 / NMS 后 / 原型掩码标题', s0.raw === '8,400' && /候选框/.test(s0.rawLabel) && /160×160/.test(s0.seenNote), `${s0.rawLabel} ${s0.raw} · ${s0.nativeTitle}`);

/* ---------- Mask R-CNN ---------- */
let t = Date.now();
await page.locator('.model-chip[data-model="maskrcnn"]').click();
await page.waitForFunction(
  () => {
    const a = document.querySelector('.model-chip.is-active')?.dataset.model;
    const live = document.querySelector('#resultLive');
    return a === 'maskrcnn' && live && !live.hidden && /RPN/.test(document.querySelector('#statRawLabel')?.textContent || '');
  },
  null,
  { timeout: 180000 }
);
await page.waitForTimeout(250);
const tMrcnn = Date.now() - t;
const s1 = await snapshot();
check(
  '切到 Mask R-CNN：RPN + RoI 头跑通并输出实例',
  s1.active === 'maskrcnn' && s1.items > 0 && Number(s1.raw.replace(/,/g, '')) > 1000 && s1.areas.every((a) => a !== '—'),
  `${s1.meta} · ${s1.items} 个实例 · ${s1.rawLabel} ${s1.raw} · 切换+推理 ${tMrcnn}ms`
);
check(
  'Mask R-CNN 文案 / 统计标签 / 流程切换',
  /RPN/.test(s1.rawLabel) && /RoI/.test(s1.filterLabel) && /掩码头 28×28/.test(s1.nativeTitle) && /RPN|候选/.test(s1.pipe2) && /320×320/.test(s1.specs),
  `${s1.tag} · ${s1.rawLabel} ${s1.raw} · ${s1.pipe2}`
);
check(
  'Mask R-CNN：解剖台切到说明卡、滑块禁用',
  !s1.anatomyLab && s1.altMrcnn && !s1.altDeeplab && s1.kDisabled && s1.mDisabled && /Mask R-CNN/.test(s1.anatomyTitle),
  s1.anatomyTitle.slice(0, 36)
);
await page.evaluate(() => document.querySelector('#demo').scrollIntoView({ block: 'start', behavior: 'instant' }));
await page.waitForTimeout(500);
await page.screenshot({ path: `${OUT}/zoo-maskrcnn.png` });

/* 点选实例 → 显示 RoI 来源 */
await page.locator('#instList .det-item').first().click();
await page.waitForTimeout(200);
const sel1 = await page.evaluate(() => document.querySelector('#selInfo')?.textContent?.replace(/\s+/g, ' ').trim() || '');
check('Mask R-CNN 点选：显示 RoI 来源与掩码像素', /RoI #\d+/.test(sel1) && /遮罩 [\d,]+ 像素/.test(sel1), sel1.slice(0, 78));

/* 掩码阈值只影响遮罩，不重新推理 */
const beforeThr = await page.evaluate(() => {
  const area = document.querySelector('#instList .det-item .det-area')?.textContent || '';
  const meta = document.querySelector('#runMeta')?.textContent || '';
  const raw = document.querySelector('#statRaw')?.textContent || '';
  return { area, meta, raw };
});
await page.evaluate(() => {
  const el = document.querySelector('#maskSlider');
  el.value = '0.85';
  el.dispatchEvent(new Event('input', { bubbles: true }));
});
await page.waitForTimeout(300);
const afterThr = await page.evaluate(() => ({
  area: document.querySelector('#instList .det-item .det-area')?.textContent || '',
  meta: document.querySelector('#runMeta')?.textContent || '',
  raw: document.querySelector('#statRaw')?.textContent || '',
}));
const pct = (s) => parseFloat(String(s).replace(/[^\d.]/g, '')) || 0;
const inferSec = (s) => (String(s).match(/推理\s*([\d.]+)\s*秒/) || [])[1] || '';
check(
  'Mask R-CNN 调高掩码阈值：面积缩小且不重跑模型',
  pct(afterThr.area) < pct(beforeThr.area) && afterThr.raw === beforeThr.raw && inferSec(afterThr.meta) === inferSec(beforeThr.meta) && inferSec(afterThr.meta) !== '',
  `${beforeThr.area} → ${afterThr.area} · 推理耗时 ${inferSec(beforeThr.meta)}s → ${inferSec(afterThr.meta)}s`
);
await page.evaluate(() => {
  const el = document.querySelector('#maskSlider');
  el.value = '0.5';
  el.dispatchEvent(new Event('input', { bubbles: true }));
});
await page.waitForTimeout(200);

/* ---------- DeepLabV3 ---------- */
t = Date.now();
await page.locator('.model-chip[data-model="deeplabv3"]').click();
await page.waitForFunction(
  () => {
    const a = document.querySelector('.model-chip.is-active')?.dataset.model;
    const live = document.querySelector('#resultLive');
    return a === 'deeplabv3' && live && !live.hidden && /像素/.test(document.querySelector('#statRawLabel')?.textContent || '');
  },
  null,
  { timeout: 180000 }
);
await page.waitForTimeout(300);
const tDeeplab = Date.now() - t;
const s2 = await snapshot();
check(
  '切到 DeepLabV3：逐像素分类出语义列表',
  s2.active === 'deeplabv3' && s2.semHidden === false && s2.instHidden === true && (s2.semRows > 0 || s2.semEmpty) && Number(s2.raw.replace(/,/g, '')) > 1000,
  `${s2.meta} · ${s2.semMeta} · ${s2.semFirst} · 切换+推理 ${tDeeplab}ms`
);
check(
  'DeepLabV3 文案 / 统计标签 / 语义提示',
  /像素/.test(s2.rawLabel) && /前景/.test(s2.filterLabel) && /类别/.test(s2.keepLabel) && /语义/.test(s2.hint) && /逐像素/.test(s2.nativeTitle) && s2.controlsHidden,
  `${s2.rawLabel} ${s2.raw} / ${s2.filterLabel} ${s2.kept} · ${s2.nativeTitle}`
);
check(
  'DeepLabV3：解剖台切到语义说明卡、无实例可点选',
  !s2.anatomyLab && !s2.altMrcnn && s2.altDeeplab && s2.kDisabled && s2.mDisabled && s2.sel === '' && /DeepLabV3/.test(s2.anatomyTitle),
  s2.anatomyTitle.slice(0, 40)
);
check('DeepLabV3 原生预览绘制了类别图（多种颜色）', s2.preview.colors >= 2 && s2.preview.nonBase > 100, `${s2.preview.colors} 色 · ${s2.preview.nonBase} 像素`);
await page.evaluate(() => document.querySelector('#demo').scrollIntoView({ block: 'start', behavior: 'instant' }));
await page.waitForTimeout(500);
await page.screenshot({ path: `${OUT}/zoo-deeplab.png` });
await page.evaluate(() => document.querySelector('#anatomy').scrollIntoView({ block: 'start', behavior: 'instant' }));
await page.waitForTimeout(600);
await page.screenshot({ path: `${OUT}/zoo-deeplab-anatomy.png` });

/* 语义模式下点画布不应报错、也不应选中实例 */
await page.evaluate(() => document.querySelector('#demo').scrollIntoView({ block: 'start', behavior: 'instant' }));
await page.waitForTimeout(300);
const stageBox = await page.locator('#stageCanvas').boundingBox();
if (stageBox) await page.mouse.click(stageBox.x + stageBox.width / 2, stageBox.y + stageBox.height / 2);
await page.waitForTimeout(200);
const afterClick = await page.evaluate(() => ({ err: !document.querySelector('#resultError')?.hidden, sel: document.querySelector('#selInfo')?.hidden }));
check('语义模式点击画面：不选中实例、不报错', afterClick.sel === true && afterClick.err === false);

/* ---------- 英文切换（DeepLabV3 下） ---------- */
await page.locator('#langSwitch .lang-btn[data-lang="en"]').click();
await page.waitForTimeout(500);
const en = await snapshot();
check(
  '切英文：模型栏、语义列表与解剖台说明同步',
  /Semantic/.test(en.tag) && /every pixel/i.test(en.desc) && /VOC mIoU/.test(en.specs) && en.chipLabels.every((l) => !/[\u4e00-\u9fff]/.test(l)) && /DeepLabV3/.test(en.anatomyTitle) && !en.placeholder,
  `${en.tag} · ${en.head}`
);

/* ---------- 切回 YOLOv8n-seg（英文） ---------- */
t = Date.now();
await page.locator('.model-chip[data-model="yolov8n-seg"]').click();
await page.waitForFunction(
  () => {
    const a = document.querySelector('.model-chip.is-active')?.dataset.model;
    const live = document.querySelector('#resultLive');
    return a === 'yolov8n-seg' && live && !live.hidden && document.querySelectorAll('#instList .det-item').length > 0;
  },
  null,
  { timeout: 120000 }
);
await page.waitForTimeout(300);
const tBack = Date.now() - t;
const s3 = await snapshot();
check(
  '切回 YOLOv8n-seg（复用已加载会话）：实例与解剖台恢复',
  s3.active === 'yolov8n-seg' && s3.items > 0 && s3.semHidden === true && s3.instHidden === false && s3.anatomyLab && !s3.altMrcnn && !s3.altDeeplab && !s3.kDisabled && !s3.controlsHidden,
  `${s3.meta} · ${s3.items} 个实例 · ${tBack}ms`
);
check('切回后解剖台标题恢复英文原型说明', /prototypes/.test(await page.locator('#anatomyTitle').textContent()), '');

/* ---------- 中文恢复 ---------- */
await page.locator('#langSwitch .lang-btn[data-lang="zh"]').click();
await page.waitForTimeout(400);
const zhBack = await snapshot();
check(
  '切回中文：模型栏与统计标签恢复中文',
  zhBack.chipLabels[0] === '单阶段 · 原型掩码' && /候选框/.test(zhBack.rawLabel) && /分割实例/.test(zhBack.head) && !zhBack.placeholder,
  `${zhBack.chipLabels[0]} · ${zhBack.rawLabel} · ${zhBack.head}`
);

check('页面运行无报错', errors.length === 0, errors.slice(0, 3).join(' | '));

const pass = results.filter((r) => r.ok).length;
console.log(`\n${pass}/${results.length} 项通过`);
await browser.close();
process.exit(pass === results.length ? 0 : 1);
