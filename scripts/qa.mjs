/**
 * 冒烟测试：验证页面在真实浏览器里能跑通「加载模型 → 分割推理 → 各互动模块 → 中英切换」。
 *
 * 用法：
 *   npm run preview            # 另开一个终端，先启动构建产物（http://127.0.0.1:4175）
 *   npm run qa                 # 默认打开上面的地址
 *   QA_URL=http://127.0.0.1:5175/ CHROME_EXE=/path/to/chrome npm run qa
 *
 * 依赖 devDependencies 里的 playwright；首次使用需 `npx playwright install chromium`。
 * 若本机已有 Chromium/Chrome，可用 CHROME_EXE 指向可执行文件跳过下载。
 * 截图写入 test-results/（已 gitignore）。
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
const netRequests = [];
const browser = await chromium.launch({ headless: true, ...(EXE ? { executablePath: EXE } : {}) });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
page.on('console', (msg) => {
  if (msg.type() === 'error') errors.push('console: ' + msg.text());
});
page.on('pageerror', (err) => errors.push('pageerror: ' + err.message));
page.on('requestfinished', (req) => {
  const u = req.url();
  if (/\.wasm|\.onnx|\.mjs/.test(u)) netRequests.push(u.replace(BASE, ''));
});
page.on('requestfailed', (req) => errors.push('requestfailed: ' + req.url()));

/* ---------- 首次加载与真实推理 ---------- */
await page.goto(BASE, { waitUntil: 'domcontentloaded' });
const t0 = Date.now();
await page.waitForFunction(
  () => {
    const live = document.querySelector('#resultLive');
    const err = document.querySelector('#resultError');
    return (live && !live.hidden) || (err && !err.hidden);
  },
  null,
  { timeout: 90000 }
);
const bootMs = Date.now() - t0;
const first = await page.evaluate(() => ({
  live: !document.querySelector('#resultLive').hidden,
  error: !document.querySelector('#resultError').hidden,
  raw: document.querySelector('#statRaw')?.textContent,
  kept: document.querySelector('#statKept')?.textContent,
  items: document.querySelectorAll('#instList .det-item').length,
  areas: [...document.querySelectorAll('#instList .det-item .det-area')].map((el) => el.textContent.trim()),
  firstItem: document.querySelector('#instList .det-item')?.textContent?.replace(/\s+/g, ' ').trim() || '',
  runMeta: document.querySelector('#runMeta')?.textContent || '',
  thumbs: document.querySelectorAll('#sampleStrip .sample-thumb').length,
  nativeDrawn: (() => {
    const c = document.querySelector('#nativeMask');
    if (!c) return false;
    const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
    let lit = 0;
    for (let i = 0; i < d.length; i += 4) if (d[i] > 40) lit++;
    return lit > 20;
  })(),
}));
check('模型加载并完成首次分割推理', first.live && !first.error, `${bootMs} ms · ${first.runMeta}`);
check('示例图上的分割实例非空', first.items > 0 && first.items === Number(String(first.kept).replace(/,/g, '')), `first=${first.firstItem}`);
check('每个实例都带遮罩面积（小目标显示 <1%）', first.areas.length > 0 && first.areas.every((a) => a === '<1%' || parseFloat(a) > 0), first.areas.join(' / '));
check('原生掩码预览已绘制（160×160）', first.nativeDrawn);
check('8 张离线示例图', first.thumbs === 8, `thumbs=${first.thumbs}`);

await page.evaluate(() => document.querySelector('#demo').scrollIntoView({ block: 'start', behavior: 'instant' }));
await page.waitForTimeout(700);
await page.screenshot({ path: `${OUT}/demo.png` });

/* ---------- 阈值 / 开关（只重算后处理） ---------- */
const setRange = async (sel, value) => {
  await page.evaluate(
    ([s, v]) => {
      const el = document.querySelector(s);
      el.value = String(v);
      el.dispatchEvent(new Event('input', { bubbles: true }));
      el.dispatchEvent(new Event('change', { bubbles: true }));
    },
    [sel, value]
  );
  await page.waitForTimeout(250);
};
const readCounts = () =>
  page.evaluate(() => ({
    conf: document.querySelector('#confValue').textContent,
    filtered: Number(document.querySelector('#statFiltered').textContent.replace(/,/g, '')),
    kept: Number(document.querySelector('#statKept').textContent.replace(/,/g, '')),
    items: document.querySelectorAll('#instList .det-item').length,
    firstArea: document.querySelector('#instList .det-item .det-area')?.textContent?.trim() || '',
  }));

await setRange('#confSlider', 0.25);
const c25 = await readCounts();
await setRange('#confSlider', 0.5);
const c50 = await readCounts();
check('调高置信度阈值 → 保留实例不增', c50.kept <= c25.kept && c50.filtered < c25.filtered, `${c25.kept} → ${c50.kept}（过阈值 ${c25.filtered} → ${c50.filtered}）`);
await setRange('#confSlider', 0.25);

await setRange('#maskSlider', 0.3);
const m30 = await readCounts();
await setRange('#maskSlider', 0.8);
const m80 = await readCounts();
check('调高掩码阈值 → 遮罩面积变小', parseFloat(m30.firstArea) > 0 && parseFloat(m30.firstArea) > parseFloat(m80.firstArea), `${m30.firstArea} → ${m80.firstArea}`);
await setRange('#maskSlider', 0.5);

await page.locator('#nmsToggle').click({ force: true });
await page.waitForTimeout(350);
const nmsOff = await readCounts();
const iouMuted = await page.evaluate(() => document.querySelector('#iouRow').classList.contains('is-muted'));
check('关闭 NMS → 候选实例全部保留', nmsOff.items >= nmsOff.kept && nmsOff.kept > c25.kept && iouMuted, `${nmsOff.kept} 个候选实例`);
await page.locator('#nmsToggle').click({ force: true });
await page.waitForTimeout(350);
const nmsOn = await readCounts();
check('重新打开 NMS → 回到去重结果', nmsOn.kept === c25.kept, `${nmsOn.kept} 个实例`);

/* ---------- 检测框开关（画布重绘） ---------- */
const beforeBox = await page.evaluate(() => document.querySelector('#stageCanvas').toDataURL().length);
await page.locator('#boxToggle').click({ force: true });
await page.waitForTimeout(300);
const boxOff = await page.evaluate(() => ({
  checked: document.querySelector('#boxToggle').checked,
  len: document.querySelector('#stageCanvas').toDataURL().length,
}));
await page.locator('#boxToggle').click({ force: true });
await page.waitForTimeout(300);
check('关闭检测框开关 → 画布重绘、只留遮罩', boxOff.checked === false && boxOff.len !== beforeBox, `dataURL ${beforeBox} → ${boxOff.len}`);

/* ---------- 点选联动 ---------- */
await page.locator('#instList .det-item').first().click();
await page.waitForTimeout(300);
const sel = await page.evaluate(() => ({
  info: document.querySelector('#selInfo')?.textContent?.replace(/\s+/g, ' ').trim() || '',
  active: document.querySelectorAll('#instList .det-item.is-active').length,
}));
check('点选实例 → 高亮并显示候选框来源与遮罩像素', sel.active === 1 && /候选框 #\d+/.test(sel.info) && /遮罩 [\d,]+ 像素/.test(sel.info), sel.info.slice(0, 72));
await page.screenshot({ path: `${OUT}/demo-selected.png` });

/* ---------- 切换示例图 ---------- */
await page.locator('#sampleStrip .sample-thumb').nth(1).click();
await page.waitForTimeout(2600);
const second = await page.evaluate(() => ({
  active: document.querySelector('#sampleStrip .sample-thumb.is-active')?.dataset.sample || '',
  kept: document.querySelector('#statKept').textContent,
  items: document.querySelectorAll('#instList .det-item').length,
  meta: document.querySelector('#inputMeta')?.textContent || '',
}));
check('切换示例图并重新推理', second.active === 'bear' && second.items > 0, `${second.active} · ${second.meta} · 检出 ${second.kept}`);

/* ---------- 视力测试 ---------- */
const modeBtns = page.locator('#modeControl .seg-btn');
await modeBtns.nth(1).click();
await page.waitForTimeout(2000);
const pixel = await page.evaluate(() => ({
  desc: document.querySelector('#modeDesc')?.textContent || '',
  kept: Number(document.querySelector('#statKept').textContent.replace(/,/g, '')),
}));
check('视力测试（马赛克 32×32）重跑推理', pixel.desc.length > 10, `检出 ${pixel.kept} 个实例`);
await page.screenshot({ path: `${OUT}/mode-pixel.png` });
await modeBtns.nth(0).click();
await page.waitForTimeout(1800);

/* 切回街头示例（解剖台与点选都基于它） */
await page.locator('#sampleStrip .sample-thumb').nth(0).click();
await page.waitForTimeout(2400);

/* ---------- 掩码解剖台 ---------- */
await page.evaluate(() => document.querySelector('#anatomy').scrollIntoView({ block: 'start', behavior: 'instant' }));
await page.waitForTimeout(700);
const anat0 = await page.evaluate(() => ({
  protos: document.querySelectorAll('#protoGrid .proto-cell').length,
  used: document.querySelectorAll('#protoGrid .proto-cell.is-used').length,
  cols: document.querySelectorAll('#coefChart .coef-col').length,
  target: document.querySelector('#anatTarget')?.textContent?.trim() || '',
  iou: document.querySelector('#reconIou')?.textContent?.trim() || '',
  truth: document.querySelector('#truthArea')?.textContent?.trim() || '',
  recon: document.querySelector('#reconArea')?.textContent?.trim() || '',
}));
check('解剖台：32 张原型 + 32 根系数柱', anat0.protos === 32 && anat0.cols === 32 && anat0.used === 32, `${anat0.target} · ${anat0.truth}`);
check('k = 32 时重建与标准答案一致（IoU = 1.000）', anat0.iou === '1.000' && anat0.truth === anat0.recon && !/—/.test(anat0.truth), `IoU=${anat0.iou} · ${anat0.truth}`);
await page.screenshot({ path: `${OUT}/anatomy.png` });

await setRange('#kSlider', 4);
const anatK = await page.evaluate(() => ({
  k: document.querySelector('#kValue')?.textContent,
  used: document.querySelectorAll('#protoGrid .proto-cell.is-used').length,
  usedCols: document.querySelectorAll('#coefChart .coef-col.is-used').length,
  iou: parseFloat(document.querySelector('#reconIou')?.textContent || 'NaN'),
  label: document.querySelector('#reconLabel')?.textContent?.trim() || '',
}));
check('拉低 k → 只保留前 k 张原型，IoU 下降', anatK.k === '4' && anatK.used === 4 && anatK.usedCols === 4 && anatK.iou < 0.9, `k=${anatK.k} · ${anatK.label} · IoU=${anatK.iou.toFixed(3)}`);
await page.locator('.anat-mix-card').screenshot({ path: `${OUT}/anatomy-k4.png` });
await setRange('#kSlider', 32);

const areaBefore = await page.evaluate(() => document.querySelector('#reconArea')?.textContent?.trim() || '');
await setRange('#mSlider', 0.3);
const mArea = await page.evaluate(() => ({
  value: document.querySelector('#mValue')?.textContent,
  area: document.querySelector('#reconArea')?.textContent?.trim() || '',
  thr: document.querySelector('.anat-formula .af-thr')?.textContent || '',
}));
check('解剖台阈值滑杆：读数、面积与公式同步', mArea.value === '0.30' && mArea.thr === '0.30' && mArea.area !== areaBefore, `${areaBefore} → ${mArea.area}`);
await setRange('#mSlider', 0.5);

/* ---------- 语义 vs 实例 ---------- */
await page.evaluate(() => document.querySelector('#compare').scrollIntoView({ block: 'start', behavior: 'instant' }));
await page.waitForTimeout(700);
const readCmp = () =>
  page.evaluate(() => ({
    mode: document.querySelector('#cmpScene')?.dataset.mode,
    labels: [...document.querySelectorAll('#cmpScene .cmp-label')].map((el) => el.textContent),
    desc: document.querySelector('#cmpDesc')?.textContent || '',
    legend: document.querySelector('#cmpLegend')?.textContent?.replace(/\s+/g, ' ').trim() || '',
    activeTab: document.querySelector('#cmpTabs .seg-btn.is-active')?.dataset.mode || '',
  }));
const cmpInst = await readCmp();
await page.locator('#cmpTabs .seg-btn[data-mode="semantic"]').click();
await page.waitForTimeout(300);
const cmpSem = await readCmp();
await page.locator('#cmpTabs .seg-btn[data-mode="box"]').click();
await page.waitForTimeout(300);
const cmpBox = await readCmp();
check(
  '语义 vs 实例：三种模式切换、标签与图例同步',
  cmpInst.mode === 'instance' &&
    cmpInst.labels.every((l) => /^#\d+ /.test(l)) &&
    cmpSem.mode === 'semantic' &&
    cmpSem.labels.slice(0, 3).every((l) => l === '猫') &&
    cmpSem.legend.includes('合并') &&
    cmpBox.mode === 'box' &&
    cmpBox.labels.every((l) => /\d+%$/.test(l)) &&
    cmpBox.activeTab === 'box',
  `实例 ${cmpInst.labels[0]} · 语义 ${cmpSem.labels[0]} · 检测 ${cmpBox.labels[0]}`
);
await page.screenshot({ path: `${OUT}/compare.png` });

/* ---------- 小测 ---------- */
await page.evaluate(() => document.querySelector('#quiz').scrollIntoView({ block: 'start', behavior: 'instant' }));
await page.waitForTimeout(500);
const cards = page.locator('#quizGrid .quiz-card');
const cardCount = await cards.count();
for (let i = 0; i < cardCount; i++) {
  await cards.nth(i).locator('.quiz-opt').first().click();
  await page.waitForTimeout(120);
}
const quiz = await page.evaluate(() => ({
  answered: document.querySelector('#quizAnswered').textContent,
  hidden: document.querySelector('#quizResult').hidden,
}));
check('小测：作答后给出得分', quiz.answered === String(cardCount) && !quiz.hidden, `${quiz.answered}/${cardCount}`);

/* ---------- 语言切换 ---------- */
await page.locator('#langSwitch .lang-btn[data-lang="en"]').click();
await page.waitForTimeout(500);
const en = await page.evaluate(() => ({
  lang: document.documentElement.lang,
  nav: document.querySelector('.nav-link')?.textContent?.trim(),
  target: document.querySelector('#anatTarget')?.textContent?.trim() || '',
  desc: document.querySelector('#cmpDesc')?.textContent || '',
  stored: localStorage.getItem('seg-lab-lang'),
  placeholder: /\{\w+\}/.test(document.body.innerText),
}));
check('切换英文：静态与动态文案同步', en.lang === 'en' && en.nav === 'Live demo' && en.stored === 'en' && /Instance #\d+/.test(en.target) && /Detection|Semantic|Instance/.test(en.desc), en.target.slice(0, 48));
check('英文文案无残留占位符', !en.placeholder);
await page.evaluate(() => document.querySelector('#anatomy').scrollIntoView({ block: 'start', behavior: 'instant' }));
await page.waitForTimeout(500);
await page.screenshot({ path: `${OUT}/en.png` });
await page.locator('#langSwitch .lang-btn[data-lang="zh"]').click();
await page.waitForTimeout(300);

/* ---------- 跨站联动（AI 视觉三站） ---------- */
const bridge = await page.evaluate(() => ({
  series: document.querySelectorAll('.lab-series-link').length,
  current: document.querySelector('.lab-series-link.is-current')?.dataset.lab || '',
  hidden: document.querySelector('#labNext')?.hidden,
  links: [...document.querySelectorAll('#labNext a[data-lab-link]')].map((a) => ({ lab: a.dataset.labLink, href: a.href })),
}));
const detLink = bridge.links.find((l) => l.lab === 'det');
check(
  '跨站联动：顶部系列条 + 结果区同图接力链接带 ?img= 与 from=seg',
  bridge.series === 3 &&
    bridge.current === 'seg' &&
    bridge.links.length === 2 &&
    !bridge.hidden &&
    detLink?.href.startsWith('https://yfeiwu.github.io/obj-det-lab/?') &&
    detLink.href.includes('img=') &&
    detLink.href.includes('from=seg'),
  detLink?.href
);
const sharedImg = encodeURIComponent(new URL('samples/bear.jpg', BASE).href);
await page.goto(`${BASE}?img=${sharedImg}&from=det#demo`, { waitUntil: 'domcontentloaded' });
await page.waitForFunction(
  () => {
    const live = document.querySelector('#resultLive');
    const err = document.querySelector('#resultError');
    return (live && !live.hidden) || (err && !err.hidden);
  },
  null,
  { timeout: 90000 }
);
const arrived = await page.evaluate(() => ({
  banner: !document.querySelector('#labArrive').hidden,
  from: document.querySelector('#labArriveFrom')?.textContent?.trim() || '',
  tag: document.querySelector('#stageTag')?.textContent || '',
  meta: document.querySelector('#inputMeta')?.textContent || '',
  items: document.querySelectorAll('#instList .det-item').length,
}));
check(
  '跨站到达：带入图片并重新分割（横幅 + 标签 + 实例）',
  arrived.banner && arrived.from === '识物实验室' && arrived.tag.includes('跨站') && arrived.meta.includes('跨站带入') && arrived.items > 0,
  `${arrived.tag} · ${arrived.meta} · ${arrived.items} 个实例`
);
await page.click('#labArriveReset');
await page.waitForFunction(() => document.querySelector('#stageTag')?.textContent.includes('示例'), null, { timeout: 30000 });
const bridgeReset = await page.evaluate(() => ({
  banner: document.querySelector('#labArrive').hidden,
  search: location.search,
}));
check('跨站到达：换回默认示例后横幅隐藏、地址清理', bridgeReset.banner && bridgeReset.search === '', `search="${bridgeReset.search}"`);

/* ---------- 资源加载 ---------- */
const onnx = netRequests.find((u) => u.endsWith('.onnx'));
const wasm = netRequests.find((u) => u.endsWith('.wasm'));
check('模型与 wasm 都从站内相对路径加载', onnx === 'model/yolov8n-seg.onnx' && wasm === 'vendor/ort/ort-wasm-simd-threaded.wasm', `${onnx} + ${wasm}`);
check('页面运行无报错', errors.length === 0, errors.slice(0, 3).join(' | '));

await browser.close();

const failed = results.filter((r) => !r.ok);
console.log(`\n${results.length - failed.length}/${results.length} 项通过`);
if (failed.length) {
  console.error('失败项：' + failed.map((r) => r.name).join('、'));
  process.exitCode = 1;
}
