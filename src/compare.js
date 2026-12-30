import { $, $$ } from './utils.js';
import { t, getLang } from './i18n.js';
import { COCO_CLASSES } from './data/coco-classes.js';

/* --------------------------------------------------------------------------
 * 04 语义 vs 实例：同一幅示意场景，三种任务下的画法
 * -------------------------------------------------------------------------- */
const CAT = COCO_CLASSES[15]; // ['cat', '猫']
const DOG = COCO_CLASSES[16]; // ['dog', '狗']

const MODES = ['box', 'semantic', 'instance'];
const DESC_KEY = { box: 'compare.descBox', semantic: 'compare.descSemantic', instance: 'compare.descInstance' };

let mode = 'instance';

function nameOf(pair) {
  return getLang() === 'zh' ? pair[1] : pair[0];
}

function renderLegend(legend) {
  if (!legend) return;
  const dot = (color) => `<i style="background:${color}"></i>`;
  if (mode === 'box') {
    legend.innerHTML = `<span class="cmp-legend-note">${t('compare.legendBox')}</span>`;
    return;
  }
  if (mode === 'semantic') {
    legend.innerHTML = `
      <span>${dot('#FF5B2E')}${t('compare.legendSemCat')}</span>
      <span>${dot('#0C8F7B')}${t('compare.legendSemDog')}</span>`;
    return;
  }
  legend.innerHTML = `
    <span>${dot('#FF5B2E')}${dot('#2E63E7')}${dot('#B65CE8')}${t('compare.legendInstCat')}</span>
    <span>${dot('#0C8F7B')}${dot('#D98A0B')}${t('compare.legendInstDog')}</span>`;
}

function apply() {
  const scene = $('#cmpScene');
  if (!scene) return;
  scene.dataset.mode = mode;

  $$('.cmp-obj', scene).forEach((g) => {
    const cls = g.dataset.cls;
    const pair = cls === 'cat' ? CAT : DOG;
    const label = g.querySelector('.cmp-label');
    const score = Math.round(parseFloat(g.dataset.score) * 100);
    if (!label) return;
    if (mode === 'box') label.textContent = `${nameOf(pair)} ${score}%`;
    else if (mode === 'semantic') label.textContent = nameOf(pair);
    else label.textContent = `#${g.dataset.id} ${nameOf(pair)}`;
  });

  $$('#cmpTabs .seg-btn').forEach((btn) => {
    const active = btn.dataset.mode === mode;
    btn.classList.toggle('is-active', active);
    btn.setAttribute('aria-pressed', active ? 'true' : 'false');
  });

  const desc = $('#cmpDesc');
  if (desc) desc.textContent = t(DESC_KEY[mode]);
  renderLegend($('#cmpLegend'));
}

export function initCompare() {
  const tabs = $('#cmpTabs');
  if (!tabs) return;
  tabs.addEventListener('click', (e) => {
    const btn = e.target.closest('.seg-btn');
    if (!btn) return;
    const next = btn.dataset.mode;
    if (!MODES.includes(next) || next === mode) return;
    mode = next;
    apply();
  });
  window.addEventListener('seg-lab:lang', () => apply());
  apply();
}
