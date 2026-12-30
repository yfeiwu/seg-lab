import { $, $$ } from './utils.js';
import { initI18n } from './i18n.js';
import { initSegmenter } from './segmenter.js';
import { initAnatomy } from './anatomy.js';
import { initCompare } from './compare.js';
import { initQuiz } from './quiz.js';

/* ---------- 页面外壳：滚动显现、导航高亮、顶栏状态 ---------- */
function initChrome() {
  const header = $('#siteHeader');
  const revealEls = $$('.reveal');
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  const onScroll = () => {
    if (header) header.classList.toggle('is-scrolled', window.scrollY > 14);
  };
  onScroll();
  window.addEventListener('scroll', onScroll, { passive: true });

  if ('IntersectionObserver' in window && !reduceMotion) {
    const io = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add('is-visible');
            io.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.08, rootMargin: '0px 0px -6% 0px' }
    );
    revealEls.forEach((el, index) => {
      if (el.closest('.hero')) el.style.transitionDelay = Math.min(index * 70, 420) + 'ms';
      io.observe(el);
    });
  } else {
    revealEls.forEach((el) => el.classList.add('is-visible'));
  }

  // 导航随滚动高亮当前小节
  const navLinks = $$('.nav-link');
  const sections = navLinks.map((link) => document.getElementById(link.dataset.nav)).filter(Boolean);
  if ('IntersectionObserver' in window && sections.length) {
    const spy = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) return;
          navLinks.forEach((link) => {
            link.classList.toggle('is-active', link.dataset.nav === entry.target.id);
          });
        });
      },
      { rootMargin: '-42% 0px -52% 0px', threshold: 0 }
    );
    sections.forEach((section) => spy.observe(section));
  }
}

initI18n();
initChrome();

const detector = initSegmenter();
initAnatomy(detector);
initCompare();
initQuiz();
