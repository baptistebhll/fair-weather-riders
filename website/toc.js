// Live table of contents in the left margin, shown only when the margin has room
// and once the reader reaches the first chapter. Chapters (h2) are listed; the
// current one is highlighted and its sections (h3) unfold under it.
(() => {
  const SKIP = 'nav, .label, figure, details';
  const heads = [...document.querySelectorAll('h2, h3')].filter(h => !h.closest(SKIP));
  if (heads.length < 3) return;

  const slug = s => s.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 40);
  const label = h => (h.dataset.toc || [...h.childNodes].find(n => n.nodeType === 3 && n.textContent.trim())?.textContent || h.textContent)
    .trim().replace(/\s*[—–]\s*$/, '');

  const toc = document.createElement('nav');
  toc.className = 'toc';
  toc.setAttribute('aria-label', 'Table of contents');
  const list = document.createElement('ol');
  let group = null;
  const items = heads.map(h => {
    if (!h.id) h.id = slug(label(h)) || 'section';
    const li = document.createElement('li');
    const a = document.createElement('a');
    // a chapter links to its article, whose id is the clean one (the heading's ends in -h)
    a.href = '#' + (h.tagName === 'H2' && h.closest('article')?.id || h.id);
    a.textContent = label(h);
    li.append(a);
    if (h.tagName === 'H2') {
      group = document.createElement('ol');
      li.append(group);
      list.append(li);
    } else if (group) {
      group.append(li);
    }
    return { h, li };
  });
  toc.append(list);
  document.body.append(toc);

  const first = heads.find(h => h.tagName === 'H2');
  const text = document.querySelector('main p, article p, section p') || first;

  const place = () => {
    // the article's own figures only: the full-width landing drawing starts at the window's edge
    const left = Math.min(text.getBoundingClientRect().left, ...[...document.querySelectorAll('article figure')].map(f => f.getBoundingClientRect().left));
    const room = left - 48;
    toc.style.width = Math.min(room, 270) + 'px';
    toc.hidden = room < 170;
  };

  const update = () => {
    const line = innerHeight * 0.3;
    let cur = null;
    for (const it of items) if (it.h.getBoundingClientRect().top < line) cur = it;
    const t = toc.getBoundingClientRect(), ad = document.querySelector('.ad.bleed')?.getBoundingClientRect();
    toc.classList.toggle('on', first.getBoundingClientRect().top < innerHeight * 0.6
      && !(ad && ad.bottom > t.top && ad.top < t.bottom));   // full-width ad passing under it: step aside
    for (const it of items) it.li.classList.remove('here', 'open');
    if (!cur) return;
    cur.li.classList.add('here');
    const chapter = cur.h.tagName === 'H2' ? cur.li : cur.li.parentElement.closest('li');
    chapter?.classList.add('open');
  };

  let ticking = false;
  addEventListener('scroll', () => {
    if (ticking) return;
    ticking = true;
    requestAnimationFrame(() => { update(); ticking = false; });
  }, { passive: true });
  addEventListener('resize', () => { place(); update(); });
  place();
  update();
})();
