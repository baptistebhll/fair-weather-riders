// The landing art: every week of 2024 on Divvy (window.HERO, from build.py), one line per week tracing rides hour by
// hour, Monday to Sunday, coloured by temperature, with a dot for each hour of real rain or snow. Hover or tap reads
// the hour out. The landing is fitted to the screen: exactly its height, its width without a scrollbar, and the type
// shrunk on short screens so the drawing keeps room; the canvas is drawn at the screen's own pixel density.
(function () {
  var H = window.HERO, hero = document.querySelector('.hero'), art = hero && hero.querySelector('.art');
  if (!H || !art) return;
  var raw = atob(H.data), B = 6, N = raw.length / B, DAYS = N / 24;
  var speed = new Float32Array(N), dir = new Float32Array(N), temp = new Float32Array(N), wet = new Float32Array(N), rides = new Float32Array(N);
  for (var i = 0; i < N; i++) {
    var s = raw.charCodeAt(B * i);
    speed[i] = s === 255 ? NaN : s / 10;
    dir[i] = raw.charCodeAt(B * i + 1) * 2;
    temp[i] = raw.charCodeAt(B * i + 2) - 50;
    wet[i] = raw.charCodeAt(B * i + 3) / 10;
    rides[i] = raw.charCodeAt(B * i + 4) * 256 + raw.charCodeAt(B * i + 5);
  }
  var WEEKS = Math.floor(DAYS / 7), P = 7 * 24;                       // 2024 starts on a Monday
  var top = rides.slice().sort()[Math.floor(N * 0.998)];                 // a near-maximum, so one record hour sets no scale

  var canvas = art.querySelector('canvas.field'), mark = art.querySelector('canvas.mark');
  var ctx = canvas.getContext('2d'), mctx = mark.getContext('2d');
  var masthead = hero.querySelector('.masthead'), readout = hero.querySelector('.readout');
  var W = 0, A = 0, raf, padX, step, amp, y0, started = false;
  var css = getComputedStyle(hero), C = function (v) { return css.getPropertyValue('--' + v).trim(); };
  function rgb(hex) { return [1, 3, 5].map(function (k) { return parseInt(hex.slice(k, k + 2), 16); }); }
  var PAPER = C('paper'), INK = C('ink'), SOFT = C('ink-soft'), MARK = C('mark');   // the landing's colours, from style.css
  var LINE = [[-6, rgb(C('cold'))], [11, rgb(C('mild'))], [25, rgb(C('warm'))]];
  var MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

  function colour(t) {
    var a = LINE[0], b = LINE[1];
    if (t > b[0]) { a = LINE[1]; b = LINE[2]; }
    var f = Math.max(0, Math.min(1, (t - a[0]) / (b[0] - a[0])));
    return 'rgb(' + [0, 1, 2].map(function (k) { return Math.round(a[1][k] + f * (b[1][k] - a[1][k])); }).join(',') + ')';
  }

  // Width without the scrollbar, then the largest type that leaves the drawing at least 45% of the screen.
  function fit() {
    document.documentElement.style.setProperty('--vw', document.documentElement.clientWidth + 'px');
    var f = 1;
    masthead.style.setProperty('--fit', f);
    while (art.getBoundingClientRect().height < hero.clientHeight * 0.45 && f > 0.6) {
      f = Math.round((f - 0.04) * 100) / 100;
      masthead.style.setProperty('--fit', f);
    }
  }

  function size() {
    var r = art.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    W = r.width; A = r.height;
    [canvas, mark].forEach(function (c) {
      c.width = Math.round(W * dpr); c.height = Math.round(A * dpr);
      c.style.width = W + 'px'; c.style.height = A + 'px';
      c.getContext('2d').setTransform(c.width / W, 0, 0, c.height / A, 0, 0);
    });
    padX = W < 600 ? 28 : Math.max(48, Math.round(W * 0.04));
    step = (A - 16) / (WEEKS - 1 + 4.6); amp = step * 4.6; y0 = 8 + amp;      // week k's baseline: y0 + k * step
  }

  function px(j) { return padX + j / (P - 1) * (W - 2 * padX); }
  function py(k, j) { return y0 + k * step - Math.min(1.15, rides[k * P + j] / top) * amp; }
  function drawWeek(k) {
    var base = y0 + k * step;
    ctx.beginPath(); ctx.moveTo(px(0), base + 1);
    for (var j = 0; j < P; j++) ctx.lineTo(px(j), py(k, j));
    ctx.lineTo(px(P - 1), base + 1); ctx.closePath();
    ctx.fillStyle = PAPER; ctx.fill();                                    // hides the weeks above behind this one
    ctx.lineWidth = Math.min(1.1, .6 + step * .06); ctx.lineJoin = ctx.lineCap = 'round';
    for (j = 1; j < P; j++) {
      ctx.strokeStyle = colour(temp[k * P + j]);
      ctx.beginPath(); ctx.moveTo(px(j - 1), py(k, j - 1)); ctx.lineTo(px(j), py(k, j)); ctx.stroke();
    }
    ctx.fillStyle = INK;
    for (j = 0; j < P; j++) if (wet[k * P + j] >= 0.5) {
      ctx.beginPath();
      ctx.arc(px(j), py(k, j), Math.min(2.4, 1.2 + wet[k * P + j] * 0.25) * Math.min(1, .3 + W / 1300, step / 8), 0, 2 * Math.PI);
      ctx.fill();
    }
    var d = new Date(2024, 0, 1 + 7 * k);
    if (d.getDate() <= 7 && (step * 4.3 >= 15 || d.getMonth() % 3 === 0)) {  // each month's first week; quarters when tight
      ctx.font = '500 10px "Libre Franklin", "Helvetica Neue", Arial, sans-serif';
      ctx.fillStyle = SOFT; ctx.textBaseline = 'middle';
      ctx.fillText(W < 600 ? MONTHS[d.getMonth()][0] : MONTHS[d.getMonth()], W < 600 ? 8 : 12, base - 2);
    }
  }

  function draw(animate) {
    cancelAnimationFrame(raf);
    mctx.clearRect(0, 0, W, A);
    ctx.fillStyle = PAPER; ctx.fillRect(0, 0, W, A);
    var done = 0, start = performance.now();
    (function frame(now) {
      var upto = animate ? Math.min(WEEKS, Math.ceil(WEEKS * (now - start) / 2200)) : WEEKS;
      for (; done < upto; done++) drawWeek(done);
      if (done < WEEKS) raf = requestAnimationFrame(frame);
    })(start);
  }

  var POINTS = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'];
  function hourName(h) { return h === 0 ? 'midnight' : h === 12 ? 'noon' : (h % 12) + (h < 12 ? ' a.m.' : ' p.m.'); }
  var slot = {};
  ['date', 'time', 'rides', 'temp', 'wind', 'wet'].forEach(function (k) { slot[k] = readout.querySelector('.r-' + k); });
  var idle = (window.matchMedia('(hover: none)').matches ? 'Touch' : 'Hover over') + ' the drawing to read an hour.';
  function show(i) {
    readout.classList.toggle('on', i !== null);
    for (var k in slot) slot[k].textContent = '';
    slot.wet.classList.remove('dry');
    if (i === null) { slot.date.textContent = idle; return; }
    slot.date.textContent = new Date(2024, 0, 1 + Math.floor(i / 24))
      .toLocaleDateString('en-US', { weekday: 'long', month: 'long', day: 'numeric' });
    slot.time.textContent = hourName(i % 24);
    slot.rides.textContent = rides[i].toLocaleString('en-US') + ' rides';
    slot.temp.textContent = Math.round(temp[i]).toString().replace('-', '\u2212') + ' °C';
    slot.wind.textContent = isNaN(speed[i]) ? '' : speed[i].toFixed(1) + ' m/s ' + POINTS[Math.round(dir[i] / 45) % 8];
    if (wet[i] >= 0.2) slot.wet.textContent = wet[i].toFixed(1) + ' mm';
    else { slot.wet.textContent = 'dry'; slot.wet.classList.add('dry'); }
  }
  show(null);

  // The line nearest the pointer among those visible in that column: later weeks hide whatever lies below their line.
  function read(x, y) {
    var j = Math.round((x - padX) / (W - 2 * padX) * (P - 1));
    if (j < 0 || j >= P) return;
    var k = 0, best = Infinity, cover = Infinity;
    for (var m = WEEKS - 1; m >= 0; m--) {
      var ym = py(m, j);
      if (ym > cover) continue;
      cover = ym;
      if (Math.abs(ym - y) < best) { best = Math.abs(ym - y); k = m; }
    }
    var i = k * P + j;
    mctx.clearRect(0, 0, W, A);
    mctx.strokeStyle = MARK; mctx.lineWidth = 1.5;
    mctx.beginPath(); mctx.arc(px(j), py(k, j), 5, 0, 2 * Math.PI); mctx.stroke();
    show(i);
  }
  function point(e) { var r = art.getBoundingClientRect(); read(e.clientX - r.left, e.clientY - r.top); }
  art.addEventListener('pointermove', point);
  art.addEventListener('pointerdown', point);
  art.addEventListener('pointerleave', function () { mctx.clearRect(0, 0, W, A); show(null); });

  // Redraw only when the drawing's own box changes size (a resize, a rotation, the web fonts arriving).
  new ResizeObserver(function () {
    if (!started) return;
    var r = art.getBoundingClientRect();
    if (Math.abs(r.width - W) < 0.5 && Math.abs(r.height - A) < 0.5) return;
    size(); draw(false);
  }).observe(art);
  window.addEventListener('resize', fit);

  var still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  fit();
  Promise.race([document.fonts.ready, new Promise(function (r) { setTimeout(r, 1500); })]).then(function () {
    fit(); size(); draw(!still); started = true;
  });
})();
