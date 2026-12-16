// Renders the Plotly figures in the page's type and ink, at the type sizes of the other charts (src/utils/plots.py PAGE).
(function () {
  var FONT = '"Libre Franklin", "Helvetica Neue", Arial, sans-serif';
  var css = getComputedStyle(document.documentElement), C = function (v) { return css.getPropertyValue('--' + v).trim(); };
  var INK = C('ink'), SOFT = C('ink-soft'), HAIR = C('hair'), PAPER = C('paper');   // the page's colours, from style.css
  var CLEAR = 'rgba(0,0,0,0)', TEXT = 13, SMALL = 12;
  var FIGS = window.FIGS || {};

  function styleAxis(ax) {
    ax.gridcolor = HAIR;
    ax.linecolor = SOFT;
    ax.zerolinecolor = SOFT;
    ax.tickfont = Object.assign({}, ax.tickfont, { color: SOFT, size: TEXT });
    if (ax.title) ax.title = Object.assign(typeof ax.title === 'string' ? { text: ax.title } : ax.title, { font: { color: SOFT, size: TEXT } });
    return ax;
  }

  function build(id, width) {
    var fig = JSON.parse(JSON.stringify(FIGS[id]));
    var L = fig.layout;
    delete L.title;
    delete L.width;
    L.autosize = true;
    L.paper_bgcolor = CLEAR;
    L.plot_bgcolor = CLEAR;
    L.font = { family: FONT, color: INK, size: TEXT };
    L.hoverlabel = { font: { family: FONT, size: TEXT, color: INK }, bgcolor: PAPER, bordercolor: INK };
    L.legend = Object.assign({}, L.legend, { font: { family: FONT, size: TEXT, color: INK } });
    ['xaxis', 'yaxis'].forEach(function (k) { if (L[k]) styleAxis(L[k]); });
    (L.shapes || []).forEach(function (s) { if (s.line) s.line.color = SOFT; });
    (L.annotations || []).forEach(function (a) { a.font = Object.assign({}, a.font, { color: SOFT, size: SMALL }); });
    L.margin = { t: 36, r: 8, b: 50, l: 56 };
    var narrow = width < 560;

    if (!L.map) {
      L.height = narrow ? 420 : 380;
    }

    if (L.map) {
      var lake = L.map.layers[0], city = L.map.layers[1];                   // the basemap takes the paper's colours
      lake.color = PAPER; city.color = HAIR; city.opacity = 0.5;
      // Fit the original 640 x 620 map view to the column, zooming out on small screens.
      var h = narrow ? Math.round(width * 1.35) : Math.min(700, Math.round(width * 0.97));
      var scale = Math.min(width / 640, (h - 70) / 620);
      L.height = h;
      L.margin = { t: 0, r: 0, b: 70, l: 0 };
      L.map.zoom = 10.1 + Math.log(scale) / Math.LN2;
      L.coloraxis.colorbar = {
        orientation: 'h', x: 0.5, xanchor: 'center', y: -0.03, yanchor: 'top',
        len: Math.min(0.8, 360 / width), thickness: 10, outlinewidth: 0,
        tickfont: { color: SOFT, size: SMALL },
        title: { text: 'change in departures vs calm hours (%)', side: 'top', font: { size: TEXT, color: INK } }
      };
    }
    return fig;
  }

  var config = { displayModeBar: false, responsive: true, scrollZoom: false };
  var plots = Array.prototype.slice.call(document.querySelectorAll('[data-fig]'));

  function draw(el, first) {
    var id = el.getAttribute('data-fig');
    if (!FIGS[id]) return;
    var width = el.clientWidth || 600;
    if (!first && el._drawnWidth === width) return;
    el._drawnWidth = width;
    var fig = build(id, width);
    (first ? Plotly.newPlot : Plotly.react)(el, fig.data, fig.layout, config);
  }

  if (!window.Plotly) {
    plots.forEach(function (el) {
      el.textContent = 'This interactive chart needs JavaScript and a connection to the Plotly library.';
    });
    return;
  }

  plots.forEach(function (el) { draw(el, true); });

  // The map changes shape with the width, so redraw it on resize.
  var timer;
  window.addEventListener('resize', function () {
    clearTimeout(timer);
    timer = setTimeout(function () {
      plots.forEach(function (el) {
        var L = FIGS[el.getAttribute('data-fig')].layout;
        if (L.map) draw(el, false);
      });
    }, 200);
  });
})();
