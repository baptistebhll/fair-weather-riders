// Renders the Plotly figures in the page's type and ink.
(function () {
  var FONT = '"Libre Franklin", "Helvetica Neue", Arial, sans-serif';
  var INK = '#1c1b18', SOFT = '#4b4840', HAIR = '#d6cfbf', PAPER = '#f4f0e6';
  var CLEAR = 'rgba(0,0,0,0)';
  var FIGS = window.FIGS || {};

  function styleAxis(ax) {
    ax.gridcolor = HAIR;
    ax.linecolor = SOFT;
    ax.zerolinecolor = SOFT;
    ax.tickfont = Object.assign({}, ax.tickfont, { color: SOFT });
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
    L.font = { family: FONT, color: INK, size: 12 };
    L.hoverlabel = { font: { family: FONT, size: 12, color: INK }, bgcolor: '#fbf8f1', bordercolor: INK };
    L.legend = Object.assign({}, L.legend, { font: { family: FONT, size: 12, color: INK } });
    ['xaxis', 'yaxis'].forEach(function (k) { if (L[k]) styleAxis(L[k]); });
    (L.shapes || []).forEach(function (s) { if (s.line) s.line.color = SOFT; });
    (L.annotations || []).forEach(function (a) { a.font = Object.assign({}, a.font, { color: SOFT }); });
    L.margin = { t: 36, r: 8, b: 50, l: 56 };
    var narrow = width < 560;

    if (L.polar) {
      var polars = ['polar', 'polar2', 'polar3', 'polar4'];
      polars.forEach(function (p, i) {
        var P = L[p];
        P.bgcolor = CLEAR;
        P.angularaxis = Object.assign(P.angularaxis, { gridcolor: HAIR, linecolor: SOFT, color: SOFT });
        P.radialaxis = Object.assign(P.radialaxis, { gridcolor: HAIR, linecolor: HAIR, color: SOFT, angle: 22.5, tickangle: 22.5 });
        if (narrow) {
          var col = i % 2, row = Math.floor(i / 2);
          P.domain = { x: col ? [0.56, 1] : [0, 0.44], y: row ? [0, 0.42] : [0.58, 1] };
          L.annotations[i].x = col ? 0.78 : 0.22;
          L.annotations[i].y = row ? 0.42 : 1;
        }
      });
      fig.data.forEach(function (t) { t.marker = Object.assign({}, t.marker, { line: { color: PAPER, width: 0.5 } }); });
      L.height = narrow ? 540 : 340;
      L.margin = { t: 40, r: 24, b: 40, l: 24 };
      L.legend = Object.assign(L.legend, { y: narrow ? -0.02 : -0.02, x: 0 });
    }

    if (!L.polar && !L.map) {
      L.height = narrow ? 420 : 380;
    }

    if (L.map) {
      // Fit the original 640 x 620 map view to the column, zooming out on small screens.
      var h = narrow ? Math.round(width * 1.35) : Math.min(700, Math.round(width * 0.97));
      var scale = Math.min(width / 640, (h - 70) / 620);
      L.height = h;
      L.margin = { t: 0, r: 0, b: 70, l: 0 };
      L.map.zoom = 10.1 + Math.log(scale) / Math.LN2;
      L.coloraxis.colorbar = {
        orientation: 'h', x: 0.5, xanchor: 'center', y: -0.03, yanchor: 'top',
        len: Math.min(0.8, 360 / width), thickness: 10, outlinewidth: 0,
        tickfont: { color: SOFT, size: 11 },
        title: { text: 'change in departures vs calm hours (%)', side: 'top', font: { size: 12, color: INK } }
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

  // The wind roses and the map change shape with the width, so redraw them on resize.
  var timer;
  window.addEventListener('resize', function () {
    clearTimeout(timer);
    timer = setTimeout(function () {
      plots.forEach(function (el) {
        var L = FIGS[el.getAttribute('data-fig')].layout;
        if (L.polar || L.map) draw(el, false);
      });
    }, 200);
  });
})();
