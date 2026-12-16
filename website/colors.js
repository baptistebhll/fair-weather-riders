// Colour choice. The page's own is set on <html> (data-page, data-hero; style.css has the palettes).
// ?page=white&hero=black overrides it for a look; ?colors adds a small switcher in the corner.
(function () {
  var q = new URLSearchParams(location.search), root = document.documentElement;
  var CHOICES = { page: ['cream', 'white', 'gray'], hero: ['night', 'black'] };
  for (var k in CHOICES) if (q.get(k)) root.dataset[k] = q.get(k);
  if (!q.has('colors')) return;
  document.addEventListener('DOMContentLoaded', function () {
    var box = document.createElement('div');
    box.className = 'swatches';
    box.innerHTML = Object.keys(CHOICES).map(function (k) {
      var now = root.dataset[k] || CHOICES[k][0];
      return (k === 'page' ? 'Article' : 'Landing') + CHOICES[k].map(function (v) {
        var p = new URLSearchParams(location.search); p.set(k, v);
        return '<a href="?' + p + '"' + (v === now ? ' aria-current="true"' : '') + '>' + v + '</a>';
      }).join('');
    }).join('<br>');
    document.body.append(box);
  });
})();
