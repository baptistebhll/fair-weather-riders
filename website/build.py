"""Build the newspaper page (index.html, img/) from the story notebook.

    python website/build.py [story.ipynb]      # also needs nbformat and markdown-it-py

A '#' cell opens an article; a '> quote' in a story cell is a pull quote: an italic line is its standfirst, '*By Name · Role*' its byline.
A '! −56% | what it counts' line is a key number, set large in the right margin beside the paragraph after it
(under that paragraph on narrow screens); take it from the text, one or two per article. Cell tags:
front (the editor's note), method (a 'How we measured this' box), note (small print), team and colophon
(the footer), skip (left out). Code cells contribute their SVG, PNG and Plotly outputs; tables are left out.
A code cell's metadata may hold alt: one text per figure."""
import base64
import html
import json
import re
import os
import struct
import sys
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
from markdown_it import MarkdownIt

HERE = Path(__file__).parent
NB = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'story.ipynb'
IMG = HERE / 'img'
BASEMAP = json.loads((HERE / 'chicago_basemap.json').read_text())
WIDE = {True: ' class="wide"', False: ''}
DATA = Path(os.environ.get('FWR_DATA', HERE.parent / 'data'))
WEATHER = DATA / 'processed/tables/weather_era5_loop_hourly.parquet'
COUNTS = DATA / 'processed/divvy/hourly_counts.parquet'
PAPER, LAND, STREETS = '#f4f0e6', '#e8e2d3', '#cbc3af'

# Short labels for the margin contents; other headings show as they are.
SHORT = {
    'When it rains, do Divvy riders take an Uber?': 'Rain and ride-hail',
    'After the rain, who gets back on a Divvy?': 'After the rain',
    'Wind: riding in the Windy City': 'Wind',
    'Temperature and the Chicago cyclist': 'Temperature',
    'Can the missing cyclists fill all those cars?': 'Missing cyclists',
    'Heavier rain, bigger switch': 'Heavier rain',
    'When does it matter most?': 'Time of day',
    'What rain does to a ride-hail trip': 'Slower, dearer rides',
    'Which trips does the rain add?': 'Short trips added',
    'Same distance, higher fare, same tip': 'Fares and tips',
    'Does it get worse as the rain goes on?': 'Continuing rain',
    'Which bikes keep their riders?': 'Electric vs classic',
    'Members and occasional riders': 'Members vs casual',
    'Does the same rain matter more in winter?': 'Seasons',
    'How windy is the Windy City?': 'How windy?',
    'Where does the wind bite?': 'Where it bites',
    'How much will the headwind cost you?': 'Headwind cost',
    'A little help from the motor': 'Electric share',
    'Is 12 °C warm or cold?': 'Recent weather',
    'Do we get used to the cold?': 'Cold spells',
    'Does the weather change your schedule?': 'Departure times',
    'Further, or slower?': 'Distance and duration',
    'What we found': 'Findings',
}

md = MarkdownIt('commonmark', {'typographer': True}).enable(['replacements', 'smartquotes'])


def esc(s):
    return html.escape(s, quote=True)


def slug(s):
    return re.sub(r'[^a-z0-9]+', '-', s.lower()).strip('-')


def render(src):
    """Markdown to HTML, notebook headings one level down (## → h3), numbering dropped, short TOC labels added."""
    src = re.sub(r'^(#{2,3}) (?:\d+\. )?', lambda m: '#' + m.group(1) + ' ', src, flags=re.M)
    src = re.sub(r'^! (.+?) \| (.+)$', keynum, src, flags=re.M)
    out = md.render(src)
    out = re.sub(r'<aside class="keynum">.*?</aside>\n<p>.*?</p>', r'<div class="kn">\g<0></div>', out, flags=re.S)

    def label(m):
        short = SHORT.get(html.unescape(re.sub('<[^>]+>', '', m.group(2))))
        return f'<h{m.group(1)}' + (f' data-toc="{esc(short)}"' if short else '') + f'>{m.group(2)}</h{m.group(1)}>'
    return re.sub(r'<h([34])>(.*?)</h\1>', label, out)


def inline(s):
    return md.renderInline(s)


def keynum(m):
    """A '! number | what it counts' line as a margin figure; numbers keep their units on the same line."""
    what = re.sub(r'(\d) (?=°C|m/s|s\b)', '\\1\u00a0', m.group(2))
    return f'<aside class="keynum"><span class="n">{esc(m.group(1))}</span> <span class="what">{inline(what)}</span></aside>\n'


def head(src):
    """Split an opening cell into title, standfirst, (name, role) and the body markdown."""
    blocks = [b.strip() for b in src.strip().split('\n\n')]
    title = blocks.pop(0).lstrip('# ').strip()
    stand, by = None, None
    while blocks and re.fullmatch(r'\*[^*].*\*', blocks[0]):
        text = blocks.pop(0)[1:-1]
        if text.startswith('By '):
            by = tuple(p.strip() for p in text[3:].split('·'))
        else:
            stand = text
    return title, stand, by, '\n\n'.join(blocks)


def dropcap(body_html):
    return body_html.replace('<p>', '<p class="dropcap">', 1)


def png_size(raw):
    return struct.unpack('>II', raw[16:24])


def basemap(layout):
    """Swap the tile style (blocked offline and by strict pages) for the city's outline drawn from GeoJSON."""
    m = layout['map']
    lat, lon = m.get('center', {}).get('lat', 41.9), m.get('center', {}).get('lon', -87.67)
    sea = {'type': 'Feature', 'properties': {}, 'geometry': {'type': 'Polygon', 'coordinates': [[
        [lon - 1.5, lat - 1], [lon + 1.5, lat - 1], [lon + 1.5, lat + 1], [lon - 1.5, lat + 1], [lon - 1.5, lat - 1]]]}}
    m['style'] = 'white-bg'
    m['layers'] = [
        {'sourcetype': 'geojson', 'source': sea, 'type': 'fill', 'color': PAPER, 'below': 'traces'},
        {'sourcetype': 'geojson', 'source': BASEMAP['city'], 'type': 'fill', 'color': LAND, 'below': 'traces'},
        {'sourcetype': 'geojson', 'source': BASEMAP['areas'], 'type': 'line', 'color': STREETS,
         'line': {'width': 0.6}, 'below': 'traces'},
    ]


def figures(cell, art, author, counter, scripts):
    out = []
    alts = cell.metadata.get('alt', [])
    for o in cell.get('outputs', []):
        data = o.get('data', {})
        alt = alts[len(out)] if len(out) < len(alts) else ''
        credit = f'<figcaption><span class="credit">Graphic: {esc(author)}</span></figcaption>'
        if 'application/vnd.plotly.v1+json' in data:
            counter[0] += 1
            fid = f'{art}-{counter[0]:02d}'
            fig = data['application/vnd.plotly.v1+json']
            fig = {'data': fig['data'], 'layout': fig['layout']}
            is_map = 'map' in fig['layout']
            if is_map:
                basemap(fig['layout'])
            wide = is_map or 'polar' in fig['layout']
            (IMG / f'{fid}.js').write_text(f'(window.FIGS=window.FIGS||{{}})[{json.dumps(fid)}]='
                                           + json.dumps(fig, separators=(',', ':')) + ';\n')
            scripts.append(f'img/{fid}.js')
            out.append(f'<figure{WIDE[wide]}>\n  <div class="plot{" plot-map" if is_map else ""}" '
                       f'id="{fid}" data-fig="{fid}" role="img" aria-label="{esc(alt)}"></div>\n  {credit}\n</figure>')
        elif 'image/svg+xml' in data:
            counter[0] += 1
            fid = f'{art}-{counter[0]:02d}'
            svg = data['image/svg+xml']
            svg = ''.join(svg) if isinstance(svg, list) else svg
            out.append(f'<figure class="wide">\n  {inline_svg(svg, fid, alt)}\n  {credit}\n</figure>')  # all as wide: their type matches (plots.PAGE)
        elif 'image/png' in data:
            counter[0] += 1
            fid = f'{art}-{counter[0]:02d}'
            raw = base64.b64decode(data['image/png'])
            (IMG / f'{fid}.png').write_bytes(raw)
            w, h = png_size(raw)
            src = f'img/{fid}.png'
            out.append(f'<figure{WIDE[w >= 750]}>\n  <a href="{src}"><img src="{src}" width="{w}" '
                       f'height="{h}" alt="{esc(alt)}" loading="lazy"></a>\n  {credit}\n</figure>')
    return out


def inline_svg(svg, fid, alt):
    """A matplotlib SVG ready to sit in the page: no white backgrounds, ids made unique to this figure, sized by
    the column, its text left as text so the page's fonts set it."""
    svg = re.sub(r'<\?xml.*?\?>|<!DOCTYPE.*?>|<!--.*?-->|<metadata>.*?</metadata>', '', svg, flags=re.S)
    svg = re.sub(r'<style type="text/css">.*?</style>', '', svg, flags=re.S)       # its * rule would reach the page
    # the figure's and the axes' white backgrounds let the paper through (their patches come first in each group)
    svg = re.sub(r'(<g id="patch_\d+">\s*<path d="[^"]*"\s*style=")fill: #ffffff', r'\1fill: none', svg)
    # the chart's ink, soft ink and rules take the page's colours (src/utils/plots.py PAL)
    for hex_, var in [('#1c1b18', 'ink'), ('#4b4840', 'ink-soft'), ('#ddd6c7', 'hair')]:
        svg = svg.replace(hex_, f'var(--{var})')
    svg = re.sub(r'\bid="([^"]+)"', rf'id="{fid}-\1"', svg)
    svg = re.sub(r'url\(#([^)]+)\)', rf'url(#{fid}-\1)', svg)
    svg = re.sub(r'href="#([^"]+)"', rf'href="#{fid}-\1"', svg)
    svg = re.sub(r'<svg\b[^>]*?\s(viewBox="[^"]+")[^>]*>',
                 rf'<svg class="chart" \1 xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
                 rf'role="img" aria-label="{esc(alt)}">', svg, count=1)
    return svg.strip()


def hero(year=2024):
    """The landing's data: each hour of the year as 6 bytes (wind ×10, direction / 2, °C + 50, rain or snow mm ×10, Divvy rides as 2 bytes)."""
    w = pd.read_parquet(WEATHER).drop_duplicates('time_local').set_index('time_local')
    w = w.reindex(pd.date_range(f'{year}-01-01', f'{year}-12-31 23:00', freq='h'))   # the spring-forward hour stays empty
    b = np.stack([(w.wind_speed_10m * 10).round().clip(0, 254).fillna(255),
                  (w.wind_direction_10m / 2).round().clip(0, 180).fillna(0),
                  (w.temperature_2m + 50).round().clip(0, 254).fillna(50),
                  (w.precipitation * 10).round().clip(0, 254).fillna(0)], axis=1).astype(np.uint8)
    t = pd.read_parquet(COUNTS).groupby('hour').trips.sum().reindex(w.index).fillna(0).clip(0, 65535).astype('>u2')
    b = np.concatenate([b, t.to_numpy().view(np.uint8).reshape(-1, 2)], axis=1)
    (HERE / 'hero-data.js').write_text('window.HERO={"year":%d,"data":"%s"};\n' % (year, base64.b64encode(b.tobytes()).decode()))


def build():
    nb = nbformat.read(NB, as_version=4)
    hero()
    IMG.mkdir(exist_ok=True)
    for old in IMG.glob('*'):
        old.unlink()
    editor, articles, team, colophon, scripts = '', [], '', '', []
    art = None  # the open article: dict(id, title, stand, by, parts)
    counter = [0]
    for cell in nb.cells:
        tags = cell.metadata.get('tags', [])
        if 'skip' in tags:
            continue
        if cell.cell_type == 'code':
            if art:
                art['parts'] += figures(cell, art['id'], art['by'][0], counter, scripts)
            continue
        src = cell.source
        if 'front' in tags:
            _, _, by, body = head(src)
            editor = (dropcap(render(body))
                      + (f'<p class="signature">— <span>{esc(by[0])}</span>, {esc(by[1])}</p>\n' if by else ''))
        elif 'team' in tags or 'colophon' in tags:
            first, _, rest = src.partition('\n')
            if 'team' in tags:
                team = (f'<h2 class="label" id="contributors-h">{esc(first.lstrip("# "))}</h2>\n' + render(rest))
            else:
                colophon = f'<p><strong>{esc(first.lstrip("# "))}.</strong> {inline(rest.strip())}</p>\n'
        elif src.startswith('# '):
            title, stand, by, body = head(src)
            short = SHORT.get(title, title)
            counter = [0]
            art = {'id': slug(short), 'title': title, 'short': short, 'stand': stand,
                   'by': by or ('', ''), 'parts': [dropcap(render(body))]}
            articles.append(art)
        elif 'method' in tags:
            first, _, rest = src.partition('\n')
            art['parts'].append(f'<details class="method">\n  <summary>{esc(first.lstrip("# "))}</summary>\n'
                                f'{render(rest)}</details>')
        elif 'note' in tags:  # small print, folded: '**Limits.** ...' is summarised as Limits, the rest as The numbers
            lead = re.match(r'\*\*([^*]+?)\.?\*\*\s*', src)
            summary, src = (lead.group(1), src[lead.end():]) if lead else ('The numbers', src)
            art['parts'].append(f'<details class="numbers">\n  <summary>{esc(summary)}</summary>\n{render(src)}</details>')
        else:
            art['parts'].append(render(src))

    contents = '\n'.join(f'    <li><a href="#{a["id"]}">{inline(a["title"])}</a> <span class="by">{esc(a["by"][0])}</span></li>'
                         for a in articles)
    body = []
    for a in articles:
        name, role = (a['by'] + ('',))[:2]
        body.append(f'''<article id="{a["id"]}" aria-labelledby="{a["id"]}-h">
<header>
  <h2 id="{a["id"]}-h" data-toc="{esc(a["short"])}">{inline(a["title"])}</h2>
''' + (f'  <p class="standfirst">{inline(a["stand"])}</p>\n' if a['stand'] else '')
                    + f'  <p class="byline"><span class="name">By {esc(name)}</span> <span class="role">{esc(role)}</span></p>\n'
                    + '</header>\n\n' + '\n'.join(a['parts']) + '\n</article>')
    script_tags = ''.join(f'<script src="{s}" defer></script>\n' for s in scripts)
    # two made-up ads, each just before a section: hail before the rain story's fares ("How much? Read on."),
    # North Pier's windproof shell before the wind story's headwind cost
    for i, a in enumerate(articles):
        for story, heading, anchor, ad in ADS:
            if a['id'] == story:
                assert heading in body[i], f'{anchor}: heading not found in {story}'
                body[i] = body[i].replace(heading, ad.replace('{anchor}', anchor) + heading.replace('<h3', f'<h3 id="{anchor}"'))
    page = TEMPLATE.format(editor=editor, contents=contents, articles='\n\n'.join(body), team=team,
                           colophon=colophon, scripts=script_tags)
    (HERE / 'index.html').write_text(page)
    print(f'{len(articles)} articles, {len(list(IMG.glob("*.png")))} images, {len(scripts)} interactive charts')


HAIL = '''<aside class="ad" aria-label="Advertisement (a made-up one)">
  <p class="ad-label">Advertisement</p>
  <div class="hail">
    <div class="hail-copy">
      <p class="hail-brand">hail</p>
      <p class="hail-head">Caught in the rain?<br>Your ride is 4&nbsp;minutes away.</p>
      <div class="hail-row"><span class="hail-cta">Get a ride</span><p class="hail-fine">Wet-weather pricing may apply. How much? Read on.</p></div>
    </div>
    <svg class="hail-map" viewBox="0 0 300 160" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
      <rect width="300" height="160" fill="#1b242d"/>
      <path d="M0 14H300M0 42H300M0 96H300M0 122H300M0 148H300M22 0V160M48 0V160M76 0V160M104 0V160M168 0V160M194 0V160M220 0V160" stroke="#2a3540" stroke-width="2"/>
      <path d="M0 40H300M140 0V160" stroke="#34424e" stroke-width="5"/>
      <path d="M0 70C40 72 70 60 110 66S170 76 214 62L236 58M110 66C106 96 114 126 106 160" fill="none" stroke="#2c4a5c" stroke-width="7"/>
      <path d="M234 0C228 40 242 70 230 100C222 125 238 145 232 160H300V0Z" fill="#26404f"/>
      <text x="252" y="110" font-size="9" fill="#5f7f92" text-anchor="middle" font-style="italic">Lake</text>
      <path d="M62 112V88H140V48H196" fill="none" stroke="#ff6b57" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
      <rect x="55" y="105" width="14" height="14" fill="#f4f1ea"/><rect x="59" y="109" width="6" height="6" fill="#1b242d"/>
      <circle cx="196" cy="48" r="7" fill="#1b242d" stroke="#ff6b57" stroke-width="4"/>
      <rect x="72" y="62" width="38" height="17" rx="8.5" fill="#f4f1ea"/>
      <text x="91" y="74" font-size="9.5" font-weight="700" fill="#111" text-anchor="middle">4 min</text>
      <text x="74" y="126" font-size="9" fill="#9aa7b2">Clark &amp; Lake</text>
      <text x="148" y="36" font-size="9" fill="#9aa7b2">River North</text>
    </svg>
  </div>
  <a class="ad-skip" href="#{anchor}">Skip advertisement</a>
</aside>
'''

PIER = '''<aside class="ad" aria-label="Advertisement (a made-up one)">
  <p class="ad-label">Advertisement</p>
  <div class="pier">
    <div class="pier-copy">
      <p class="pier-brand">North Pier</p>
      <p class="pier-head">Made for<br>the eleven<br>rainy months.</p>
      <p class="pier-sub">The Lakefront shell: windproof, waterproof, packs into its own pocket.</p>
      <span class="pier-btn">Shop the shell</span>
    </div>
    <svg class="pier-pic" viewBox="0 0 200 280" aria-hidden="true">
      <rect width="200" height="280" fill="#2f4a3c"/>
      <path d="M20 0l-14 60M60 10l-14 60M110 0l-14 60M160 20l-14 60M190 0l-14 60M40 120l-14 60M140 130l-14 60M180 200l-14 60M70 210l-14 60" stroke="#d9e0d5" stroke-opacity=".25"/>
      <path d="M100 60c-14 0-24 6-28 14l-30 22-8 120h26l6-78v96h68v-96l6 78h26l-8-120-30-22c-4-8-14-14-28-14z" fill="#e8b33c"/>
      <path d="M86 66c4 10 24 10 28 0" fill="none" stroke="#2f4a3c" stroke-width="3"/>
      <path d="M100 74v150" stroke="#2f4a3c" stroke-width="2"/>
      <path d="M78 140h12M110 140h12" stroke="#2f4a3c" stroke-width="3"/>
    </svg>
  </div>
  <a class="ad-skip" href="#{anchor}">Skip advertisement</a>
</aside>
'''

ADS = [('rain-and-ride-hail', '<h3 data-toc="Fares and tips">', 'fares-and-tips', HAIL),
       ('wind', '<h3 data-toc="Headwind cost">', 'headwind-cost', PIER)]

TEMPLATE = '''<!DOCTYPE html>
<html lang="en" data-page="gray" data-hero="black">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Fair-weather riders: what Chicago's weather does to a Divvy ride</title>
<meta name="description" content="A weather supplement on Divvy, Chicago's bike-share: rain, wind and temperature against 24 million trips, 2021 to 2025.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Libre+Franklin:ital,wght@0,400..700;1,400&amp;family=Newsreader:ital,opsz,wght@0,6..72,400..700;1,6..72,400..600&amp;family=UnifrakturMaguntia&amp;family=Bebas+Neue&amp;display=swap">
<link rel="stylesheet" href="style.css">
<script src="colors.js"></script>
</head>
<body>
<a class="skip" href="#contents">Skip to the contents</a>

<header class="hero">
  <p class="flag"><span class="nameplate">KungFuPandas</span></p>
  <figure class="art" aria-hidden="true"><canvas class="field"></canvas><canvas class="mark"></canvas></figure>
  <div class="masthead">
    <div>
      <h1 class="headline">Fair-weather riders</h1>
      <p class="tagline">How rain, wind and cold change the way Chicago rides Divvy</p>
      <p class="credits">By <strong>Baptiste Bouilhol</strong>, <strong>Eliott Cuvillier</strong>, <strong>Anatole Debierre</strong>, <strong>Eloi des Robert</strong> and <strong>Grégoire Fischer</strong> · Lausanne, December 2026</p>
    </div>
    <p class="legend"><strong>Every week of 2024 on Divvy.</strong> Each line traces a week of rides, hour by hour, Monday to Sunday: commuting peaks on weekdays, long afternoons at weekends. Its colour runs from <span class="cold">cold</span> to <span class="warm">warm</span>; a dot marks an hour of real rain or snow. </p>
    <p class="readout" aria-live="polite"><span class="r-date">Hover over the drawing to read an hour.</span><span class="r-time"></span><span class="r-rides"></span><span class="r-temp"></span><span class="r-wind"></span><span class="r-wet"></span></p>
  </div>
</header>

<main>

<section class="editor" id="editor" aria-labelledby="editor-label">
  <h2 class="label" id="editor-label">From the editor</h2>
{editor}</section>

<nav class="contents" id="contents" aria-labelledby="contents-label">
  <h2 class="label" id="contents-label">In this issue</h2>
  <ol>
{contents}
  </ol>
</nav>

{articles}

</main>

<footer>
<aside class="contributors" aria-labelledby="contributors-h">
{team}</aside>

<div class="colophon">
{colophon}  <p>Fair-weather riders is the data story of team KungFuPandas for EPFL's Applied Data Analysis course (CS-401), 2026. Built from our story notebook; set in Newsreader and Libre Franklin, nameplate in UnifrakturMaguntia, North Pier in Bebas Neue. The design is inspired by the New York Times's online long-reads: the nameplate bar, the full-width opening drawing and the headline set beneath it. The advertisements are made up: neither hail nor North Pier is a real company.</p>
  <p><strong>Data terms.</strong> Divvy trip data are owned by the City of Chicago and used under the <a href="https://divvybikes.com/data-license-agreement">Divvy Data License Agreement</a>; this project is not affiliated with, approved, endorsed or sponsored by Divvy, Lyft or the City of Chicago. <a href="https://open-meteo.com/">Weather data by Open-Meteo.com</a> (<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>), averaged and rounded; generated using Copernicus Climate Change Service information 2026. Rain gauges: <a href="https://mesonet.agron.iastate.edu/">Iowa Environmental Mesonet</a>, Iowa State University. Ride-hail counts and map boundaries: <a href="https://data.cityofchicago.org/">Chicago Data Portal</a>. This site provides applications using data that has been modified for use from its original source, www.cityofchicago.org, the official website of the City of Chicago. The City of Chicago makes no claims as to the content, accuracy, timeliness, or completeness of any of the data provided at this site. The data provided at this site is subject to change at any time. It is understood that the data provided at this site is being used at one’s own risk.</p>
</div>
</footer>

<script src="https://cdn.plot.ly/plotly-4.1.1.min.js" defer></script>
{scripts}<script src="plots.js" defer></script>
<script src="hero-data.js" defer></script>
<script src="hero.js" defer></script>
<script src="toc.js" defer></script>
</body>
</html>
'''

if __name__ == '__main__':
    build()
