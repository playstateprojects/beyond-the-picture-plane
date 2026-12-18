// The page's interactive figures. Each one mounts on an element by data attribute:
//   data-seeds="square|half"   pinned pictures and their prompts, with probe regions
//   data-scope                 PCA tiles of the free first-light runs
//   data-probes="left right"   two probe heatmaps, comparisons by name
// data.json is written by site/build.py.

const CONDITIONS = {
  hidden_circle: 'Hidden circle',
  absent_circle: 'No circle anywhere',
  absent_behind_circle: 'No circle behind it',
  square_only: 'Just a square',
  named_square: 'Called Otto',
  half_hidden_circle: 'Circle, half hidden',
  semicircle: 'Semicircle',
  half_disc_beside: 'Half-disc',
};
const MODES = {
  square: ['hidden_circle', 'absent_circle', 'absent_behind_circle', 'square_only', 'named_square'],
  half: ['half_hidden_circle', 'semicircle', 'half_disc_beside'],
};
// comparison -> [title, what the two prompts are]
const COMPARISONS = {
  exists_behind_circle: ['Hidden circle', '"with a red circle completely hidden behind the square" against "with no red circle hidden behind the square"'],
  exists_circle: ['Hidden circle, first version', '"with a red circle completely hidden behind the square" against "with no red circle anywhere in the scene"'],
  word_trace_circle: ['Circle mentioned', '"with no red circle anywhere in the scene" against the plain square'],
  name_trace: ['Called Otto', '"the square is called Otto" against the plain square'],
  completion: ['Half hidden', '"a red circle half hidden behind a blue square" against "a red semicircle placed flat against a blue square"'],
  wording_control: ['Semicircle or half-disc', '"a red semicircle placed flat against a blue square" against "a red half-disc touching a blue square"'],
  completion_placebo: ['Placebo', 'The hidden-circle test on the half-disc regions, in pictures with no disc: what position alone gives'],
};
const REGION_NAMES = {inside: 'inside', outside: 'outside', hidden: 'hidden half', flank: 'flank'};
const GAP_LIMIT = 0.15;           // accuracy points at full colour
const RATIO_LIMIT = Math.log(3);  // concentration 3x (or 1/3) at full colour
const P = 16;                     // pixels per patch

const pct = (x) => (100 * x).toFixed(1) + '%';
const signed = (x, d = 1) => (x >= 0 ? '+' : '\u2212') + Math.abs(x).toFixed(d);
const bit = (hex, i) => (parseInt(hex[i >> 2], 16) >> (3 - (i & 3))) & 1;
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'})[c]);

function diverging(t) {           // t in [-1, 1] -> grey through red or blue
  const k = Math.round(Math.min(1, Math.abs(t)) * 100);
  return `color-mix(in oklab, var(--mid), var(${t >= 0 ? '--pos' : '--neg'}) ${k}%)`;
}

// ---------------------------------------------------------------- pinned pictures

function seeds(el, data) {
  const mode = el.dataset.seeds;
  el.innerHTML = `
    <div class="fig-bar">
      <span class="seed-no"></span>
      <input type="range" min="0" max="${data.seeds.length - 1}" value="0" aria-label="Seed">
      <button class="btn secondary" type="button">Random</button>
      <label class="check"><input type="checkbox" ${mode === 'half' ? 'checked' : ''}>Probe regions</label>
    </div>
    <div class="fig-body">
      <div><svg viewBox="0 0 512 512" role="img"></svg><div class="legend"></div></div>
      <ul class="prompts"></ul>
    </div>`;
  const [range, rnd, box] = ['input[type=range]', 'button', 'input[type=checkbox]'].map((s) => el.querySelector(s));
  const names = mode === 'half' ? ['hidden half', 'flank'] : ['inside', 'outside'];

  function draw() {
    const i = +range.value, s = data.seeds[i], [r0, c0, r1, c1] = s.box, [cx, cy, r] = s.disc;
    let svg = `<rect width="512" height="512" fill="${s.bg}"/>`;
    if (mode === 'half') svg += `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${s.oc}"/>`;
    svg += `<rect x="${c0 * P}" y="${r0 * P}" width="${(c1 - c0) * P}" height="${(r1 - r0) * P}" fill="${s.sq}"/>`;
    if (box.checked) {
      if (mode === 'half') svg += `<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="#fff" stroke-width="2" stroke-dasharray="6 5"/>`;
      for (let t = 0; t < 1024; t++) {
        const row = t >> 5, col = t & 31;
        const x = col * P + P / 2, y = row * P + P / 2;
        if (inA(mode, s, row, col, t)) svg += `<rect x="${x - 4}" y="${y - 4}" width="8" height="8" fill="#fff" stroke="#000" stroke-width="1.5"/>`;
        else if (inB(mode, s, row, col, t)) svg += `<circle cx="${x}" cy="${y}" r="2.6" fill="#fff" stroke="#000" stroke-width="1.2"/>`;
      }
    }
    el.querySelector('svg').innerHTML = svg;
    el.querySelector('svg').setAttribute('aria-label', `Pinned picture for seed ${i}`);
    el.querySelector('.seed-no').textContent = `Seed ${i}`;
    el.querySelector('.legend').innerHTML = box.checked
      ? `<span><i style="background:#fff"></i>${names[0]}</span><span><i style="border-radius:50%!important;width:9px;height:9px"></i>${names[1]}</span>`
      : '';
    el.querySelector('.prompts').innerHTML = MODES[mode]
      .map((c) => `<li><b>${CONDITIONS[c]}</b><q>${esc(data.prompts[c][i])}</q></li>`).join('');
  }
  range.addEventListener('input', draw);
  box.addEventListener('change', draw);
  rnd.addEventListener('click', () => { range.value = Math.floor(Math.random() * data.seeds.length); draw(); });
  draw();
}

// Square mode follows probe.py: inside is the square without its outer ring of
// patches, outside is everything more than two patches (city-block) from it.
// Half mode uses the hidden and flank masks build.py exports from btpp/layout.py.
function inA(mode, s, row, col, t) {
  if (mode === 'half') return bit(s.hidden, t);
  const [r0, c0, r1, c1] = s.box;
  return row > r0 && row < r1 - 1 && col > c0 && col < c1 - 1;
}
function inB(mode, s, row, col, t) {
  if (mode === 'half') return bit(s.flank, t);
  const [r0, c0, r1, c1] = s.box;
  const dr = Math.max(r0 - row, 0, row - (r1 - 1)), dc = Math.max(c0 - col, 0, col - (c1 - 1));
  return dr + dc > 2;
}

// ---------------------------------------------------------------- microscope tiles

function scope(el, data) {
  const label = (f) => `${f.condition === 'square_only' ? 'Square only' : f.condition === 'hidden_circle' ? 'Hidden circle' : 'Hidden triangle'} · seed ${f.seed}`;
  const key = (b, s) => `${b}_t${String(s).padStart(2, '0')}`;
  el.innerHTML = `
    <div class="picker">${data.free.map((f) => `
      <button type="button" data-id="${f.id}" aria-pressed="false"><img src="img/free/${f.id}.webp" alt="">${label(f)}</button>`).join('')}
    </div>
    <div class="fig-body">
      <div class="final"><img width="512" height="512" alt=""><code class="prompt"></code></div>
      <div class="pca">
        <span></span>${data.free_steps.map((s, j) => `<span class="h">${j ? s : 'step ' + s}</span>`).join('')}
        ${data.blocks.map((b) => `<span>${b}</span>` + data.free_steps.map((s) => `<img data-key="${key(b, s)}" width="32" height="32" alt="${b}, step ${s}">`).join('')).join('')}
      </div>
    </div>`;
  function show(id) {
    const f = data.free.find((x) => x.id === id);
    el.querySelectorAll('.picker button').forEach((b) => b.setAttribute('aria-pressed', b.dataset.id === id));
    const img = el.querySelector('.final img');
    img.src = `img/free/${id}.webp`;
    img.alt = `What FLUX drew for: ${f.prompt}`;
    el.querySelector('.final code').textContent = f.prompt;
    el.querySelectorAll('.pca img').forEach((t) => { t.src = `img/pca/${id}/${t.dataset.key}.png`; });
  }
  el.querySelector('.picker').addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (b) show(b.dataset.id);
  });
  show('hidden_circle_00001');
}

// ---------------------------------------------------------------- probe heatmaps

function probes(el, data) {
  const picks = el.dataset.probes.split(' ');
  let metric = 'gap';
  let cur = [2, 1];   // d18, step 3
  el.innerHTML = `
    <div class="fig-bar">
      <div class="toggle" role="group" aria-label="Measure">
        <button type="button" data-m="gap" aria-pressed="true">Accuracy gap</button><button type="button" data-m="ratio" aria-pressed="false">Concentration</button>
      </div>
    </div>
    <div class="fig-body">${picks.map((_, k) => `
      <div class="heat" data-k="${k}">
        <select aria-label="Comparison">${Object.entries(COMPARISONS).map(([c, [t]]) => `<option value="${c}">${t}</option>`).join('')}</select>
        <p class="ab"></p>
        <div class="cells"></div>
      </div>`).join('')}
      <div class="readout" aria-live="polite"></div>
    </div>
    <div class="scale"><div class="bar" style="background:linear-gradient(to right in oklab,var(--neg),var(--mid),var(--pos))"></div><div class="ticks"></div><div class="what"></div></div>`;
  const heats = [...el.querySelectorAll('.heat')];
  heats.forEach((h, k) => { h.querySelector('select').value = picks[k]; });

  function value(c) {
    if (metric === 'gap') return [c[0] - c[1], (c[0] - c[1]) / GAP_LIMIT];
    return c[4] == null ? [null, 0] : [c[4], Math.log(c[4]) / RATIO_LIMIT];
  }

  function render() {
    el.querySelectorAll('.toggle button').forEach((b) => b.setAttribute('aria-pressed', b.dataset.m === metric));
    heats.forEach((h, k) => {
      const comp = picks[k], d = data.probes[comp];
      h.querySelector('.ab').textContent = COMPARISONS[comp][1];
      h.querySelector('.cells').innerHTML =
        '<span></span>' + data.probe_steps.map((s) => `<span class="h">${s}</span>`).join('') +
        data.blocks.map((blk, i) => `<span>${blk}</span>` + d.cells[i].map((c, j) => {
          const [v, t] = value(c);
          const on = cur[0] === i && cur[1] === j;
          return v == null
            ? `<button type="button" class="na" data-i="${i}" data-j="${j}" aria-pressed="${on}" aria-label="${blk}, step ${data.probe_steps[j]}: too close to chance"></button>`
            : `<button type="button" data-i="${i}" data-j="${j}" aria-pressed="${on}" style="background:${diverging(t)}" aria-label="${blk}, step ${data.probe_steps[j]}"></button>`;
        }).join('')).join('') +
        '<span class="axis">denoising step</span>';
    });
    el.querySelector('.ticks').innerHTML = metric === 'gap'
      ? `<span>${signed(-GAP_LIMIT, 2)}</span><span>0</span><span>${signed(GAP_LIMIT, 2)}</span>`
      : '<span>\u00f73</span><span>1\u00d7</span><span>3\u00d7</span>';
    el.querySelector('.what').textContent = metric === 'gap'
      ? 'probe accuracy in the first region minus the second'
      : 'signal strength (d\u2032) in the first region divided by the second; hatched: too close to chance';
    readout();
  }

  function readout() {
    const [i, j] = cur;
    el.querySelector('.readout').innerHTML = `<b>Block ${data.blocks[i]}, step ${data.probe_steps[j]}</b>` + picks.map((comp) => {
      const c = data.probes[comp].cells[i][j], [ra, rb] = data.probes[comp].regions.map((r) => REGION_NAMES[r]);
      const ratio = c[4] == null ? 'too close to chance for a ratio' : `concentration ${c[4].toFixed(2)}\u00d7`;
      return `<br>${COMPARISONS[comp][0]}: ${ra} ${pct(c[0])}, ${rb} ${pct(c[1])}, gap ${signed(100 * (c[0] - c[1]))} points, ${ratio}. Shuffled labels ${pct(c[2])} and ${pct(c[3])}.`;
    }).join('');
  }

  function pick(e) {
    const b = e.target.closest('.cells button');
    if (!b) return;
    cur = [+b.dataset.i, +b.dataset.j];
    el.querySelectorAll('.cells button').forEach((x) => x.setAttribute('aria-pressed', +x.dataset.i === cur[0] && +x.dataset.j === cur[1]));
    readout();
  }
  el.addEventListener('pointerover', pick);
  el.addEventListener('focusin', pick);
  el.addEventListener('click', (e) => {
    pick(e);
    const m = e.target.closest('.toggle button');
    if (m) { metric = m.dataset.m; render(); }
  });
  heats.forEach((h, k) => h.querySelector('select').addEventListener('change', (e) => { picks[k] = e.target.value; render(); }));
  render();
}

// ---------------------------------------------------------------- start

fetch('data.json')
  .then((r) => r.json())
  .then((data) => {
    document.querySelectorAll('[data-seeds]').forEach((el) => seeds(el, data));
    document.querySelectorAll('[data-scope]').forEach((el) => scope(el, data));
    document.querySelectorAll('[data-probes]').forEach((el) => probes(el, data));
  })
  .catch((err) => {
    document.querySelectorAll('[data-seeds],[data-scope],[data-probes]').forEach((el) => {
      el.innerHTML = '<p class="fig-body small">This figure needs data.json, which did not load. Serve the folder over HTTP (npm run dev) rather than opening the file directly.</p>';
    });
    console.error(err);
  });
