# Project page

The write-up at **playstateprojects.com/beyond-the-picture-plane**: a static page served by a
Cloudflare Worker with no script, only assets. The route in `wrangler.jsonc` covers just
`/beyond-the-picture-plane*`, so the rest of playstateprojects.com is untouched.

```
site/
  build.py              writes the generated files below from the research outputs
  wrangler.jsonc        Worker name, route, assets folder
  zaraz-consent.css     cookie consent modal styles: pasted into Cloudflare, not deployed
  public/
    _headers            cache headers for images and fonts
    _redirects          / -> /beyond-the-picture-plane/ (only reached on workers.dev)
    beyond-the-picture-plane/
      index.html        the article                      hand-written
      style.css         after denkstelle's "Amt" style   hand-written
      app.js            the three interactive figures    hand-written
      fonts/            Hanken Grotesk (OFL)             copied once, committed
      data.json         probe results, pinned pictures, prompts   generated
      img/              images and PCA tiles             generated
      microscope/       the Picture Plane Microscope     generated
      og.jpg            1200x630 share image             generated
```

Generated files are committed: they come from `runs/first-light`, which is gitignored.

## Edit, preview, deploy

```bash
cd site
npm install                 # once: installs wrangler
npm run dev                 # http://localhost:8787/beyond-the-picture-plane/
npm run deploy              # wrangler deploy: publishes to the route
```

Text changes go straight into `index.html`. The figures are mounted by data attributes
(`data-seeds`, `data-scope`, `data-probes="left right"`), so another figure is one line of HTML.
Comparison titles and condition labels are at the top of `app.js`.

## When the results change

```bash
.venv/bin/python site/build.py     # from the repo root
```

It reads `results/pin-all-200` (probes, meta), `runs/first-light` (free runs and microscope)
and `social/instagram-occluded-limbs/assets/fal` (model comparison images), and checks every
seed's square against the run's `meta.jsonl`. The numbers quoted in `index.html` are written by
hand, so check them against `data.json` after a rebuild.

## Cookie consent

The consent modal comes from Cloudflare Zaraz, which draws it inside a shadow root, so
`style.css` can't reach it. Its styles live in `zaraz-consent.css`. To change them, edit the
file and paste the whole of it into the Cloudflare dashboard under Tag management > Consent >
Custom CSS. The modal shows on every page of playstateprojects.com, not just this one.
