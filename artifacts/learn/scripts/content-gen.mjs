// =============================================================================
// content-gen.mjs -- turn the chess-trainer source into website data
// =============================================================================
//
// This is the "build from source" step for the learning site. It reads two
// kinds of files straight out of ../../chess-trainer and renders them into a
// single generated TypeScript module (src/generated/content.ts) that the React
// app imports:
//
//   1. The walkthrough  -- docs/*.md chapters, rendered to HTML in reading order.
//   2. The annotated source -- the comment-first Python modules, split into
//      Pycco-style (prose | code) segments with syntax highlighting.
//
// Because everything is derived from the source files here, re-running the build
// (or just saving a file in dev) picks up edits automatically. Nothing is
// hand-copied.

import { fileURLToPath } from 'node:url';
import { dirname, resolve, join, basename } from 'node:path';
import { execSync } from 'node:child_process';
import { readFileSync, readdirSync, writeFileSync, mkdirSync } from 'node:fs';

import { marked, Renderer } from 'marked';
import hljs from 'highlight.js';

const __dirname = dirname(fileURLToPath(import.meta.url));

// artifacts/learn/scripts -> workspace root -> chess-trainer
const ARTIFACT_ROOT = resolve(__dirname, '..');
const TRAINER_ROOT = resolve(__dirname, '..', '..', '..', 'chess-trainer');
const DOCS_DIR = join(TRAINER_ROOT, 'docs');
const PKG_DIR = join(TRAINER_ROOT, 'chess_trainer');
const OUT_FILE = join(ARTIFACT_ROOT, 'src', 'generated', 'content.ts');

// ---------------------------------------------------------------------------
// Small utilities
// ---------------------------------------------------------------------------

function slugify(text) {
  return text
    .toLowerCase()
    .replace(/[^\w\s-]/g, '')
    .trim()
    .replace(/\s+/g, '-');
}

// Rewrite links found inside rendered markdown so that in-site references
// become single-page-app navigations. We tag them with `data-spa` and the
// click handler in the React app intercepts them. External links open in a new
// tab; anything else is left alone.
function rewriteLinks(html) {
  return html.replace(/<a\s+href="([^"]+)"/g, (match, href) => {
    // Chapter -> chapter: "03-sft.md", "appendix-a-chain-of-thought.md", or with "#section"
    const chapter = href.match(/^(\d{2}-[a-z0-9-]+|appendix-[a-z]-[a-z0-9-]+)\.md(#.*)?$/i);
    if (chapter) {
      return `<a data-spa="/walkthrough/${chapter[1]}" href="/walkthrough/${chapter[1]}"`;
    }
    // Reference to a trainer module, optionally to a specific symbol:
    // ".../chess_trainer/tinker_io.py" or ".../chess_trainer/chess_core.py#parse_model_move"
    const mod = href.match(/chess_trainer\/([a-z0-9_]+)\.py(#[a-z0-9_]+)?$/i);
    if (mod) {
      const target = `/code/${mod[1]}${mod[2] ?? ''}`;
      return `<a data-spa="${target}" href="${target}"`;
    }
    // Named in-app pages outside the walkthrough (e.g. "(/benchmarks)").
    const page = href.match(/^\/(benchmarks)$/);
    if (page) {
      return `<a data-spa="/${page[1]}" href="/${page[1]}"`;
    }
    // External link -> open in a new tab.
    if (/^https?:\/\//i.test(href)) {
      return `${match.replace('<a ', '<a target="_blank" rel="noopener noreferrer" ')}`;
    }
    return match;
  });
}

// A marked renderer that gives headings stable ids (for anchor links and the
// per-chapter "on this page" rail) and hands code fences to highlight.js.
function makeRenderer(collectHeading) {
  const renderer = new Renderer();
  renderer.heading = ({ tokens, depth }) => {
    const text = tokens.map((t) => t.text ?? '').join('');
    const id = slugify(text);
    if (collectHeading && depth === 2) collectHeading({ id, text });
    return `<h${depth} id="${id}">${text}</h${depth}>\n`;
  };
  renderer.code = ({ text, lang }) => {
    const language = (lang || '').trim();
    let out;
    if (language && hljs.getLanguage(language)) {
      out = hljs.highlight(text, { language }).value;
    } else {
      out = escapeHtml(text);
    }
    return `<pre class="code-block"><code class="hljs language-${language}">${out}</code></pre>\n`;
  };
  return renderer;
}

function escapeHtml(text) {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

function renderMarkdown(md, collectHeading) {
  const html = marked.parse(md, {
    renderer: makeRenderer(collectHeading),
    gfm: true,
    breaks: false,
  });
  return rewriteLinks(html);
}

// ---------------------------------------------------------------------------
// Reading order + descriptions come straight from chess_trainer/__init__.py.
// The numbered list there is the canonical table of contents for the modules.
// ---------------------------------------------------------------------------

function parseReadingOrder() {
  const src = readFileSync(join(PKG_DIR, '__init__.py'), 'utf8');
  const order = [];
  // Match items like: `1. ``config`` -- one place ...` with descriptions that
  // may wrap across the following indented lines until the next numbered item.
  const lines = src.split('\n');
  let current = null;
  for (const line of lines) {
    const start = line.match(/^\s*\d+\.\s*``([a-z0-9_]+)``\s*--?\s*(.*)$/i);
    if (start) {
      if (current) order.push(current);
      current = { slug: start[1], desc: start[2].trim() };
    } else if (current) {
      const cont = line.match(/^\s{3,}(\S.*)$/);
      if (cont && !/^-+$/.test(cont[1])) {
        current.desc += ' ' + cont[1].trim();
      } else if (line.trim() === '') {
        // blank line ends the current description block
        if (current.desc) {
          order.push(current);
          current = null;
        }
      }
    }
  }
  if (current) order.push(current);
  return order;
}

// ---------------------------------------------------------------------------
// Python -> Pycco-style segments.
//
// A module opens with a big triple-quoted docstring (the "why"); we pull that
// out as an intro block. The rest is split into segments: a run of leading `#`
// comments becomes the left (prose) column and the code that follows becomes
// the right column, exactly like Docco/Pycco.
// ---------------------------------------------------------------------------

function splitModuleDocstring(source) {
  const lines = source.split('\n');
  let i = 0;
  while (i < lines.length && lines[i].trim() === '') i++;
  const opener = lines[i]?.match(/^(\s*)("""|''')(.*)$/);
  if (!opener) return { intro: '', rest: source };
  const quote = opener[2];
  const docLines = [];
  // Docstring may open and close on the same line.
  if (opener[3].includes(quote)) {
    docLines.push(opener[3].slice(0, opener[3].indexOf(quote)));
    return { intro: docLines.join('\n'), rest: lines.slice(i + 1).join('\n') };
  }
  let j = i + 1;
  for (; j < lines.length; j++) {
    if (lines[j].includes(quote)) break;
    docLines.push(lines[j]);
  }
  const rest = lines.slice(j + 1).join('\n');
  return { intro: docLines.join('\n'), rest };
}

// Convert the module's opening docstring (RST-ish: a title line, an underline,
// prose with bullets) into HTML. We drop the title line + its underline because
// the page already shows the module title, then render the remainder as
// markdown so lists and inline code work.
function renderIntro(intro) {
  const lines = intro.split('\n');
  // trim leading blanks
  while (lines.length && lines[0].trim() === '') lines.shift();
  let titleLine = lines.shift() ?? '';
  // Drop a setext-style underline (==== or ----) right under the title.
  if (lines.length && /^[=\-]{3,}\s*$/.test(lines[0])) lines.shift();
  const body = lines.join('\n');
  return {
    titleLine: titleLine.trim(),
    html: renderMarkdown(body),
  };
}

function isCommentLine(line) {
  return /^\s*#/.test(line);
}

function stripComment(line) {
  // Remove leading whitespace, the '#', and one optional following space.
  return line.replace(/^\s*#\s?/, '');
}

function highlightPython(code) {
  // Trim surrounding blank lines but keep internal structure.
  const trimmed = code.replace(/^\n+/, '').replace(/\n+$/, '');
  if (trimmed === '') return '';
  return hljs.highlight(trimmed, { language: 'python' }).value;
}

function segmentModule(rest) {
  const lines = rest.split('\n');
  const segments = [];
  let docsBuf = [];
  let codeBuf = [];
  let hasCode = false;

  const flush = () => {
    const docsText = docsBuf.join('\n').trim();
    const codeText = codeBuf.join('\n');
    const docsHtml = docsText ? renderMarkdown(docsText) : '';
    const codeHtml = highlightPython(codeText);
    if (docsHtml || codeHtml) {
      // Anchor the segment to the first top-level symbol it defines, so prose can
      // deep-link to a specific function/class (e.g. `chess_core.py#parse_model_move`).
      let anchor;
      for (const line of codeText.split('\n')) {
        const m = line.match(/^\s*(?:async\s+def|def|class)\s+([A-Za-z_]\w*)/);
        if (m) {
          anchor = m[1];
          break;
        }
      }
      segments.push(anchor ? { docsHtml, codeHtml, anchor } : { docsHtml, codeHtml });
    }
    docsBuf = [];
    codeBuf = [];
    hasCode = false;
  };

  for (const line of lines) {
    if (isCommentLine(line)) {
      if (hasCode) flush();
      docsBuf.push(stripComment(line));
    } else if (line.trim() === '') {
      // Blank lines only matter once we're inside a code block; a blank between
      // a comment block and its code is dropped so segments stay tight.
      if (hasCode) codeBuf.push(line);
    } else {
      // Start a fresh segment at each top-level def/class (or its decorator) so
      // every symbol becomes its own anchor target -- otherwise back-to-back
      // functions with no `#` comment between them share one segment and only the
      // first is linkable. Stacked decorators stay attached to their symbol.
      const startsSymbol = /^(?:async\s+def\s|def\s|class\s|@\w)/.test(line);
      const lastLine = codeBuf.length ? codeBuf[codeBuf.length - 1].trim() : '';
      const prevIsDecorator = lastLine.startsWith('@');
      if (startsSymbol && hasCode && !prevIsDecorator) flush();
      codeBuf.push(line);
      hasCode = true;
    }
  }
  flush();
  return segments;
}

// ---------------------------------------------------------------------------
// Elo scoreboard.
//
// The Elo ladder (chess_trainer/elo_ladder.py) writes each rated checkpoint's
// literature-comparable rating into the checkpoint registry as the
// `elo_ladder` metrics key. Here we pull every rated checkpoint out of
// chess-trainer/artifacts/checkpoints.json and render a small chart + table
// that a chapter can embed via the `<!-- elo:scoreboard -->` marker, so the
// walkthrough's long-run scoreboard regenerates automatically whenever a new
// ladder run lands.
// ---------------------------------------------------------------------------

const ELO_MARKER = '<!-- elo:scoreboard -->';
const SCALING_MARKER = '<!-- scaling:law -->';

// ---------------------------------------------------------------------------
// SFT scaling law.
//
// scripts/sft_scaling_law.py fits saturating curves to every comparable
// pure-scale SFT checkpoint in the registry and writes the fit (points,
// fitted parameters, bootstrap band, 100M extrapolation) into
// docs/research/sft_scaling_law.json. Here we render that JSON as an inline
// theme-following SVG + summary table that Chapter 5 embeds via the
// `<!-- scaling:law -->` marker, so the chart regenerates whenever the fit
// is re-run after new benchmarks land.
// ---------------------------------------------------------------------------

function loadScalingLaw() {
  try {
    const raw = readFileSync(
      join(TRAINER_ROOT, 'docs', 'research', 'sft_scaling_law.json'),
      'utf8'
    );
    return JSON.parse(raw);
  } catch {
    return null;
  }
}

function renderScalingLawHtml(law) {
  if (!law) {
    return `<p><em>No fitted scaling law yet — run <code>python chess-trainer/scripts/sft_scaling_law.py</code> and rebuild.</em></p>`;
  }
  const W = 640;
  const H = 300;
  const PAD = { top: 18, right: 16, bottom: 40, left: 48 };
  const T0 = 4.6; // log10 rows axis: ~40k .. 200M
  const T1 = 8.3;
  const X = (rows) =>
    PAD.left + ((Math.log10(rows) - T0) / (T1 - T0)) * (W - PAD.left - PAD.right);
  const Y = (v) => PAD.top + (1 - v) * (H - PAD.top - PAD.bottom);
  const logistic = (t, f) => f.L / (1 + Math.exp(-(t - f.m) / f.s));

  let out = '';
  // grid + axis labels
  for (const v of [0, 0.2, 0.4, 0.6, 0.8, 1.0]) {
    out += `<line x1="${PAD.left}" y1="${Y(v).toFixed(1)}" x2="${W - PAD.right}" y2="${Y(v).toFixed(1)}" stroke="currentColor" stroke-opacity="0.12"/>`;
    out += `<text x="${PAD.left - 8}" y="${(Y(v) + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="currentColor" fill-opacity="0.55">${Math.round(v * 100)}%</text>`;
  }
  for (const [rows, lab] of [[1e5, '100k'], [1e6, '1M'], [1e7, '10M'], [1e8, '100M']]) {
    out += `<line x1="${X(rows).toFixed(1)}" y1="${PAD.top}" x2="${X(rows).toFixed(1)}" y2="${H - PAD.bottom}" stroke="currentColor" stroke-opacity="0.08"/>`;
    out += `<text x="${X(rows).toFixed(1)}" y="${H - PAD.bottom + 16}" text-anchor="middle" font-size="11" fill="currentColor" fill-opacity="0.55">${lab}</text>`;
  }
  out += `<text x="${W / 2}" y="${H - 6}" text-anchor="middle" font-size="11" fill="currentColor" fill-opacity="0.55">training rows (log scale)</text>`;
  // extrapolation divider at the last fitted point (30.2M)
  const lastRows = Math.max(...law.fits.sampled_completion.points.map((p) => p.rows));
  out += `<line x1="${X(lastRows).toFixed(1)}" y1="${PAD.top}" x2="${X(lastRows).toFixed(1)}" y2="${H - PAD.bottom}" stroke="currentColor" stroke-opacity="0.4" stroke-dasharray="5 4"/>`;
  out += `<text x="${(X(lastRows) + 4).toFixed(1)}" y="${PAD.top + 12}" font-size="10" fill="currentColor" fill-opacity="0.55">extrapolation →</text>`;

  const seriesDefs = [
    { key: 'sampled_completion', color: 'hsl(var(--primary))', name: 'shipped vote (fitted)' },
    { key: 'greedy_completion', color: 'hsl(var(--muted-foreground))', name: 'greedy (fitted)' },
  ];
  for (const s of seriesDefs) {
    const f = law.fits[s.key];
    if (!f?.fitted) continue;
    // bootstrap band
    const band = f.band;
    if (band) {
      const pts = band.grid_log10_rows
        .map((t, i) => ({ t, lo: band.lo[i], hi: band.hi[i] }))
        .filter((p) => p.t >= T0 && p.t <= T1);
      const d =
        'M' +
        pts.map((p) => `${X(10 ** p.t).toFixed(1)},${Y(Math.min(p.hi, 1)).toFixed(1)}`).join(' L') +
        ' L' +
        pts
          .slice()
          .reverse()
          .map((p) => `${X(10 ** p.t).toFixed(1)},${Y(Math.min(p.lo, 1)).toFixed(1)}`)
          .join(' L') +
        ' Z';
      out += `<path d="${d}" fill="${s.color}" fill-opacity="0.10"/>`;
    }
    // fitted curve
    const N = 120;
    const d = Array.from({ length: N + 1 }, (_, i) => {
      const t = T0 + (i * (T1 - T0)) / N;
      return `${i === 0 ? 'M' : 'L'}${X(10 ** t).toFixed(1)},${Y(Math.min(logistic(t, f.saturating), 1)).toFixed(1)}`;
    }).join(' ');
    out += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2" stroke-opacity="0.8"/>`;
    // fitted points
    for (const p of f.points) {
      out += `<circle cx="${X(p.rows).toFixed(1)}" cy="${Y(p.value).toFixed(1)}" r="4.5" fill="${s.color}"/>`;
    }
  }
  // best-of-trajectory annotations (hollow) + mix vintages (diamonds)
  for (const p of law.best_trajectory_points ?? []) {
    if (p.greedy_completion == null) continue;
    out += `<circle cx="${X(p.rows).toFixed(1)}" cy="${Y(p.greedy_completion).toFixed(1)}" r="4.5" fill="none" stroke="hsl(var(--muted-foreground))" stroke-width="2" stroke-dasharray="2 2"/>`;
  }
  for (const p of law.mix_points ?? []) {
    for (const v of [p.greedy_completion, p.sampled_completion]) {
      if (v == null) continue;
      const cx = X(p.rows);
      const cy = Y(v);
      out += `<path d="M${cx.toFixed(1)},${(cy - 5.5).toFixed(1)} L${(cx + 5.5).toFixed(1)},${cy.toFixed(1)} L${cx.toFixed(1)},${(cy + 5.5).toFixed(1)} L${(cx - 5.5).toFixed(1)},${cy.toFixed(1)} Z" fill="hsl(var(--chart-4, var(--primary)))" fill-opacity="0.9"/>`;
    }
  }
  // legend
  const legend = [
    ...seriesDefs.map((s) => ({ name: s.name, color: s.color, shape: 'dot' })),
    { name: 'best-of-trajectory (not fitted)', color: 'hsl(var(--muted-foreground))', shape: 'hollow' },
    { name: 'mix vintages (off-curve)', color: 'hsl(var(--chart-4, var(--primary)))', shape: 'diamond' },
  ];
  legend.forEach((l, i) => {
    const lx = PAD.left + 10;
    const ly = PAD.top + 10 + i * 15;
    if (l.shape === 'diamond') {
      out += `<path d="M${lx},${ly - 4} L${lx + 4},${ly} L${lx},${ly + 4} L${lx - 4},${ly} Z" fill="${l.color}"/>`;
    } else {
      out += `<circle cx="${lx}" cy="${ly}" r="4" fill="${l.shape === 'hollow' ? 'none' : l.color}" ${l.shape === 'hollow' ? `stroke="${l.color}" stroke-width="2" stroke-dasharray="2 2"` : ''}/>`;
    }
    out += `<text x="${lx + 10}" y="${ly + 4}" font-size="11" fill="currentColor" fill-opacity="0.7">${escapeHtml(l.name)}</text>`;
  });

  const chart =
    `<figure class="elo-chart" style="margin:1.5rem 0 0.5rem">` +
    `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Completion rate versus training rows with fitted saturating curves, 95% bootstrap bands, and off-curve mixed-format vintages" style="width:100%;height:auto;display:block">${out}</svg>` +
    `<figcaption style="font-size:0.8rem;opacity:0.65;margin-top:0.25rem">Completion rate vs training rows (log scale). Dots are final-epoch checkpoints (fitted); shaded regions are 95% bootstrap bands; the dashed vertical line marks the last measured scale — everything right of it is extrapolation. Hollow circles are best-of-trajectory checkpoints (excluded from the fit); diamonds are the mixed-format vintages, which sit above the pure-scale curve.</figcaption>` +
    `</figure>`;

  // summary table of the two fits + 100M extrapolation
  const fmtP = (x) => (x == null ? '—' : `${(100 * x).toFixed(0)}%`);
  const rows = seriesDefs
    .map((s) => {
      const f = law.fits[s.key];
      if (!f?.fitted) return '';
      const e = f.extrapolation_100m;
      return (
        `<tr><td>${escapeHtml(s.name.replace(' (fitted)', ''))}</td>` +
        `<td>${fmtP(f.saturating.L)}</td>` +
        `<td>${f.saturating.r2.toFixed(2)}</td>` +
        `<td><strong>${fmtP(e.value)}</strong> (${fmtP(e.ci95.lo)}–${fmtP(e.ci95.hi)})</td>` +
        `<td>${e.delta_vs_30m_curve >= 0 ? '+' : ''}${(100 * e.delta_vs_30m_curve).toFixed(1)} pts</td></tr>`
      );
    })
    .join('');
  const table =
    `<div class="table-wrap" style="overflow-x:auto"><table>` +
    `<thead><tr><th>Metric</th><th>Fitted ceiling</th><th>R²</th><th>@100M (95% CI)</th><th>Gain vs 30M on-curve</th></tr></thead>` +
    `<tbody>${rows}</tbody></table></div>` +
    `<p style="font-size:0.85rem;opacity:0.75">Match score and blunder rate are deliberately <em>not</em> fitted: match score is zero at every scale until 30M (a threshold, not a curve), and blunder rate was only recorded for the mix-family benches. The mixed-format vintages' greedy completion (55–65%) sits <em>above the fitted pure-scale asymptote</em> (~40%) — on this curve, no amount of additional terse data reaches them.</p>`;

  return `<div class="scaling-law">${chart}${table}</div>`;
}

// The calibrated sub-1320 rungs (blunder-mixture Stockfish opponents measured
// against the 1320 level; see elo_ladder.py). Their fitted ratings extend the
// ladder below Stockfish's UCI_Elo floor so sub-1320 checkpoints get an
// on-ladder rating instead of an extrapolated one.
function loadEloCalibration() {
  try {
    const raw = readFileSync(join(TRAINER_ROOT, 'artifacts', 'elo_calibration.json'), 'utf8');
    return JSON.parse(raw).rungs ?? {};
  } catch {
    return {};
  }
}

// A stored ladder rating is stale when it was measured under a play style the
// app no longer ships (mirrors the server's policy_stale flag). The single
// source of truth for "what does the app ship today?" is the Python helper
// the server itself uses (shipped_policy_label_for_stage); ask it once per
// distinct stage instead of re-implementing the label rules here — a JS copy
// already rotted once when the shipped policy changed to always-score.
const shippedLabelCache = new Map();
function shippedLabelForStage(stage) {
  const key = String(stage ?? '');
  if (!shippedLabelCache.has(key)) {
    const out = execSync(
      `python -c "import os; from chess_trainer.elo_ladder import shipped_policy_label_for_stage as f; print(f(os.environ['CKPT_STAGE']))"`,
      {
        cwd: resolve(TRAINER_ROOT, '..'),
        env: { ...process.env, PYTHONPATH: TRAINER_ROOT, CKPT_STAGE: key },
        encoding: 'utf8',
      },
    ).trim();
    shippedLabelCache.set(key, out);
  }
  return shippedLabelCache.get(key);
}

function eloIsStale(stage, policyLabel) {
  if (!policyLabel) return false;
  return policyLabel !== shippedLabelForStage(stage);
}

function loadEloScoreboard() {
  let registry;
  try {
    const raw = readFileSync(join(TRAINER_ROOT, 'artifacts', 'checkpoints.json'), 'utf8');
    registry = JSON.parse(raw).registry;
  } catch {
    return [];
  }
  const rows = [];
  for (const ckpt of registry?.checkpoints ?? []) {
    const ladder = ckpt?.metrics?.elo_ladder;
    const fit = ladder?.elo;
    if (!ladder || !fit) continue;
    // Fallback-fire rate: games-weighted mean across ladder levels, so a level
    // with more games counts proportionally more.
    let games = 0;
    let fireWeighted = 0;
    let honest = 0;
    for (const lvl of ladder.levels ?? []) {
      const g = lvl.games ?? 0;
      games += g;
      fireWeighted += (lvl.fallback_fire_rate ?? 0) * g;
      honest += lvl.honest_completions ?? 0;
    }
    rows.push({
      id: ckpt.id,
      label: ckpt.label ?? ckpt.id,
      created: ckpt.created ?? null,
      isDefault: registry.default === ckpt.id,
      elo: fit.elo ?? null,
      ciLow: fit.ci_low ?? null,
      ciHigh: fit.ci_high ?? null,
      belowFloor: Boolean(fit.below_floor),
      aboveCeiling: Boolean(fit.above_ceiling),
      display: fit.display ?? String(fit.elo ?? '—'),
      staleElo: eloIsStale(ckpt.stage, ladder.policy),
      games,
      fallbackFireRate: games > 0 ? fireWeighted / games : null,
      honestCompletions: honest,
    });
  }
  rows.sort((a, b) => String(a.created ?? '').localeCompare(String(b.created ?? '')));
  // Illustrative anchor: the untrained Qwen3-8B base never completes a game
  // (every ply would be the random-legal fallback), so it never went through
  // the ladder. Pin it at Elo 0 as the "before any training" origin of the
  // curve so readers see how far the trained checkpoints climbed.
  if (rows.length > 0) {
    rows.unshift({
      id: 'qwen3-8b-base',
      label: 'Qwen3-8B base (untrained — never completes a game; shown at 0 for illustration)',
      created: null,
      isDefault: false,
      elo: 0,
      ciLow: null,
      ciHigh: null,
      belowFloor: true,
      aboveCeiling: false,
      display: '0 (illustrative)',
      games: 0,
      fallbackFireRate: null,
      honestCompletions: 0,
      illustrative: true,
    });
  }
  return rows;
}

function fmtDate(iso) {
  if (!iso) return '—';
  const d = new Date(iso);
  return Number.isNaN(d.getTime())
    ? '—'
    : d.toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
}

function fmtPct(x, digits = 1) {
  return x == null ? '—' : `${(100 * x).toFixed(digits)}%`;
}

// A dependency-free inline SVG: one point per rated checkpoint in rating
// order over time, with its 95% CI drawn as a vertical whisker and the
// Stockfish calibration floor (1320) as a dashed reference line. Colors come
// from the site's CSS variables so the chart follows the theme.
function renderEloChart(rows, calibration = {}) {
  const pts = rows.filter((r) => r.elo != null);
  if (pts.length === 0) return '';
  const FLOOR = 1320;
  // The extended ladder's own floor: the weakest calibrated sub-1320 rung.
  const rungElos = Object.values(calibration).map((r) => r.elo).filter((e) => e != null);
  const LADDER_FLOOR = rungElos.length ? Math.min(...rungElos) : null;
  const W = 640;
  const H = 260;
  const PAD = { top: 18, right: 16, bottom: 34, left: 48 };
  const lows = pts.map((r) => r.ciLow ?? r.elo);
  const highs = pts.map((r) => r.ciHigh ?? r.elo);
  let yMin = Math.min(...lows, FLOOR);
  let yMax = Math.max(...highs, FLOOR);
  const span = Math.max(yMax - yMin, 100);
  yMin = Math.floor((yMin - 0.08 * span) / 50) * 50;
  yMax = Math.ceil((yMax + 0.08 * span) / 50) * 50;
  const x = (i) =>
    pts.length === 1
      ? (PAD.left + W - PAD.right) / 2
      : PAD.left + (i * (W - PAD.left - PAD.right)) / (pts.length - 1);
  const y = (v) => PAD.top + ((yMax - v) * (H - PAD.top - PAD.bottom)) / (yMax - yMin);

  const gridStep = yMax - yMin > 600 ? 200 : 100;
  let grid = '';
  for (let v = Math.ceil(yMin / gridStep) * gridStep; v <= yMax; v += gridStep) {
    grid += `<line x1="${PAD.left}" y1="${y(v).toFixed(1)}" x2="${W - PAD.right}" y2="${y(v).toFixed(1)}" stroke="currentColor" stroke-opacity="0.12"/>`;
    grid += `<text x="${PAD.left - 8}" y="${(y(v) + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="currentColor" fill-opacity="0.55">${v}</text>`;
  }

  const floorY = y(FLOOR).toFixed(1);
  let floor =
    `<line x1="${PAD.left}" y1="${floorY}" x2="${W - PAD.right}" y2="${floorY}" stroke="currentColor" stroke-opacity="0.45" stroke-dasharray="5 4"/>` +
    `<text x="${W - PAD.right}" y="${(Number(floorY) - 6).toFixed(1)}" text-anchor="end" font-size="11" fill="currentColor" fill-opacity="0.6">1320 Stockfish UCI_Elo floor</text>`;
  if (LADDER_FLOOR != null && LADDER_FLOOR >= yMin && LADDER_FLOOR <= yMax) {
    const lfY = y(LADDER_FLOOR).toFixed(1);
    floor +=
      `<line x1="${PAD.left}" y1="${lfY}" x2="${W - PAD.right}" y2="${lfY}" stroke="currentColor" stroke-opacity="0.35" stroke-dasharray="2 3"/>` +
      `<text x="${W - PAD.right}" y="${(Number(lfY) + 13).toFixed(1)}" text-anchor="end" font-size="11" fill="currentColor" fill-opacity="0.55">${Math.round(LADDER_FLOOR)} extended-ladder floor (calibrated rung)</text>`;
  }

  let line = '';
  if (pts.length > 1) {
    const d = pts.map((r, i) => `${i === 0 ? 'M' : 'L'}${x(i).toFixed(1)},${y(r.elo).toFixed(1)}`).join(' ');
    line = `<path d="${d}" fill="none" stroke="hsl(var(--primary))" stroke-width="2" stroke-opacity="0.7"/>`;
  }

  let marks = '';
  pts.forEach((r, i) => {
    const cx = x(i).toFixed(1);
    if (r.ciLow != null && r.ciHigh != null) {
      marks += `<line x1="${cx}" y1="${y(r.ciHigh).toFixed(1)}" x2="${cx}" y2="${y(r.ciLow).toFixed(1)}" stroke="hsl(var(--primary))" stroke-width="2" stroke-opacity="0.35"/>`;
      for (const v of [r.ciLow, r.ciHigh]) {
        marks += `<line x1="${(Number(cx) - 5).toFixed(1)}" y1="${y(v).toFixed(1)}" x2="${(Number(cx) + 5).toFixed(1)}" y2="${y(v).toFixed(1)}" stroke="hsl(var(--primary))" stroke-width="2" stroke-opacity="0.35"/>`;
      }
    }
    if (r.illustrative) {
      // Hollow marker: this point was never laddered, it's an illustrative anchor.
      marks += `<circle cx="${cx}" cy="${y(r.elo).toFixed(1)}" r="4.5" fill="none" stroke="hsl(var(--primary))" stroke-width="2" stroke-dasharray="2 2"/>`;
    } else {
      marks += `<circle cx="${cx}" cy="${y(r.elo).toFixed(1)}" r="4.5" fill="hsl(var(--primary))"/>`;
    }
    const anchor = i === 0 ? 'start' : i === pts.length - 1 ? 'end' : 'middle';
    const xLabel = r.illustrative ? 'base model' : fmtDate(r.created);
    marks += `<text x="${cx}" y="${H - PAD.bottom + 16}" text-anchor="${anchor}" font-size="11" fill="currentColor" fill-opacity="0.55">${escapeHtml(xLabel)}</text>`;
  });

  return (
    `<figure class="elo-chart" style="margin:1.5rem 0 0.5rem">` +
    `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Elo rating of each rated checkpoint over time, with 95% confidence intervals" style="width:100%;height:auto;display:block">` +
    grid +
    floor +
    line +
    marks +
    `</svg>` +
    `<figcaption style="font-size:0.8rem;opacity:0.65;margin-top:0.25rem">Shipped-policy Elo per rated checkpoint (dot), with 95% CI (whiskers). Stockfish's UCI_Elo knob stops at the upper dashed line (1320); the ladder extends below it with calibrated blunder-mixture rungs down to the lower dashed line, so points between the two lines are rated against real opponents, not extrapolated.</figcaption>` +
    `</figure>`
  );
}

function renderEloScoreboardHtml(rows, calibration = {}) {
  if (rows.length === 0) {
    return `<p><em>No checkpoints have an Elo-ladder rating yet — run <code>python -m chess_trainer.elo_ladder</code> against a registry checkpoint and this scoreboard will fill in on the next build.</em></p>`;
  }
  const body = rows
    .map((r) => {
      const label = escapeHtml(r.label) + (r.isDefault ? ' <strong>(shipped default)</strong>' : '');
      const elo = r.elo == null ? '—' : String(Math.round(r.elo));
      const ci = r.ciLow != null && r.ciHigh != null ? `${Math.round(r.ciLow)}–${Math.round(r.ciHigh)}` : '—';
      const flag = r.illustrative
        ? 'illustrative anchor (never laddered)'
        : r.belowFloor
          ? '⚠️ below ladder floor (extrapolated)'
          : r.aboveCeiling
            ? '⚠️ above ceiling'
            : 'on-ladder';
      const staleNote = r.staleElo
        ? ' <em style="opacity:0.7">(older play style)</em>'
        : '';
      return (
        `<tr>` +
        `<td>${label}</td>` +
        `<td>${escapeHtml(fmtDate(r.created))}</td>` +
        `<td><strong>${elo}</strong>${staleNote}</td>` +
        `<td>${ci}</td>` +
        `<td>${flag}</td>` +
        `<td>${fmtPct(r.fallbackFireRate)}</td>` +
        `<td>${r.games}</td>` +
        `</tr>`
      );
    })
    .join('\n');
  const table =
    `<div class="table-wrap" style="overflow-x:auto">` +
    `<table>` +
    `<thead><tr><th>Checkpoint</th><th>Rated</th><th>Elo</th><th>95% CI</th><th>Ladder</th><th>Fallback fired</th><th>Games</th></tr></thead>` +
    `<tbody>${body}</tbody>` +
    `</table>` +
    `</div>`;
  // Explain the extended ladder whenever calibrated sub-1320 rungs exist, so a
  // reader knows which part of the scale rests on measured opponents.
  let rungNote = '';
  const rungs = Object.entries(calibration).sort((a, b) => (b[1].elo ?? 0) - (a[1].elo ?? 0));
  if (rungs.length > 0) {
    const parts = rungs.map(
      ([name, r]) =>
        `<code>${escapeHtml(name)}</code> at <strong>${Math.round(r.elo)}</strong> (95% CI ${Math.round(r.ci_low)}–${Math.round(r.ci_high)}, ${r.games} games vs ${escapeHtml(String(r.anchor))})`
    );
    rungNote =
      `<p style="font-size:0.85rem;opacity:0.75">Stockfish's calibrated <code>UCI_Elo</code> range stops at 1320, so the ladder is extended below it with blunder-mixture rungs — Stockfish (Skill 0, 16 nodes) that plays a random legal move with probability <em>p</em> — whose ratings were <em>measured</em>, not assumed: ${parts.join('; ')}. ` +
      `Ratings between the weakest rung and 1900 are therefore fitted against opponents actually fielded; only rows flagged “below ladder floor” remain model extrapolations.</p>`;
  }
  return `<div class="elo-scoreboard">${renderEloChart(rows, calibration)}${rungNote}${table}</div>`;
}

// ---------------------------------------------------------------------------
// Benchmark table.
//
// The full record of every checkpoint's measured benchmarks, normalised from
// the checkpoint registry (chess-trainer/artifacts/checkpoints.json). Each
// benchmark harness (bench_ckpt / wide_bench / elo_ladder) annotates the
// registry when it runs, so re-running content-gen after a new benchmark lands
// keeps this table current automatically. Rendered at /benchmarks.
// ---------------------------------------------------------------------------

function loadBenchmarks() {
  let registry;
  try {
    const raw = readFileSync(join(TRAINER_ROOT, 'artifacts', 'checkpoints.json'), 'utf8');
    registry = JSON.parse(raw).registry;
  } catch {
    return { defaultId: null, rows: [] };
  }
  const defaultId = registry?.default ?? null;
  const rows = [];
  for (const ckpt of registry?.checkpoints ?? []) {
    const m = ckpt?.metrics ?? {};
    const wb = m.wide_bench ?? null;
    const ladder = m.elo_ladder ?? null;
    const fit = ladder?.elo ?? null;
    // Narrow (gate-size) completion bench: top-level completion fields, or
    // greedy/sampled sub-records on older entries.
    const narrowGreedy = m.greedy ?? (m.completion_rate != null
      ? { completion_rate: m.completion_rate, median_forfeit_ply: m.median_forfeit_ply, games: m.completion_games }
      : null);
    const narrowSampled = m.sampled ?? null;
    // Only include checkpoints that have at least one recorded benchmark.
    if (!wb && !fit && !narrowGreedy && !narrowSampled && m.match_score == null) continue;
    rows.push({
      id: ckpt.id,
      label: ckpt.label ?? ckpt.id,
      stage: ckpt.stage ?? null,
      created: ckpt.created ?? null,
      isDefault: ckpt.id === defaultId,
      archived: Boolean(ckpt.archived),
      archivedReason: ckpt.archived_reason ?? null,
      policyClass: m.policy_class ?? 'raw move-generation',
      elo: fit
        ? {
            elo: fit.elo ?? null,
            ciLow: fit.ci_low ?? null,
            ciHigh: fit.ci_high ?? null,
            belowFloor: Boolean(fit.below_floor),
            aboveCeiling: Boolean(fit.above_ceiling),
            display: fit.display ?? null,
            stale: eloIsStale(ckpt.stage, ladder?.policy),
          }
        : null,
      wideBench: wb
        ? {
            games: wb.games ?? null,
            skill: wb.vs_stockfish_skill ?? null,
            greedy: wb.greedy ?? null,
            sampled: wb.sampled ?? null,
          }
        : null,
      narrow: narrowGreedy || narrowSampled
        ? { greedy: narrowGreedy, sampled: narrowSampled }
        : null,
      matchScore: m.match_score ?? null,
    });
  }
  rows.sort((a, b) => String(a.created ?? '').localeCompare(String(b.created ?? '')));
  return { defaultId, rows };
}

// ---------------------------------------------------------------------------
// Walkthrough chapters.
// ---------------------------------------------------------------------------

function loadChapters() {
  const files = readdirSync(DOCS_DIR)
    .filter((f) => /^\d{2}-.*\.md$/.test(f) || /^appendix-[a-z]-.*\.md$/.test(f))
    .sort();
  return files.map((file, idx) => {
    const slug = file.replace(/\.md$/, '');
    // For appendix files (e.g. appendix-a-chain-of-thought) use the letter as number.
    const number = /^appendix-([a-z])-/.test(slug)
      ? slug.match(/^appendix-([a-z])-/)[1].toUpperCase()
      : slug.slice(0, 2);
    const raw = readFileSync(join(DOCS_DIR, file), 'utf8');
    // The first `# ...` line is the chapter title.
    const titleMatch = raw.match(/^#\s+(.*)$/m);
    const title = titleMatch ? titleMatch[1].trim() : slug;

    // The authoritative list of modules a chapter is "about" is its "> Code:"
    // blockquote near the top. We scan just that block (not the whole body) so
    // an inline mention elsewhere doesn't steal a module's home chapter.
    const moduleSlugs = [];
    const seen = new Set();
    const codeBlock = raw.match(/^>\s*Code:[\s\S]*?(?:\n\n|\n(?=[^>]))/m);
    if (codeBlock) {
      const modRe = /chess_trainer\/([a-z0-9_]+)\.py/gi;
      let m;
      while ((m = modRe.exec(codeBlock[0])) !== null) {
        if (!seen.has(m[1])) {
          seen.add(m[1]);
          moduleSlugs.push(m[1]);
        }
      }
    }

    // Render body without the leading H1 (the layout renders the title itself).
    const body = raw.replace(/^#\s+.*(\r?\n)+/, '');
    const headings = [];
    let html = renderMarkdown(body, (h) => headings.push(h));
    // Embed the live Elo scoreboard wherever a chapter asks for it. The HTML
    // comment marker survives markdown rendering, so we substitute post-render.
    if (html.includes(ELO_MARKER)) {
      html = html.split(ELO_MARKER).join(renderEloScoreboardHtml(loadEloScoreboard(), loadEloCalibration()));
    }
    // Embed the fitted SFT scaling-law chart the same way.
    if (html.includes(SCALING_MARKER)) {
      html = html.split(SCALING_MARKER).join(renderScalingLawHtml(loadScalingLaw()));
    }

    // A short teaser: first paragraph of prose, stripped of markdown noise.
    const firstPara = body
      .split(/\n\s*\n/)
      .map((p) => p.trim())
      .find((p) => p && !p.startsWith('>') && !p.startsWith('#'));
    const blurb = firstPara
      ? firstPara.replace(/[*_`>#\[\]]/g, '').replace(/\s+/g, ' ').trim()
      : '';

    return { slug, number, title, order: idx, html, headings, moduleSlugs, blurb };
  });
}

// ---------------------------------------------------------------------------
// Modules (annotated source).
// ---------------------------------------------------------------------------

function loadModules(readingOrder, chapters) {
  // Build a module -> chapter reverse index from the chapters' references.
  const moduleToChapter = {};
  for (const ch of chapters) {
    for (const slug of ch.moduleSlugs) {
      if (!moduleToChapter[slug]) moduleToChapter[slug] = ch.slug;
    }
  }

  const modules = [];
  readingOrder.forEach((entry, idx) => {
    const filename = `${entry.slug}.py`;
    const full = join(PKG_DIR, filename);
    let source;
    try {
      source = readFileSync(full, 'utf8');
    } catch {
      return; // skip modules that don't exist
    }
    const { intro, rest } = splitModuleDocstring(source);
    const { titleLine, html: introHtml } = renderIntro(intro);
    const segments = segmentModule(rest);
    const lineCount = source.split('\n').length;

    modules.push({
      slug: entry.slug,
      filename,
      path: `chess_trainer/${filename}`,
      title: titleLine || entry.slug,
      blurb: entry.desc,
      introHtml,
      segments,
      chapterSlug: moduleToChapter[entry.slug] ?? null,
      order: idx,
      lineCount,
    });
  });
  return modules;
}

// ---------------------------------------------------------------------------
// Emit the generated TypeScript module.
// ---------------------------------------------------------------------------

export function generate() {
  const readingOrder = parseReadingOrder();
  const chapters = loadChapters();
  const modules = loadModules(readingOrder, chapters);
  const benchmarks = loadBenchmarks();

  const data = {
    chapters,
    modules,
    readingOrder: modules.map((m) => m.slug),
    benchmarks,
    generatedAt: new Date().toISOString(),
  };

  const header = `// AUTO-GENERATED by scripts/content-gen.mjs -- do not edit by hand.
// Regenerated on every dev start and production build from the source files in
// chess-trainer/ (docs/*.md and chess_trainer/*.py). Edit those instead.

export interface Heading { id: string; text: string; }
export interface Chapter {
  slug: string;
  number: string;
  title: string;
  order: number;
  html: string;
  headings: Heading[];
  moduleSlugs: string[];
  blurb: string;
}
export interface Segment { docsHtml: string; codeHtml: string; anchor?: string; }
export interface CodeModule {
  slug: string;
  filename: string;
  path: string;
  title: string;
  blurb: string;
  introHtml: string;
  segments: Segment[];
  chapterSlug: string | null;
  order: number;
  lineCount: number;
}
export interface BenchSide {
  completion_rate?: number | null;
  match_score?: number | null;
  median_forfeit_ply?: number | null;
  avg_game_plies?: number | null;
  games?: number | null;
  n?: number | null;
  temp?: number | null;
  scored_moves?: number | null;
  fallback_move_rate?: number | null;
  [key: string]: unknown;
}
export interface BenchmarkRow {
  id: string;
  label: string;
  stage: string | null;
  created: string | null;
  isDefault: boolean;
  archived: boolean;
  archivedReason: string | null;
  policyClass: string;
  elo: {
    elo: number | null;
    ciLow: number | null;
    ciHigh: number | null;
    belowFloor: boolean;
    aboveCeiling: boolean;
    display: string | null;
    stale: boolean;
  } | null;
  wideBench: {
    games: number | null;
    skill: number | null;
    greedy: BenchSide | null;
    sampled: BenchSide | null;
  } | null;
  narrow: { greedy: BenchSide | null; sampled: BenchSide | null } | null;
  matchScore: number | null;
}
export interface Benchmarks {
  defaultId: string | null;
  rows: BenchmarkRow[];
}
export interface Content {
  chapters: Chapter[];
  modules: CodeModule[];
  readingOrder: string[];
  benchmarks: Benchmarks;
  generatedAt: string;
}

export const content: Content = `;

  mkdirSync(dirname(OUT_FILE), { recursive: true });
  const text = header + JSON.stringify(data, null, 2) + ';\n';

  // Idempotent write. `generatedAt` changes on every run, so writing
  // unconditionally makes this tracked file *permanently* dirty in git the
  // moment a dev server is up -- which silently blocks task merges with
  // DIRTY_WORKTREE. If nothing but the timestamp moved, leave the file alone.
  const stripTimestamp = (s) => s.replace(/^\s*"generatedAt":.*$/m, '');
  let previous = null;
  try {
    previous = readFileSync(OUT_FILE, 'utf8');
  } catch {
    previous = null;
  }
  if (previous !== null && stripTimestamp(previous) === stripTimestamp(text)) {
    return { chapters: chapters.length, modules: modules.length, unchanged: true };
  }
  writeFileSync(OUT_FILE, text, 'utf8');
  return { chapters: chapters.length, modules: modules.length };
}

// Allow running directly: `node scripts/content-gen.mjs`
if (import.meta.url === `file://${process.argv[1]}`) {
  const res = generate();
  console.log(
    `content-gen: wrote ${res.chapters} chapters and ${res.modules} modules -> ${OUT_FILE}`,
  );
}
