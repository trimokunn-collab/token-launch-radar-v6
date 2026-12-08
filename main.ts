// Token Launch Radar v6
//
// Ranks the pre-token protocols in the sealed DefiLlama snapshot
// (2026-11-14) by implied value = TVL x fitted multiple x token odds,
// and prices an 8-step farm plan for each one.
//
// What changed in v6 (phase-1 dual nested tests, 2026-12-07):
//   - Odds: family-size counts are taken over all peers at every stage
//     (validation folds included), with penalties retuned for that form
//     (the "famA" deployment form), plus a first-token term: the log
//     count of peers sharing the first token of a protocol's name.
//     Nested: 10-fold Brier 0.1587, walk-forward 0.1679 (famA alone
//     0.1609 / 0.1723; the v5 form 0.1793 / 0.2055). The family-size
//     term is constant across the 198 ranked targets, so its headline
//     gain overstates the target-side gain; the first-token term varies
//     across targets and genuinely reorders them.
//   - Value: unchanged from v5. Fit-set expansion, a Huber size curve,
//     chains and cubic terms all failed the dual nested test; the
//     value model stays at its data limit (95 traded tokens).
//   - Odds+value blend (value weight 0.017) and isotonic calibration
//     were tested and dropped. The board stays value-ordered with the
//     odds printed beside it; no combined score earns its place.
//
// Method, in one paragraph: the value model is a ridge regression of
// log(market cap / TVL) on a quadratic size curve in log TVL, ridge
// category effects and ridge-shrunk 7-day growth, fitted on the 95
// protocols whose token trades with a listing date. The odds model is
// a ridge logistic model over the 442 peer protocols the house rule
// does not set aside: age, size curve, growth, log family size, log
// first-token count, family effects and category effects. Every ridge
// penalty is re-tuned inside each training fold (nested), so the
// printed validation numbers already include the cost of tuning; a
// term joins a model only when BOTH nested held-out tests improve.
// Ranges are conformal order statistics of walk-forward residuals.
// Farm verdicts net the expected drop plus a stated yield on parked
// capital against plan fees and the ticket's capital cost, per hour;
// the page prints the full waterfall for every plan. An 80-refit
// bootstrap prints a P10-P90 rank range per protocol.
//
// The dashboard recomputes the whole board in the browser from the
// coefficients packed into data.js and verifies an FNV-1a checksum
// against board.json on the page. Deterministic: two runs write the
// same bytes. Node 22+, standard library only.

import {
  copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync,
  statSync, writeFileSync,
} from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildDossier as buildDossierLocal } from './lib-dossier.ts';

const here = fileURLToPath(new URL('.', import.meta.url));
const TEXT_MAX_BYTES = 65_536;
const DAY_MS = 86_400_000;

// ---------- small numeric helpers ----------

function makeRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4_294_967_296;
  };
}

function shuffledCopy<T>(arr: T[], rand: () => number): T[] {
  const a = arr.slice();
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    const t = a[i]!; a[i] = a[j]!; a[j] = t;
  }
  return a;
}

function meanOf(xs: number[]): number {
  return xs.reduce((a, b) => a + b, 0) / xs.length;
}

function sdOf(xs: number[]): number {
  const m = meanOf(xs);
  return Math.sqrt(meanOf(xs.map((x) => (x - m) ** 2))) || 1;
}

function medianOf(xs: number[]): number {
  const s = xs.slice().sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m]! : (s[m - 1]! + s[m]!) / 2;
}

function quantileOf(xs: number[], q: number): number {
  const s = xs.slice().sort((a, b) => a - b);
  const pos = q * (s.length - 1);
  const lo = Math.floor(pos), hi = Math.ceil(pos);
  return s[lo]! + (s[hi]! - s[lo]!) * (pos - lo);
}

function clampTo(x: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, x));
}

function sigmoidOf(x: number): number {
  return 1 / (1 + Math.exp(-clampTo(x, -30, 30)));
}

const round4 = (x: number): number => Math.round(x * 1e4) / 1e4;
// Board pricing uses coefficients rounded to 1e-7, and data.js packs
// exactly those rounded values, so the browser recompute is bit-exact
// while the packed numbers stay short.
const round10 = (x: number): number => Math.round(x * 1e7) / 1e7;

// Name -> snapshot slug derivation, mirrored in dashboard/app.js so the
// packed rows can omit the slug (slugFix covers the exceptions).
const slugify = (name: string): string =>
  name.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '');

// Dense linear solve by Gaussian elimination with partial pivoting.
function solveLinear(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]!]);
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r]![col]!) > Math.abs(M[piv]![col]!)) piv = r;
    }
    if (piv !== col) { const t = M[col]!; M[col] = M[piv]!; M[piv] = t; }
    const d = M[col]![col]! || 1e-12;
    for (let r = col + 1; r < n; r++) {
      const f = M[r]![col]! / d;
      if (f === 0) continue;
      for (let c = col; c <= n; c++) M[r]![c]! -= f * M[col]![c]!;
    }
  }
  const x = new Array<number>(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r]![n]!;
    for (let c = r + 1; c < n; c++) s -= M[r]![c]! * x[c]!;
    x[r] = s / (M[r]![r]! || 1e-12);
  }
  return x;
}

function aucOf(p: number[], y: number[]): number {
  const order = p.map((_, i) => i).sort((a, b) => p[a]! - p[b]!);
  const ranks = new Array<number>(p.length).fill(0);
  let i = 0;
  while (i < order.length) {
    let j = i;
    while (j + 1 < order.length && p[order[j + 1]!] === p[order[i]!]) j++;
    const avg = (i + 1 + j + 1) / 2;
    for (let t = i; t <= j; t++) ranks[order[t]!] = avg;
    i = j + 1;
  }
  let n1 = 0, sum1 = 0;
  for (let t = 0; t < y.length; t++) if (y[t] === 1) { n1++; sum1 += ranks[t]!; }
  const n0 = y.length - n1;
  return (sum1 - (n1 * (n1 + 1)) / 2) / (n1 * n0);
}

function brierOf(p: number[], y: number[]): number {
  return meanOf(p.map((v, i) => (v - y[i]!) ** 2));
}

function spearmanOf(a: number[], b: number[]): number {
  const rankOf = (xs: number[]): number[] => {
    const order = xs.map((_, i) => i).sort((x, y) => xs[x]! - xs[y]!);
    const r = new Array<number>(xs.length).fill(0);
    let i = 0;
    while (i < order.length) {
      let j = i;
      while (j + 1 < order.length && xs[order[j + 1]!] === xs[order[i]!]) j++;
      const avg = (i + 1 + j + 1) / 2;
      for (let t = i; t <= j; t++) r[order[t]!] = avg;
      i = j + 1;
    }
    return r;
  };
  const ra = rankOf(a), rb = rankOf(b);
  const ma = meanOf(ra), mb = meanOf(rb);
  let cov = 0, va = 0, vb = 0;
  for (let i = 0; i < a.length; i++) {
    cov += (ra[i]! - ma) * (rb[i]! - mb);
    va += (ra[i]! - ma) ** 2; vb += (rb[i]! - mb) ** 2;
  }
  return cov / Math.sqrt(va * vb);
}

// ---------- snapshot ----------

interface Proto {
  slug: string; name: string; category: string | null; chains: string[];
  tvl_usd: number; change_7d: number | null; mcap_usd: number | null;
  listed_at: string | null; gecko_id: string | null; symbol: string | null;
}

interface Snapshot {
  as_of: string; source: string; floor_usd: number;
  protocols: Proto[]; watchlist: string[];
}

function cliArg(name: string, fallback: string): string {
  const at = process.argv.indexOf(`--${name}`);
  if (at >= 0 && process.argv[at + 1]) return process.argv[at + 1]!;
  const eq = process.argv.find((a) => a.startsWith(`--${name}=`));
  return eq ? eq.slice(name.length + 3) : fallback;
}

const inputArg = cliArg('input', '/input');
const inputFile = inputArg.endsWith('.json') ? inputArg : join(inputArg, 'snapshot.json');
const snap = JSON.parse(readFileSync(inputFile, 'utf8')) as Snapshot;
const outDir = cliArg('output', process.env.MAKEFUN_OUTPUT_DIR ?? '/output');
const ASOF = snap.as_of;
const asofDay = Math.round(Date.parse(`${ASOF}T00:00:00Z`) / DAY_MS);
const watchlistSet = new Set(snap.watchlist);

// The house rule, as the snapshot's watchlist states it: bridges,
// liquid-staking products, exchanges, versioned names and wrapped or
// staked products are set aside; everything else is a peer.
const BRIDGE_CATS = new Set(['Bridge', 'Canonical Bridge']);
const STAKE_CATS = new Set(['Liquid Staking', 'Liquid Restaking', 'Restaked BTC']);
const EXCHANGE_NAMES = ['Binance', 'Coinbase', 'Bybit', 'Kraken', 'Bitget', 'OKX', 'Bitfinex', 'Gemini'];
const VERSION_RE = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;
const WRAPPED_RE = /\b(wrapped|staked|staking)\b/i;

function recordsToken(p: Proto): boolean {
  return p.gecko_id !== null || p.symbol !== null;
}

function houseOutReason(p: Proto): string | null {
  if (p.category !== null && BRIDGE_CATS.has(p.category)) return 'bridge';
  if (p.category !== null && STAKE_CATS.has(p.category)) return 'liquid-staking';
  if (p.category === 'CEX' || EXCHANGE_NAMES.some((e) => p.name.startsWith(e))) return 'exchange';
  if (VERSION_RE.test(p.name)) return 'versioned';
  if (WRAPPED_RE.test(p.name)) return 'wrapped-staked';
  return null;
}

type Lane = 'priced' | 'recorded-nocap' | 'pre-token'
  | 'out-bridge' | 'out-liquid-staking' | 'out-exchange'
  | 'out-versioned' | 'out-wrapped-staked';

function laneOf(p: Proto): Lane {
  if (p.mcap_usd !== null && p.mcap_usd > 0) return 'priced';
  if (recordsToken(p)) return 'recorded-nocap';
  const r = houseOutReason(p);
  return r === null ? 'pre-token' : (`out-${r}` as Lane);
}

function listedDayOf(p: Proto): number | null {
  if (p.listed_at === null) return null;
  return Math.round(Date.parse(`${p.listed_at}T00:00:00Z`) / DAY_MS);
}

function ageYearsOf(p: Proto): number | null {
  const d = listedDayOf(p);
  return d === null ? null : (asofDay - d) / 365.25;
}

function nameKeyOf(p: Proto): string {
  return p.name.replace(VERSION_RE, '').toLowerCase().trim();
}

function familyOf(p: Proto): string {
  if (p.symbol !== null) return `sym:${p.symbol}`;
  return `name:${nameKeyOf(p)}`;
}

function firstTokOf(p: Proto): string {
  const parts = nameKeyOf(p).split(/\s+/).filter((s) => s.length > 0);
  return parts[0] ?? nameKeyOf(p);
}

function growthOf(p: Proto): number {
  return clampTo((p.change_7d ?? 0) / 100, -0.5, 0.5);
}

// Board rows price growth at the packed precision (change_7d at two
// decimals), so the browser recomputes the identical board from data.js.
function packedGrowthOf(p: Proto): number {
  const chg = p.change_7d === null ? 0 : Math.round(p.change_7d * 100) / 100;
  return clampTo(chg / 100, -0.5, 0.5);
}

interface Row {
  p: Proto; lane: Lane; lnT: number; age: number | null;
  growth: number; chains: number; fam: string; cat: string;
  listedDay: number | null;
}

const rows: Row[] = snap.protocols.map((p) => ({
  p, lane: laneOf(p), lnT: Math.log(p.tvl_usd), age: ageYearsOf(p),
  growth: growthOf(p), chains: Math.log(Math.max(1, p.chains.length)),
  fam: familyOf(p), cat: p.category ?? 'Uncategorised',
  listedDay: listedDayOf(p),
}));

const laneCounts = new Map<string, number>();
for (const r of rows) laneCounts.set(r.lane, (laneCounts.get(r.lane) ?? 0) + 1);

const WF_CUTS = [0.5, 0.625, 0.75, 0.875];

// ---------- value model: log(market cap / TVL) on traded tokens ----------
//
// Fit set: protocols whose token trades (market cap above zero) with a
// listing date, sorted by that date, so walk-forward (older-listed
// tokens pricing newer-listed ones) is defined. The shipped design is
// [1, z, z^2, growth/G_SD] plus ridge category effects, z = ln TVL
// centred on the fit set. Candidate extra terms (age, chain count,
// family size, a shuffled-growth control, a Huber refit, and a fit-set
// expansion that always-trains the undated priced rows) are measured
// under the same nested dual test and printed with their numbers; a
// term ships only when BOTH nested tests improve.

interface VFitRow { row: Row; y: number; }

const datedFit: VFitRow[] = rows
  .filter((r) => r.p.mcap_usd !== null && r.p.mcap_usd > 0 && r.age !== null)
  .sort((a, b) => (a.p.listed_at! < b.p.listed_at! ? -1
    : a.p.listed_at! > b.p.listed_at! ? 1 : a.p.slug < b.p.slug ? -1 : 1))
  .map((r) => ({ row: r, y: Math.log(r.p.mcap_usd! / r.p.tvl_usd) }));

const undatedPriced: VFitRow[] = rows
  .filter((r) => r.p.mcap_usd !== null && r.p.mcap_usd > 0 && r.age === null)
  .sort((a, b) => (a.p.slug < b.p.slug ? -1 : 1))
  .map((r) => ({ row: r, y: Math.log(r.p.mcap_usd! / r.p.tvl_usd) }));

const FN = datedFit.length;
const fitMedianAge = medianOf(datedFit.map((f) => f.row.age!));

// Family counts over the whole snapshot (the value model's family-size
// candidate counts every protocol, peers or not).
const allFamCounts = new Map<string, number>();
for (const r of rows) allFamCounts.set(r.fam, (allFamCounts.get(r.fam) ?? 0) + 1);

type VExtra = 'none' | 'age' | 'chains' | 'control' | 'famsize';

interface VPens { lamCat: number; lamG: number; lamEx: number; }

interface VModel {
  beta: number[]; catLevels: string[]; extra: VExtra;
  exMu: number; exSd: number; pens: VPens; center: number; gSd: number;
}

interface VGram { G: number[][]; b: number[]; exMu: number; exSd: number; k: number; }

class ValueEngine {
  fitset: VFitRow[];
  nDated: number;
  center: number;
  gSd: number;
  extra: VExtra;
  huber: boolean;
  control: number[];
  catLevelsAll: string[];
  X0: number[][];
  exRawArr: number[];

  constructor(fitset: VFitRow[], nDated: number, extra: VExtra, huber: boolean) {
    this.fitset = fitset;
    this.nDated = nDated;
    this.extra = extra;
    this.huber = huber;
    this.center = meanOf(fitset.map((f) => f.row.lnT));
    this.gSd = sdOf(fitset.map((f) => f.row.growth));
    const perm = shuffledCopy(fitset.map((_, i) => i), makeRng(20261114));
    this.control = perm.map((j) => fitset[j]!.row.growth);
    // Category columns span the whole fit set; a category absent from
    // a training fold gets a zero column and a zero coefficient under
    // its ridge penalty, exactly as a train-only level set would give.
    this.catLevelsAll = [...new Set(fitset.map((f) => f.row.cat))].sort();
    this.X0 = fitset.map((f) => {
      const z = f.row.lnT - this.center;
      const cols = [1, z, z * z, f.row.growth / this.gSd];
      for (const c of this.catLevelsAll) cols.push(f.row.cat === c ? 1 : 0);
      return cols;
    });
    this.exRawArr = fitset.map((_, i) => this.extraRaw(i));
  }

  extraRaw(i: number): number {
    const r = this.fitset[i]!.row;
    if (this.extra === 'age') return r.age ?? fitMedianAge;
    if (this.extra === 'chains') return r.chains;
    if (this.extra === 'control') return this.control[i]!;
    if (this.extra === 'famsize') return Math.log(allFamCounts.get(r.fam) ?? 1);
    return 0;
  }

  buildRow(i: number, exMu: number, exSd: number): number[] {
    const x0 = this.X0[i]!;
    if (this.extra === 'none') return x0;
    return [x0[0]!, x0[1]!, x0[2]!, x0[3]!,
      (this.exRawArr[i]! - exMu) / exSd, ...x0.slice(4)];
  }

  // Gram matrix X'X and X'y over a training set, built once and
  // reused across penalty candidates (only the diagonal changes).
  gram(train: number[], weights?: number[]): VGram {
    let exMu = 0, exSd = 1;
    if (this.extra !== 'none') {
      const vals = train.map((i) => this.exRawArr[i]!);
      exMu = meanOf(vals); exSd = sdOf(vals);
    }
    const k = this.X0[0]!.length + (this.extra !== 'none' ? 1 : 0);
    const G: number[][] = Array.from({ length: k }, () => new Array<number>(k).fill(0));
    const b = new Array<number>(k).fill(0);
    for (let s = 0; s < train.length; s++) {
      const i = train[s]!;
      const x = this.buildRow(i, exMu, exSd);
      const w = weights ? weights[s]! : 1;
      const y = this.fitset[i]!.y;
      for (let a = 0; a < k; a++) {
        b[a]! += w * x[a]! * y;
        const wa = w * x[a]!;
        for (let c = a; c < k; c++) G[a]![c]! += wa * x[c]!;
      }
    }
    for (let a = 0; a < k; a++) {
      for (let c = a + 1; c < k; c++) G[c]![a] = G[a]![c]!;
    }
    return { G, b, exMu, exSd, k };
  }

  solveFromGram(g: VGram, pens: VPens): number[] {
    const A = g.G.map((row) => row.slice());
    A[3]![3]! += pens.lamG;
    const catStart = this.extra !== 'none' ? 5 : 4;
    if (this.extra !== 'none') A[4]![4]! += pens.lamEx;
    for (let j = catStart; j < g.k; j++) A[j]![j]! += pens.lamCat;
    return solveLinear(A, g.b.slice());
  }

  fit(train: number[], pens: VPens): VModel {
    let g = this.gram(train);
    let beta = this.solveFromGram(g, pens);
    if (this.huber) {
      for (let iter = 0; iter < 8; iter++) {
        const resid = train.map((i) => {
          const x = this.buildRow(i, g.exMu, g.exSd);
          return this.fitset[i]!.y - x.reduce((a, v, j) => a + v * beta[j]!, 0);
        });
        const scale = 1.4826 * medianOf(resid.map((r) => Math.abs(r))) || 1;
        const c = 1.345 * scale;
        const w = resid.map((r) => (Math.abs(r) <= c ? 1 : c / Math.abs(r)));
        g = this.gram(train, w);
        beta = this.solveFromGram(g, pens);
      }
    }
    return {
      beta, catLevels: this.catLevelsAll, extra: this.extra,
      exMu: g.exMu, exSd: g.exSd, pens, center: this.center, gSd: this.gSd,
    };
  }

  predict(m: VModel, i: number): number {
    const x = this.buildRow(i, m.exMu, m.exSd);
    return x.reduce((a, v, j) => a + v * m.beta[j]!, 0);
  }

  wfResid(train: number[], pens: VPens, prefixGrams?: VGram[]): number[] {
    const dated = train.filter((i) => i < this.nDated);
    const und = train.filter((i) => i >= this.nDated);
    const bounds = WF_CUTS.map((f) => Math.floor(dated.length * f)).concat([dated.length]);
    const resid: number[] = [];
    for (let j = 0; j < WF_CUTS.length; j++) {
      const tr = dated.slice(0, bounds[j]).concat(und);
      const te = dated.slice(bounds[j], bounds[j + 1]);
      let m: VModel;
      if (prefixGrams && !this.huber) {
        const g = prefixGrams[j]!;
        m = {
          beta: this.solveFromGram(g, pens), catLevels: this.catLevelsAll,
          extra: this.extra, exMu: g.exMu, exSd: g.exSd, pens,
          center: this.center, gSd: this.gSd,
        };
      } else {
        m = this.fit(tr, pens);
      }
      for (const t of te) resid.push(this.fitset[t]!.y - this.predict(m, t));
    }
    return resid;
  }

  tune(train: number[]): VPens {
    const LAM_CAT = [4, 8, 12, 16, 24, 32, 48, 64, 96, 128];
    const LAM_G = [0.5, 1, 2, 4, 8, 16, 32, 64];
    const LAM_EX = [2, 4, 8, 16, 32, 64, 128, 256];
    const dated = train.filter((i) => i < this.nDated);
    const und = train.filter((i) => i >= this.nDated);
    const bounds = WF_CUTS.map((f) => Math.floor(dated.length * f));
    const prefixGrams = this.huber ? undefined
      : bounds.map((b) => this.gram(dated.slice(0, b).concat(und)));
    const miss = (p: VPens): number => missOf(this.wfResid(train, p, prefixGrams));
    const pick = (grid: number[], apply: (v: number) => VPens): number => {
      let best = grid[0]!; let bestMiss = Infinity;
      for (const v of grid) {
        const mm = miss(apply(v));
        if (mm < bestMiss) { bestMiss = mm; best = v; }
      }
      return best;
    };
    let lamG = 8, lamEx = 64;
    const lamCat = pick(LAM_CAT, (v) => ({ lamCat: v, lamG, lamEx }));
    lamG = pick(LAM_G, (v) => ({ lamCat, lamG: v, lamEx }));
    if (this.extra !== 'none') lamEx = pick(LAM_EX, (v) => ({ lamCat, lamG, lamEx: v }));
    return { lamCat, lamG, lamEx };
  }

  nested(): { loo: number[]; wf: number[]; looDated: number[] } {
    const n = this.fitset.length;
    const dated = Array.from({ length: this.nDated }, (_, i) => i);
    const und = Array.from({ length: n - this.nDated }, (_, i) => this.nDated + i);
    const bounds = WF_CUTS.map((f) => Math.floor(this.nDated * f)).concat([this.nDated]);
    const wf: number[] = [];
    for (let j = 0; j < WF_CUTS.length; j++) {
      const tr = dated.slice(0, bounds[j]).concat(und);
      const te = dated.slice(bounds[j], bounds[j + 1]);
      const m = this.fit(tr, this.tune(tr));
      for (const t of te) wf.push(this.fitset[t]!.y - this.predict(m, t));
    }
    const loo = new Array<number>(n).fill(0);
    for (let i = 0; i < n; i++) {
      const tr = Array.from({ length: n }, (_, j) => j).filter((j) => j !== i);
      const m = this.fit(tr, this.tune(tr));
      loo[i] = this.fitset[i]!.y - this.predict(m, i);
    }
    return { loo, wf, looDated: loo.slice(0, this.nDated) };
  }
}

function missOf(resid: number[]): number {
  return Math.exp(medianOf(resid.map((r) => Math.abs(r))));
}

function within3Of(resid: number[]): number {
  return resid.filter((r) => Math.abs(r) <= Math.log(3)).length / resid.length;
}

interface VTest {
  name: string; loo: number; wf: number; looIn3: number; wfIn3: number;
  kept: boolean; note: string;
}

const vTests: VTest[] = [];
const vEngine = new ValueEngine(datedFit, FN, 'none', false);
let vLooResid: number[] = [];
let vWfResid: number[] = [];
let vPens: VPens = { lamCat: 4, lamG: 4, lamEx: 64 };
let vModel: VModel;

{
  const allIdx = datedFit.map((_, i) => i);
  // Flat baseline: the median multiple of the other traded tokens.
  const flatLoo = allIdx.map((i) => datedFit[i]!.y
    - medianOf(allIdx.filter((j) => j !== i).map((j) => datedFit[j]!.y)));
  const bounds = WF_CUTS.map((f) => Math.floor(FN * f)).concat([FN]);
  const flatWf: number[] = [];
  for (let j = 0; j < WF_CUTS.length; j++) {
    const med = medianOf(allIdx.slice(0, bounds[j]).map((t) => datedFit[t]!.y));
    for (const t of allIdx.slice(bounds[j], bounds[j + 1])) flatWf.push(datedFit[t]!.y - med);
  }
  vTests.push({
    name: 'flat median multiple', loo: missOf(flatLoo), wf: missOf(flatWf),
    looIn3: within3Of(flatLoo), wfIn3: within3Of(flatWf), kept: false,
    note: 'baseline: one multiple for every protocol',
  });

  const base = vEngine.nested();
  vLooResid = base.loo; vWfResid = base.wf;
  const baseLoo = missOf(base.loo), baseWf = missOf(base.wf);
  vTests.push({
    name: 'size curve + category ridge + shrunk growth (shipped)',
    loo: baseLoo, wf: baseWf,
    looIn3: within3Of(base.loo), wfIn3: within3Of(base.wf), kept: true,
    note: 'the shipped value model',
  });

  const trials: { name: string; engine: ValueEngine; datedOnly: boolean; note: string }[] = [
    {
      name: '+ years listed, ridge-shrunk',
      engine: new ValueEngine(datedFit, FN, 'age', false), datedOnly: false,
      note: 'dropped: walk-forward worsens',
    },
    {
      name: '+ chain count (ln), ridge-shrunk',
      engine: new ValueEngine(datedFit, FN, 'chains', false), datedOnly: false,
      note: 'dropped: both tests worsen',
    },
    {
      name: '+ family size, ridge-shrunk',
      engine: new ValueEngine(datedFit, FN, 'famsize', false), datedOnly: false,
      note: 'passes on the fit set but is constant across ranked targets; cannot move the board',
    },
    {
      name: 'Huber size curve (IRLS refit)',
      engine: new ValueEngine(datedFit, FN, 'none', true), datedOnly: false,
      note: 'dropped: walk-forward worsens',
    },
    {
      name: 'fit-set expansion (undated rows always train)',
      engine: new ValueEngine(datedFit.concat(undatedPriced), FN, 'none', false),
      datedOnly: true,
      note: 'dropped: undated rows are a different population; dated walk-forward worsens',
    },
    {
      name: 'control: growth of another row',
      engine: new ValueEngine(datedFit, FN, 'control', false), datedOnly: false,
      note: 'rejected control: a shuffled term must not help',
    },
  ];
  for (const t of trials) {
    const r = t.engine.nested();
    const looResid = t.datedOnly ? r.looDated : r.loo;
    const loo = missOf(looResid), wf = missOf(r.wf);
    const isControl = t.name.startsWith('control');
    const passes = !isControl && loo < baseLoo && wf < baseWf;
    vTests.push({
      name: t.name, loo, wf,
      looIn3: within3Of(looResid), wfIn3: within3Of(r.wf),
      kept: false,
      note: passes && t.name.startsWith('+ family')
        ? t.note
        : passes ? 'passes the dual test on the fit set' : t.note,
    });
  }

  vPens = vEngine.tune(allIdx);
  vModel = vEngine.fit(allIdx, vPens);
}

// Conformal-style bands: order statistics of the pooled nested
// walk-forward residuals with the finite-sample correction (the
// ceil((n+1)q)-th smallest residual), slightly conservative by design.
function conformalQuantile(resid: number[], q: number): number {
  const s = resid.slice().sort((a, b) => a - b);
  const k = clampTo(Math.ceil((s.length + 1) * q), 1, s.length);
  return s[k - 1]!;
}

const bandQ = {
  p10: conformalQuantile(vWfResid, 0.1), p25: conformalQuantile(vWfResid, 0.25),
  p75: conformalQuantile(vWfResid, 0.75), p90: conformalQuantile(vWfResid, 0.9),
};
const bandMult = [bandQ.p10, bandQ.p25, bandQ.p75, bandQ.p90].map((q) => round4(Math.exp(q)));

function coverageOf(resid: number[], lo: number, hi: number): number {
  return resid.filter((r) => r >= lo && r <= hi).length / resid.length;
}

// Stricter sequential check: each later walk-forward fold is banded
// from the folds before it only.
const confCov90 = ((): number => {
  const allIdx = datedFit.map((_, i) => i);
  const bounds = WF_CUTS.map((f) => Math.floor(FN * f)).concat([FN]);
  const folds: number[][] = [];
  for (let j = 0; j < WF_CUTS.length; j++) {
    const tr = allIdx.slice(0, bounds[j]);
    const te = allIdx.slice(bounds[j], bounds[j + 1]);
    const m = vEngine.fit(tr, vEngine.tune(tr));
    folds.push(te.map((t) => datedFit[t]!.y - vEngine.predict(m, t)));
  }
  let hit = 0, tot = 0;
  for (let j = 1; j < folds.length; j++) {
    const prior = folds.slice(0, j).flat();
    const lo = conformalQuantile(prior, 0.1), hi = conformalQuantile(prior, 0.9);
    hit += folds[j]!.filter((r) => r >= lo && r <= hi).length;
    tot += folds[j]!.length;
  }
  return hit / tot;
})();

// Bootstrap standard errors for the shipped value coefficients.
const vBootBetas: number[][] = [];
{
  const rand = makeRng(424242);
  for (let b = 0; b < 120; b++) {
    const idx = Array.from({ length: FN }, () => Math.floor(rand() * FN));
    vBootBetas.push(vEngine.fit(idx, vPens).beta);
  }
}

function vPredictRow(m: VModel, r: Row): number {
  const z = r.lnT - m.center;
  const growth = packedGrowthOf(r.p);
  let eta = m.beta[0]! + m.beta[1]! * z + m.beta[2]! * z * z
    + m.beta[3]! * (growth / m.gSd);
  const ci = m.catLevels.indexOf(r.cat);
  if (ci >= 0) eta += m.beta[4 + ci]!;
  return eta;
}

const vPriceModel: VModel = {
  ...vModel, beta: vModel.beta.map(round10),
  center: round10(vModel.center), gSd: round10(vModel.gSd),
};

function multipleOf(r: Row): number {
  return Math.exp(vPredictRow(vPriceModel, r));
}

const vCatEffects = new Map<string, number>();
vPriceModel.catLevels.forEach((c, j) => vCatEffects.set(c, vPriceModel.beta[4 + j]!));

// ---------- odds model: does the snapshot record a token? ----------
//
// Peers are the protocols the house rule does not set aside (442); the
// label is 1 when the snapshot records a token (gecko_id or symbol).
// Undated peers take the median dated age and always train. The
// shipped design is [1, age, size, size^2, growth, log family size,
// log first-token count] plus ridge family and category effects.
// Family-size counts are global (over all peers) in validation and at
// deployment alike, because the snapshot is complete when the board
// is priced; first-token counts are global for the same reason. The
// family-size term is constant (= log 1) across all 198 ranked
// targets, so it recalibrates rather than reorders them; the
// first-token term varies across targets (counts 1, 2, 3) and does
// reorder them. Both facts print on the page.

const peerRows = rows.filter((r) => houseOutReason(r.p) === null)
  .sort((a, b) => (a.p.slug < b.p.slug ? -1 : 1));
const PN = peerRows.length;
const pLab = peerRows.map((r) => (recordsToken(r.p) ? 1 : 0));
const medAge = medianOf(peerRows.filter((r) => r.age !== null).map((r) => r.age!));
const pAge = peerRows.map((r) => r.age ?? medAge);
const datedPeers = peerRows.map((r, i) => ({ r, i })).filter((x) => x.r.age !== null)
  .sort((a, b) => (a.r.p.listed_at! < b.r.p.listed_at! ? -1
    : a.r.p.listed_at! > b.r.p.listed_at! ? 1 : a.r.p.slug < b.r.p.slug ? -1 : 1))
  .map((x) => x.i);
const undatedPeers = peerRows.map((r, i) => (r.age === null ? i : -1)).filter((i) => i >= 0);
const ALLP = peerRows.map((_, i) => i);
const symNullPeers = peerRows.map((r, i) => (r.p.symbol === null ? i : -1)).filter((i) => i >= 0);

const globalFamCounts = new Map<string, number>();
for (const r of peerRows) globalFamCounts.set(r.fam, (globalFamCounts.get(r.fam) ?? 0) + 1);
const globalFtCounts = new Map<string, number>();
for (const r of peerRows) {
  const t = firstTokOf(r.p);
  globalFtCounts.set(t, (globalFtCounts.get(t) ?? 0) + 1);
}

interface OPens { lamFam: number; lamCat: number; penFs: number; penExtra: number; }

interface OCfg {
  fsScope: 'none' | 'global' | 'train';
  ft: boolean;
  extra: 'none' | 'catrate' | 'chainrate';
}

interface OStats {
  ageMu: number; ageSd: number; center: number; gMu: number; gSd: number;
  fsMu: number; fsSd: number; exMu: number; exSd: number;
}

interface OModel {
  cfg: OCfg; pens: OPens; stats: OStats;
  betaZ: number[]; betaFam: number[]; betaCat: number[];
  famLevels: string[]; catLevels: string[];
  fsCounts: Map<string, number>;
  extraRates: Map<string, number>; extraFallback: number;
}

function primaryChainOf(p: Proto): string {
  return p.chains[0] ?? 'none';
}

function oExtraRaw(m: { cfg: OCfg; extraRates: Map<string, number>; extraFallback: number }, r: Row): number {
  if (m.cfg.ft) return Math.log(globalFtCounts.get(firstTokOf(r.p)) ?? 1);
  if (m.cfg.extra === 'catrate') return m.extraRates.get(r.cat) ?? m.extraFallback;
  if (m.cfg.extra === 'chainrate') return m.extraRates.get(primaryChainOf(r.p)) ?? m.extraFallback;
  return 0;
}

function oZRow(
  cfg: OCfg, st: OStats, fsCounts: Map<string, number>,
  extraRates: Map<string, number>, extraFallback: number,
  lnT: number, ageVal: number, growth: number, fam: string, r: Row,
): number[] {
  const t = lnT - st.center;
  const z = [1, (ageVal - st.ageMu) / st.ageSd, t, t * t, (growth - st.gMu) / st.gSd];
  if (cfg.fsScope !== 'none') {
    z.push((Math.log(Math.max(1, fsCounts.get(fam) ?? 0)) - st.fsMu) / st.fsSd);
  }
  if (cfg.ft || cfg.extra !== 'none') {
    z.push((oExtraRaw({ cfg, extraRates, extraFallback }, r) - st.exMu) / st.exSd);
  }
  return z;
}

// Newton ridge-logistic fit. The family block of the Hessian is
// diagonal, so each Newton step eliminates it exactly (Schur
// complement) and solves the small dense (z + category) system; the
// step is the exact Newton step, not an approximation. The design
// (rows, levels, fold statistics) is built once per training set and
// reused across penalty candidates, and tuning warm-starts each fit
// from the previous candidate's solution on the same fold: the
// penalised problem is strictly convex, so warm and cold starts
// converge to the same optimum, and the fixed candidate order keeps
// every run byte-identical.
interface ODesign {
  Z: number[][]; F: number[]; C: number[];
  kz: number; kf: number; kc: number;
  famLevels: string[]; catLevels: string[]; famCats: number[][];
  stats: OStats; fsCounts: Map<string, number>;
  extraRates: Map<string, number>; extraFallback: number;
  trainMeanY: number;
}

interface OBeta { bz: number[]; bf: number[]; bc: number[]; }

function buildODesign(train: number[], cfg: OCfg): ODesign {
  const pick = (f: (i: number) => number): number[] => train.map(f);
  const fsCounts = cfg.fsScope === 'global'
    ? globalFamCounts
    : (() => {
      const m = new Map<string, number>();
      for (const i of train) m.set(peerRows[i]!.fam, (m.get(peerRows[i]!.fam) ?? 0) + 1);
      return m;
    })();
  const fsRawOf = (i: number): number => Math.log(Math.max(1, fsCounts.get(peerRows[i]!.fam) ?? 0));
  const trainMeanY = meanOf(pick((i) => pLab[i]!));
  const extraRates = new Map<string, number>();
  if (cfg.extra !== 'none') {
    const groups = new Map<string, number[]>();
    for (const i of train) {
      const key = cfg.extra === 'catrate' ? peerRows[i]!.cat : primaryChainOf(peerRows[i]!.p);
      const g = groups.get(key) ?? [];
      g.push(pLab[i]!); groups.set(key, g);
    }
    for (const [key, ys] of groups) {
      extraRates.set(key, (ys.reduce((a, b) => a + b, 0) + 2 * trainMeanY) / (ys.length + 2));
    }
  }
  const exRawOf = (i: number): number => oExtraRaw(
    { cfg, extraRates, extraFallback: trainMeanY }, peerRows[i]!,
  );
  const st: OStats = {
    ageMu: meanOf(pick((i) => pAge[i]!)), ageSd: sdOf(pick((i) => pAge[i]!)),
    center: meanOf(pick((i) => peerRows[i]!.lnT)),
    gMu: meanOf(pick((i) => peerRows[i]!.growth)), gSd: sdOf(pick((i) => peerRows[i]!.growth)),
    fsMu: cfg.fsScope !== 'none' ? meanOf(pick(fsRawOf)) : 0,
    fsSd: cfg.fsScope !== 'none' ? sdOf(pick(fsRawOf)) : 1,
    exMu: (cfg.ft || cfg.extra !== 'none') ? meanOf(pick(exRawOf)) : 0,
    exSd: (cfg.ft || cfg.extra !== 'none') ? sdOf(pick(exRawOf)) : 1,
  };
  const famLevels = [...new Set(train.map((i) => peerRows[i]!.fam))].sort();
  const catLevels = [...new Set(train.map((i) => peerRows[i]!.cat))].sort();
  const famIdx = new Map(famLevels.map((f, j) => [f, j]));
  const catIdx = new Map(catLevels.map((c, j) => [c, j]));
  const Z = train.map((i) => oZRow(
    cfg, st, fsCounts, extraRates, trainMeanY,
    peerRows[i]!.lnT, pAge[i]!, peerRows[i]!.growth, peerRows[i]!.fam, peerRows[i]!,
  ));
  const F = train.map((i) => famIdx.get(peerRows[i]!.fam) ?? -1);
  const C = train.map((i) => catIdx.get(peerRows[i]!.cat) ?? -1);
  const kz = Z[0]!.length, kf = famLevels.length, kc = catLevels.length;
  const famCats: number[][] = Array.from({ length: kf }, () => []);
  {
    const seen = famCats.map(() => new Set<number>());
    for (let s = 0; s < train.length; s++) {
      const f = F[s]!, c = C[s]!;
      if (f >= 0 && c >= 0 && !seen[f]!.has(c)) { seen[f]!.add(c); famCats[f]!.push(c); }
    }
    for (const list of famCats) list.sort((a, b) => a - b);
  }
  return {
    Z, F, C, kz, kf, kc, famLevels, catLevels, famCats,
    stats: st, fsCounts, extraRates, extraFallback: trainMeanY, trainMeanY,
  };
}

function oFitDesign(
  d: ODesign, train: number[], cfg: OCfg, pens: OPens, warm?: OBeta,
): OBeta {
  const { Z, F, C, kz, kf, kc, famCats } = d;
  const penZ = new Array<number>(kz).fill(0);
  if (cfg.fsScope !== 'none') penZ[5] = pens.penFs;
  if (cfg.ft || cfg.extra !== 'none') penZ[kz - 1] = pens.penExtra;
  const base = clampTo(d.trainMeanY, 1e-6, 1 - 1e-6);
  const bz = warm ? warm.bz.slice() : new Array<number>(kz).fill(0);
  if (!warm) bz[0] = Math.log(base / (1 - base));
  const bf = warm ? warm.bf.slice() : new Array<number>(kf).fill(0);
  const bc = warm ? warm.bc.slice() : new Array<number>(kc).fill(0);
  const gz = new Array<number>(kz).fill(0);
  const gf = new Array<number>(kf).fill(0);
  const gc = new Array<number>(kc).fill(0);
  const Hzz: number[][] = Array.from({ length: kz }, () => new Array<number>(kz).fill(0));
  const Hzf: number[][] = Array.from({ length: kz }, () => new Array<number>(kf).fill(0));
  const Hzc: number[][] = Array.from({ length: kz }, () => new Array<number>(kc).fill(0));
  const Hff = new Array<number>(kf).fill(0);
  const Hcc = new Array<number>(kc).fill(0);
  const Hfc: number[][] = Array.from({ length: kf }, () => new Array<number>(kc).fill(0));
  const wz = new Array<number>(kz).fill(0);
  for (let iter = 0; iter < 60; iter++) {
    gz.fill(0); gf.fill(0); gc.fill(0);
    for (const row of Hzz) row.fill(0);
    for (const row of Hzf) row.fill(0);
    for (const row of Hzc) row.fill(0);
    for (const row of Hfc) row.fill(0);
    Hff.fill(pens.lamFam + 1e-9);
    Hcc.fill(pens.lamCat + 1e-9);
    for (let s = 0; s < train.length; s++) {
      const i = train[s]!, z = Z[s]!, f = F[s]!, c = C[s]!;
      let eta = 0;
      for (let a = 0; a < kz; a++) eta += z[a]! * bz[a]!;
      if (f >= 0) eta += bf[f]!;
      if (c >= 0) eta += bc[c]!;
      const p = sigmoidOf(eta);
      const resid = pLab[i]! - p;
      const w = Math.max(p * (1 - p), 1e-9);
      for (let a = 0; a < kz; a++) wz[a] = w * z[a]!;
      for (let a = 0; a < kz; a++) {
        gz[a]! += z[a]! * resid;
        for (let b = 0; b < kz; b++) Hzz[a]![b]! += wz[a]! * z[b]!;
        if (f >= 0) Hzf[a]![f]! += wz[a]!;
        if (c >= 0) Hzc[a]![c]! += wz[a]!;
      }
      if (f >= 0) { gf[f]! += resid; Hff[f]! += w; }
      if (c >= 0) { gc[c]! += resid; Hcc[c]! += w; }
      if (f >= 0 && c >= 0) Hfc[f]![c]! += w;
    }
    for (let a = 0; a < kz; a++) { gz[a]! -= penZ[a]! * bz[a]!; Hzz[a]![a]! += penZ[a]! + 1e-9; }
    for (let f = 0; f < kf; f++) gf[f]! -= pens.lamFam * bf[f]!;
    for (let c = 0; c < kc; c++) gc[c]! -= pens.lamCat * bc[c]!;
    // Eliminate the diagonal family block.
    const Szz = Hzz.map((row) => row.slice());
    const Szc = Hzc.map((row) => row.slice());
    const Scc: number[][] = Array.from({ length: kc }, (_, a) =>
      Array.from({ length: kc }, (_, b) => (a === b ? Hcc[a]! : 0)));
    const rz = gz.slice(); const rc = gc.slice();
    for (let f = 0; f < kf; f++) {
      const inv = 1 / Hff[f]!;
      for (let a = 0; a < kz; a++) {
        rz[a]! -= Hzf[a]![f]! * inv * gf[f]!;
        for (let b = 0; b < kz; b++) Szz[a]![b]! -= Hzf[a]![f]! * inv * Hzf[b]![f]!;
      }
      for (const c of famCats[f]!) {
        rc[c]! -= Hfc[f]![c]! * inv * gf[f]!;
        for (let a = 0; a < kz; a++) Szc[a]![c]! -= Hzf[a]![f]! * inv * Hfc[f]![c]!;
        for (const d of famCats[f]!) Scc[c]![d]! -= Hfc[f]![c]! * inv * Hfc[f]![d]!;
      }
    }
    const k2 = kz + kc;
    const S: number[][] = Array.from({ length: k2 }, () => new Array<number>(k2).fill(0));
    for (let a = 0; a < kz; a++) {
      for (let b = 0; b < kz; b++) S[a]![b] = Szz[a]![b]!;
      for (let c = 0; c < kc; c++) { S[a]![kz + c] = Szc[a]![c]!; S[kz + c]![a] = Szc[a]![c]!; }
    }
    for (let c = 0; c < kc; c++) {
      for (let d = 0; d < kc; d++) S[kz + c]![kz + d] = Scc[c]![d]!;
    }
    const step = solveLinear(S, [...rz, ...rc]);
    let maxStep = 0;
    for (let a = 0; a < kz; a++) { bz[a]! += step[a]!; maxStep = Math.max(maxStep, Math.abs(step[a]!)); }
    for (let c = 0; c < kc; c++) { bc[c]! += step[kz + c]!; maxStep = Math.max(maxStep, Math.abs(step[kz + c]!)); }
    for (let f = 0; f < kf; f++) {
      let back = gf[f]!;
      for (let a = 0; a < kz; a++) back -= Hzf[a]![f]! * step[a]!;
      for (const c of famCats[f]!) back -= Hfc[f]![c]! * step[kz + c]!;
      const df = back / Hff[f]!;
      bf[f]! += df; maxStep = Math.max(maxStep, Math.abs(df));
    }
    if (maxStep < 1e-9) break;
  }
  return { bz, bf, bc };
}

function oModelFrom(d: ODesign, cfg: OCfg, pens: OPens, beta: OBeta): OModel {
  return {
    cfg, pens, stats: d.stats, betaZ: beta.bz, betaFam: beta.bf, betaCat: beta.bc,
    famLevels: d.famLevels, catLevels: d.catLevels, fsCounts: d.fsCounts,
    extraRates: d.extraRates, extraFallback: d.extraFallback,
  };
}

function oFit(train: number[], cfg: OCfg, pens: OPens): OModel {
  const d = buildODesign(train, cfg);
  return oModelFrom(d, cfg, pens, oFitDesign(d, train, cfg, pens));
}

function oPredictDesign(d: ODesign, cfg: OCfg, beta: OBeta, i: number): number {
  const r = peerRows[i]!;
  const z = oZRow(
    cfg, d.stats, d.fsCounts,
    d.extraRates, d.extraFallback, r.lnT, pAge[i]!, r.growth, r.fam, r,
  );
  let eta = 0;
  for (let a = 0; a < d.kz; a++) eta += z[a]! * beta.bz[a]!;
  const f = d.famLevels.indexOf(r.fam);
  if (f >= 0) eta += beta.bf[f]!;
  const c = d.catLevels.indexOf(r.cat);
  if (c >= 0) eta += beta.bc[c]!;
  return sigmoidOf(eta);
}

function oPredictPeer(m: OModel, i: number): number {
  const r = peerRows[i]!;
  const z = oZRow(m.cfg, m.stats, m.fsCounts, m.extraRates, m.extraFallback,
    r.lnT, pAge[i]!, r.growth, r.fam, r);
  let eta = 0;
  for (let a = 0; a < z.length; a++) eta += z[a]! * m.betaZ[a]!;
  const f = m.famLevels.indexOf(r.fam);
  if (f >= 0) eta += m.betaFam[f]!;
  const c = m.catLevels.indexOf(r.cat);
  if (c >= 0) eta += m.betaCat[c]!;
  return sigmoidOf(eta);
}

// Board pricing uses the sequential eta the browser mirrors exactly.
function oPredictBoard(m: OModel, r: Row): number {
  const st = m.stats;
  const ageVal = r.age ?? medAge;
  const growth = packedGrowthOf(r.p);
  const t = r.lnT - st.center;
  const ageZ = (ageVal - st.ageMu) / st.ageSd;
  const growthZ = (growth - st.gMu) / st.gSd;
  const fsZ = (Math.log(Math.max(1, m.fsCounts.get(r.fam) ?? 0)) - st.fsMu) / st.fsSd;
  const ftZ = (Math.log(globalFtCounts.get(firstTokOf(r.p)) ?? 1) - st.exMu) / st.exSd;
  const b = m.betaZ;
  let eta = b[0]! + b[1]! * ageZ + b[2]! * t + b[3]! * t * t + b[4]! * growthZ
    + b[5]! * fsZ + b[6]! * ftZ;
  const f = m.famLevels.indexOf(r.fam);
  if (f >= 0) eta += m.betaFam[f]!;
  const c = m.catLevels.indexOf(r.cat);
  if (c >= 0) eta += m.betaCat[c]!;
  return sigmoidOf(eta);
}

const LAM_FAM_GRID = [2, 4, 8, 16, 32, 64, 128];
const LAM_OCAT_GRID = [4, 8, 16, 32, 64, 128, 256];
const PEN_EX_GRID = [2, 4, 8, 16, 32, 64, 128, 256];

function oTune(train: number[], cfg: OCfg): OPens {
  const order = shuffledCopy(train, makeRng(4242));
  const folds: { te: number[]; tr: number[]; d: ODesign; warm?: OBeta }[] = [];
  for (let f = 0; f < 5; f++) {
    const te = order.filter((_, s) => s % 5 === f);
    const teSet = new Set(te);
    const tr = train.filter((i) => !teSet.has(i));
    folds.push({ te, tr, d: buildODesign(tr, cfg) });
  }
  const innerBrier = (pens: OPens): number => {
    const p = new Map<number, number>();
    for (const fold of folds) {
      const beta = oFitDesign(fold.d, fold.tr, cfg, pens, fold.warm);
      fold.warm = beta;
      for (const i of fold.te) p.set(i, oPredictDesign(fold.d, cfg, beta, i));
    }
    return meanOf(train.map((i) => (p.get(i)! - pLab[i]!) ** 2));
  };
  const pick = (grid: number[], apply: (v: number) => OPens): number => {
    let best = grid[0]!; let bestB = Infinity;
    for (const v of grid) {
      const b = innerBrier(apply(v));
      if (b < bestB) { bestB = b; best = v; }
    }
    return best;
  };
  let lamCat = 64, penFs = 8, penExtra = 8;
  const lamFam = pick(LAM_FAM_GRID, (v) => ({ lamFam: v, lamCat, penFs, penExtra }));
  lamCat = pick(LAM_OCAT_GRID, (v) => ({ lamFam, lamCat: v, penFs, penExtra }));
  if (cfg.fsScope !== 'none') penFs = pick(PEN_EX_GRID, (v) => ({ lamFam, lamCat, penFs: v, penExtra }));
  if (cfg.ft || cfg.extra !== 'none') {
    penExtra = pick(PEN_EX_GRID, (v) => ({ lamFam, lamCat, penFs, penExtra: v }));
  }
  return { lamFam, lamCat, penFs, penExtra };
}

interface OEval {
  b10: number; bwf: number; auc10: number; aucwf: number;
  sym10: number; symWf: number;
}

function oNested(cfg: OCfg): OEval {
  const order = shuffledCopy(ALLP, makeRng(777));
  const p10 = new Array<number>(PN).fill(0);
  for (let f = 0; f < 10; f++) {
    const te = order.filter((_, s) => s % 10 === f);
    const teSet = new Set(te);
    const tr = ALLP.filter((i) => !teSet.has(i));
    const m = oFit(tr, cfg, oTune(tr, cfg));
    for (const i of te) p10[i] = oPredictPeer(m, i);
  }
  const mm = datedPeers.length;
  const bounds = WF_CUTS.map((fr) => Math.floor(mm * fr)).concat([mm]);
  const pw: number[] = []; const yw: number[] = []; const iw: number[] = [];
  for (let j = 0; j < WF_CUTS.length; j++) {
    const tr = datedPeers.slice(0, bounds[j]).concat(undatedPeers);
    const te = datedPeers.slice(bounds[j], bounds[j + 1]);
    const m = oFit(tr, cfg, oTune(tr, cfg));
    for (const i of te) { pw.push(oPredictPeer(m, i)); yw.push(pLab[i]!); iw.push(i); }
  }
  const symSet = new Set(symNullPeers);
  const symWfIdx = iw.map((v, s) => (symSet.has(v) ? s : -1)).filter((s) => s >= 0);
  return {
    b10: brierOf(p10, pLab), bwf: brierOf(pw, yw),
    auc10: aucOf(p10, pLab), aucwf: aucOf(pw, yw),
    sym10: brierOf(symNullPeers.map((i) => p10[i]!), symNullPeers.map((i) => pLab[i]!)),
    symWf: brierOf(symWfIdx.map((s) => pw[s]!), symWfIdx.map((s) => yw[s]!)),
  };
}

interface OTest extends OEval { name: string; kept: boolean; note: string; }

const CFG_BASE: OCfg = { fsScope: 'none', ft: false, extra: 'none' };
const CFG_FAMB: OCfg = { fsScope: 'train', ft: false, extra: 'none' };
const CFG_FAMA: OCfg = { fsScope: 'global', ft: false, extra: 'none' };
const CFG_SHIPPED: OCfg = { fsScope: 'global', ft: true, extra: 'none' };
const CFG_CATRATE: OCfg = { fsScope: 'global', ft: false, extra: 'catrate' };
const CFG_CHAINRATE: OCfg = { fsScope: 'global', ft: false, extra: 'chainrate' };

const oTests: OTest[] = [];
let oPens: OPens;
let oModel: OModel;
let famAModel: OModel;
let v5FormModel: OModel;

{
  // Base-rate baseline: predict the training fold's token rate.
  const order = shuffledCopy(ALLP, makeRng(777));
  const pBase = new Array<number>(PN).fill(0);
  for (let f = 0; f < 10; f++) {
    const te = order.filter((_, s) => s % 10 === f);
    const teSet = new Set(te);
    const tr = ALLP.filter((i) => !teSet.has(i));
    const rate = meanOf(tr.map((i) => pLab[i]!));
    for (const i of te) pBase[i] = rate;
  }
  const mm = datedPeers.length;
  const bounds = WF_CUTS.map((fr) => Math.floor(mm * fr)).concat([mm]);
  const pwB: number[] = []; const ywB: number[] = [];
  for (let j = 0; j < WF_CUTS.length; j++) {
    const tr = datedPeers.slice(0, bounds[j]).concat(undatedPeers);
    const rate = meanOf(tr.map((i) => pLab[i]!));
    for (const i of datedPeers.slice(bounds[j], bounds[j + 1])) { pwB.push(rate); ywB.push(pLab[i]!); }
  }
  oTests.push({
    name: 'base rate of peers',
    b10: brierOf(pBase, pLab), bwf: brierOf(pwB, ywB),
    auc10: 0.5, aucwf: 0.5,
    sym10: brierOf(symNullPeers.map((i) => pBase[i]!), symNullPeers.map((i) => pLab[i]!)),
    symWf: 0, kept: false, note: 'baseline: one rate for every peer',
  });

  const evBase = oNested(CFG_BASE);
  oTests.push({
    ...evBase, name: 'age + size + growth + family/category effects',
    kept: false, note: 'the v4 odds model',
  });
  const evFamB = oNested(CFG_FAMB);
  oTests.push({
    ...evFamB, name: '+ family size, train-fold counts (v5 form)',
    kept: false,
    note: 'the v5 procedure: fold counts in validation, global counts only at deployment',
  });
  const evFamA = oNested(CFG_FAMA);
  oTests.push({
    ...evFamA, name: '+ family size, global counts (famA)',
    kept: false,
    note: 'beats the v5 form on both tests; the snapshot is complete, so global counts are the honest form',
  });
  const evShipped = oNested(CFG_SHIPPED);
  oTests.push({
    ...evShipped, name: '+ first-token count (shipped)',
    kept: true,
    note: 'beats famA on both nested tests and both AUCs; varies across ranked targets',
  });
  const evCat = oNested(CFG_CATRATE);
  oTests.push({
    ...evCat, name: 'famA + category token-rate',
    kept: false, note: 'dropped: no signal beyond the category effects',
  });
  const evChain = oNested(CFG_CHAINRATE);
  oTests.push({
    ...evChain, name: 'famA + primary-chain token-rate',
    kept: false, note: 'dropped: no signal beyond the effects in the model',
  });

  oPens = oTune(ALLP, CFG_SHIPPED);
  oModel = oFit(ALLP, CFG_SHIPPED, oPens);
  famAModel = oFit(ALLP, CFG_FAMA, oTune(ALLP, CFG_FAMA));
  v5FormModel = oFit(ALLP, CFG_FAMA, { lamFam: 2, lamCat: 4, penFs: 2, penExtra: 8 });
}

// Bootstrap standard errors for the shipped odds coefficients.
const oBootBetas: number[][] = [];
{
  const rand = makeRng(31337);
  for (let b = 0; b < 120; b++) {
    const idx = Array.from({ length: PN }, () => Math.floor(rand() * PN));
    oBootBetas.push(oFit(idx, CFG_SHIPPED, oPens).betaZ);
  }
}

const oFsCoef = {
  v: oModel.betaZ[5]! / oModel.stats.fsSd,
  se: sdOf(oBootBetas.map((b) => b[5]!)) / oModel.stats.fsSd,
};
const oFtCoef = {
  v: oModel.betaZ[6]! / oModel.stats.exSd,
  se: sdOf(oBootBetas.map((b) => b[6]!)) / oModel.stats.exSd,
};

const oPriceModel: OModel = {
  ...oModel,
  betaZ: oModel.betaZ.map(round10),
  betaFam: oModel.betaFam.map(round10),
  betaCat: oModel.betaCat.map(round10),
  stats: {
    ageMu: round10(oModel.stats.ageMu), ageSd: round10(oModel.stats.ageSd),
    center: round10(oModel.stats.center), gMu: round10(oModel.stats.gMu),
    gSd: round10(oModel.stats.gSd), fsMu: round10(oModel.stats.fsMu),
    fsSd: round10(oModel.stats.fsSd), exMu: round10(oModel.stats.exMu),
    exSd: round10(oModel.stats.exSd),
  },
};

function oddsOf(r: Row): number {
  return oPredictBoard(oPriceModel, r);
}

// ---------- board: rank pre-token protocols by implied value ----------

const SCENARIO = {
  ticketUsd: 10_000, dropShare: 0.078, horizonWeeks: 12,
  farmBarPerHour: 25, capitalRate: 0.04,
};

// Stated per-transaction gas assumptions by chain, in USD. The page
// prints them; a reader who disagrees can move the sliders.
const GAS_USD: Record<string, number> = {
  Ethereum: 6, Base: 0.3, Arbitrum: 0.4, Optimism: 0.3, Solana: 0.05,
  BSC: 0.2, Polygon: 0.05, Avalanche: 0.3, Tron: 1, Sui: 0.1,
  Aptos: 0.1, Near: 0.05, Starknet: 0.3, zkSync: 0.2, Linea: 0.3,
  Scroll: 0.3, Mantle: 0.2, Blast: 0.3, Hyperliquid: 0.2, Ink: 0.3,
  Pharos: 0.3,
};

function gasOf(chain: string): number {
  return GAS_USD[chain] ?? 0.5;
}

// Stated yield on parked capital, by category: where the product
// itself is yield-bearing the deposit earns there; elsewhere the idle
// half of the ticket sits in a T-bill-style stable vault at 4.5%/yr.
// The share is the fraction of the ticket actually earning. Both
// numbers print on the page and in every plan.
interface YieldAssumption { apy: number; share: number; where: string; }

const YIELD_BY_CAT: Record<string, YieldAssumption> = {
  Yield: { apy: 0.06, share: 1, where: 'the vault itself' },
  'Yield Aggregator': { apy: 0.06, share: 1, where: 'the vault itself' },
  'Risk Curators': { apy: 0.05, share: 1, where: 'the curated vault' },
  'Onchain Capital Allocator': { apy: 0.05, share: 1, where: 'the curated vault' },
  Lending: { apy: 0.03, share: 1, where: 'the supplied collateral' },
  RWA: { apy: 0.045, share: 1, where: 'the tokenised asset' },
  Dexs: { apy: 0.08, share: 0.5, where: 'LP fees on the pooled half' },
  CDP: { apy: 0.045, share: 0.5, where: 'the minted stablecoin parked in a T-bill vault' },
  Derivatives: { apy: 0.045, share: 0.5, where: 'idle margin in a T-bill vault' },
  'Prediction Market': { apy: 0.045, share: 0.5, where: 'idle balance in a T-bill vault' },
};
const YIELD_DEFAULT: YieldAssumption = {
  apy: 0.045, share: 0.5, where: 'the idle half in a T-bill-style stable vault',
};

function yieldOf(cat: string): YieldAssumption {
  return YIELD_BY_CAT[cat] ?? YIELD_DEFAULT;
}

interface PlanStep { text: string; fee: number; hours: number; }
interface PlanTemplate { core: string; second: string; swap: boolean; }

function planTemplateOf(cat: string): PlanTemplate {
  const vault: PlanTemplate = {
    core: 'Deposit the ticket into the main {name} vault on {chain} and leave the vault share token in the wallet untouched.',
    second: 'Once mid-horizon, compound any vault rewards back into the deposit instead of withdrawing them.',
    swap: false,
  };
  const curated: PlanTemplate = {
    core: 'Deposit the ticket into the flagship curated vault on {name} ({chain}); curated-vault deposits are the activity these protocols track.',
    second: 'Leave the deposit in place, adding one small top-up a week later to show a live position.',
    swap: false,
  };
  const T: Record<string, PlanTemplate> = {
    Dexs: {
      core: 'Split the ticket: swap half into the main {name} pair and provide both sides as liquidity, keeping the LP token in the wallet.',
      second: 'Make two further small swaps a week apart so the wallet shows repeat trading, not one deposit.',
      swap: true,
    },
    Lending: {
      core: 'Supply the ticket as collateral on {name}, then borrow a small stablecoin sum against it (stay under 20% LTV) so both sides of the market are used.',
      second: 'After a week, repay the borrow and supply again to complete a full lend-borrow-repay cycle.',
      swap: false,
    },
    Yield: vault,
    'Yield Aggregator': vault,
    'Risk Curators': curated,
    'Onchain Capital Allocator': curated,
    RWA: {
      core: 'Complete the onboarding checks on {name}, then buy the tokenised asset with the ticket and hold it in the same wallet.',
      second: 'Keep the asset in the wallet for the full horizon; do not move it to another address.',
      swap: false,
    },
    CDP: {
      core: 'Mint the {name} stablecoin against the ticket as collateral, keeping collateralisation above 200%.',
      second: 'Hold the minted stablecoin in the wallet; selling it early can read as exit, not use.',
      swap: false,
    },
    Derivatives: {
      core: 'Deposit the ticket on {name} and open several small positions across liquid markets instead of one large bet.',
      second: 'Roll or settle positions weekly so the account stays active across the horizon.',
      swap: false,
    },
    'Prediction Market': {
      core: 'Deposit the ticket on {name} and spread it across several liquid markets with small positions.',
      second: 'Resolve or roll positions as markets settle, keeping some balance active throughout.',
      swap: false,
    },
  };
  return T[cat] ?? {
    core: 'Deposit the ticket into the main {name} product on {chain} and keep the position receipt in the wallet.',
    second: 'Use the product once more a week later (a small top-up or repeat action) so the wallet shows repeat use.',
    swap: false,
  };
}

function moneyOf(n: number): string {
  return `$${Math.round(n).toLocaleString('en-US')}`;
}

function farmPlanOf(r: Row, ticket: number, weeks: number): PlanStep[] {
  const chain = r.p.chains[0] ?? 'Ethereum';
  const gas = gasOf(chain);
  const t = planTemplateOf(r.cat);
  const y = yieldOf(r.cat);
  const fill = (s: string): string => s.replaceAll('{name}', r.p.name).replaceAll('{chain}', chain);
  const swapFee = t.swap ? 0.003 * (ticket / 2) : 0;
  const apyPct = `${(y.apy * 100).toFixed(1)}%`;
  const yieldUsd = ticket * y.apy * y.share * (weeks / 52);
  const midWeek = Math.max(1, Math.round(weeks / 2));
  return [
    {
      text: `Open a fresh wallet on ${chain} and fund it with ${moneyOf(ticket)} plus gas from an exchange withdrawal; use this wallet only for ${r.p.name}.`,
      fee: gas, hours: 0.4,
    },
    { text: fill(t.core), fee: gas + swapFee, hours: 0.5 },
    {
      text: `Park the capital while it waits: ${y.where} earns an assumed ${apyPct} a year on ${y.share === 1 ? 'the full ticket' : 'half the ticket'}, about ${moneyOf(yieldUsd)} over ${weeks} weeks, counted in the net below.`,
      fee: gas, hours: 0.3,
    },
    { text: fill(t.second), fee: gas, hours: 0.4 },
    {
      text: `At week ${midWeek}, compound rewards back into the position and rebalance once, so the wallet shows a living position rather than a forgotten deposit.`,
      fee: gas, hours: 0.3,
    },
    {
      text: `Hold for ${weeks} weeks with a ten-minute check-in each week; watch ${r.p.name} announcements for a snapshot or token date and top up gas if needed.`,
      fee: 0, hours: 0.15 * weeks,
    },
    {
      text: 'In the final week, re-check the eligibility page, confirm the wallet still holds the position receipt, and reserve gas for a claim transaction.',
      fee: 0, hours: 0.3,
    },
    {
      text: `At week ${weeks}, or when a token is announced: claim any airdrop, sell into the launch pool if you choose, and withdraw the principal.`,
      fee: gas * 2, hours: 0.5,
    },
  ];
}

interface Economics {
  plan: PlanStep[]; fees: number; hours: number; drop: number;
  yieldUsd: number; net: number; capitalCost: number; perHour: number;
  verdict: 'FARM' | 'MARGINAL' | 'SKIP';
}

// FARM: expected drop plus yield, net of fees and the ticket's
// capital cost, pays at least the stated $/h bar. MARGINAL: net of
// fees still positive. SKIP: the plan loses money before time costs.
function economicsOf(
  r: Row, ifIt: number, odds: number,
  ticket: number, weeks: number, dropShare: number, farmBar: number,
): Economics {
  const plan = farmPlanOf(r, ticket, weeks);
  const fees = plan.reduce((a, s) => a + s.fee, 0);
  const hours = plan.reduce((a, s) => a + s.hours, 0);
  const drop = (ticket / r.p.tvl_usd) * dropShare * ifIt * odds;
  const y = yieldOf(r.cat);
  const yieldUsd = ticket * y.apy * y.share * (weeks / 52);
  const net = drop + yieldUsd - fees;
  const capitalCost = ticket * SCENARIO.capitalRate * (weeks / 52);
  const perHour = (net - capitalCost) / hours;
  const verdict = perHour >= farmBar ? 'FARM' : net > 0 ? 'MARGINAL' : 'SKIP';
  return { plan, fees, hours, drop, yieldUsd, net, capitalCost, perHour, verdict };
}

interface BoardRow extends Economics {
  r: Row; rank: number; multiple: number; odds: number; ifIt: number;
  implied: number; lo10: number; lo25: number; hi75: number; hi90: number;
  kin: boolean; rankLo: number; rankHi: number;
}

function stemWordOf(p: Proto): string {
  const n = p.name.replace(VERSION_RE, '').toLowerCase().replace(/[^a-z0-9 ]/g, ' ').trim();
  return n.split(/\s+/).filter((s) => s.length > 0)[0] ?? p.slug;
}

const famHasToken = new Set(
  rows.filter((r) => recordsToken(r.p)).map((r) => stemWordOf(r.p)),
);

const board: BoardRow[] = rows.filter((r) => r.lane === 'pre-token').map((r) => {
  const multiple = multipleOf(r);
  const odds = oddsOf(r);
  const ifIt = r.p.tvl_usd * multiple;
  const implied = ifIt * odds;
  const ec = economicsOf(
    r, ifIt, odds, SCENARIO.ticketUsd, SCENARIO.horizonWeeks,
    SCENARIO.dropShare, SCENARIO.farmBarPerHour,
  );
  return {
    r, rank: 0, multiple, odds, ifIt, implied,
    lo10: implied * bandMult[0]!, lo25: implied * bandMult[1]!,
    hi75: implied * bandMult[2]!, hi90: implied * bandMult[3]!,
    ...ec, kin: famHasToken.has(stemWordOf(r.p)), rankLo: 0, rankHi: 0,
  };
});
board.sort((a, b) => (b.implied - a.implied) || (a.r.p.slug < b.r.p.slug ? -1 : 1));
board.forEach((b, i) => { b.rank = i + 1; });
const totalImplied = board.reduce((a, b) => a + b.implied, 0);
const farmCount = board.filter((b) => b.verdict === 'FARM').length;
const marginalCount = board.filter((b) => b.verdict === 'MARGINAL').length;
const skipCount = board.filter((b) => b.verdict === 'SKIP').length;

// What the v6 odds change does to the ranked targets, measured on
// the targets themselves (not on the peer headline numbers).
function oPredictGeneric(m: OModel, r: Row): number {
  const z = oZRow(m.cfg, m.stats, m.fsCounts, m.extraRates, m.extraFallback,
    r.lnT, r.age ?? medAge, packedGrowthOf(r.p), r.fam, r);
  let eta = 0;
  for (let a = 0; a < z.length; a++) eta += z[a]! * m.betaZ[a]!;
  const f = m.famLevels.indexOf(r.fam);
  if (f >= 0) eta += m.betaFam[f]!;
  const c = m.catLevels.indexOf(r.cat);
  if (c >= 0) eta += m.betaCat[c]!;
  return sigmoidOf(eta);
}

const shiftStats = ((): {
  meanPShipped: number; meanPV5: number; meanPFamA: number;
  spearmanV5Shipped: number; spearmanFamAShipped: number; meanAbsDp: number;
} => {
  const pShip = board.map((b) => b.odds);
  const pV5 = board.map((b) => oPredictGeneric(v5FormModel, b.r));
  const pFamA = board.map((b) => oPredictGeneric(famAModel, b.r));
  return {
    meanPShipped: meanOf(pShip), meanPV5: meanOf(pV5), meanPFamA: meanOf(pFamA),
    spearmanV5Shipped: spearmanOf(pV5, pShip),
    spearmanFamAShipped: spearmanOf(pFamA, pShip),
    meanAbsDp: meanOf(pShip.map((v, i) => Math.abs(v - pV5[i]!))),
  };
})();

// Bootstrap rank ranges: 80 refits of both models on resampled
// fit/peer sets; each board row's rank distribution gives its
// P10-P90 rank range. This is model uncertainty, printed as such.
const bootRankStats = ((): { top10Kept: number; medianShift: number } => {
  const rand = makeRng(90210);
  const rankSamples: number[][] = board.map(() => []);
  const top10 = new Set(board.slice(0, 10).map((b) => b.r.p.slug));
  let keptSum = 0;
  const shifts: number[] = [];
  for (let b = 0; b < 80; b++) {
    const vIdx = Array.from({ length: FN }, () => Math.floor(rand() * FN));
    const oIdx = Array.from({ length: PN }, () => Math.floor(rand() * PN));
    const vm = vEngine.fit(vIdx, vPens);
    const om = oFit(oIdx, CFG_SHIPPED, oPens);
    const scored = board.map((row, i) => ({
      i, slug: row.r.p.slug,
      imp: row.r.p.tvl_usd * Math.exp(vPredictRow(vm, row.r)) * oPredictBoard(om, row.r),
    }));
    scored.sort((x, y) => (y.imp - x.imp) || (x.slug < y.slug ? -1 : 1));
    let kept = 0;
    scored.forEach((s, pos) => {
      rankSamples[s.i]!.push(pos + 1);
      if (pos < 10 && top10.has(s.slug)) kept++;
      shifts.push(Math.abs(pos + 1 - board[s.i]!.rank));
    });
    keptSum += kept;
  }
  board.forEach((row, i) => {
    row.rankLo = Math.round(quantileOf(rankSamples[i]!, 0.1));
    row.rankHi = Math.round(quantileOf(rankSamples[i]!, 0.9));
  });
  return { top10Kept: keptSum / 80, medianShift: medianOf(shifts) };
})();

// Sensitivity: verdict counts when the drop share halves / horizon doubles.
const sens = ((): { halfDropFarm: number; longFarm: number } => {
  const count = (ticket: number, weeks: number, dropShare: number): number => board
    .filter((b) => economicsOf(b.r, b.ifIt, b.odds, ticket, weeks, dropShare, SCENARIO.farmBarPerHour).verdict === 'FARM')
    .length;
  return {
    halfDropFarm: count(SCENARIO.ticketUsd, SCENARIO.horizonWeeks, SCENARIO.dropShare / 2),
    longFarm: count(SCENARIO.ticketUsd, 26, SCENARIO.dropShare),
  };
})();

// FNV-1a checksum over the board's canonical rows (the dashboard
// recomputes it in the browser and compares on the page).
function fnv1aOf(s: string): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h.toString(16).padStart(8, '0');
}

const boardChecksum = fnv1aOf(
  board.map((b) => `${b.r.p.slug}:${b.rank}:${Math.round(b.implied)}`).join('|'),
);

// ---------- outputs ----------

const vFinalLoo = missOf(vLooResid);
const vFinalWf = missOf(vWfResid);
const oShipped = oTests.find((t) => t.kept)!;
const oFamB = oTests[2]!;
const covWf25 = coverageOf(vWfResid, bandQ.p25, bandQ.p75);
const covWf90 = coverageOf(vWfResid, bandQ.p10, bandQ.p90);
const multAt100M = Math.exp(vPredictRow(vPriceModel, {
  ...datedFit[0]!.row, lnT: Math.log(1e8), cat: '__none__',
  p: { ...datedFit[0]!.row.p, change_7d: 0 },
}));
const vCatEffVals = [...vCatEffects.values()];
const houseOutTotal = [...laneCounts.entries()]
  .filter(([k]) => k.startsWith('out-')).reduce((a, [, v]) => a + v, 0);

const boardJson = {
  meta: {
    title: 'Token Launch Radar v6', as_of: ASOF, snapshot_source: snap.source,
    model: 'implied = TVL x fitted multiple x token odds; multiple from log(mcap/TVL) on traded tokens; odds from peers recording a token (family size + first-token terms, global counts); penalties tuned nested inside folds',
    scenario: SCENARIO, checksum: boardChecksum,
    validation: {
      value_fit_tokens: FN,
      value_loo_miss_nested: vFinalLoo, value_wf_miss_nested: vFinalWf,
      value_flat_wf_miss: vTests[0]!.wf,
      odds_peers: PN,
      odds_brier_10fold_nested: oShipped.b10, odds_brier_wf_nested: oShipped.bwf,
      odds_auc_10fold: oShipped.auc10, odds_auc_wf: oShipped.aucwf,
      odds_brier_wf_v5_form: oFamB.bwf,
      odds_subset_symbol_null_n: symNullPeers.length,
      odds_subset_brier_10fold_shipped: oShipped.sym10,
      odds_subset_brier_wf_shipped: oShipped.symWf,
      odds_subset_brier_10fold_v5_form: oFamB.sym10,
      band_coverage_wf_p10_p90: covWf90,
      band_coverage_conformal_expanding: confCov90,
      value_pens: vPens, odds_pens: oPens,
      target_shift: shiftStats,
      bootstrap: bootRankStats,
    },
    ledger: {
      total_protocols: snap.protocols.length,
      ranked_pre_token: board.length,
      priced: laneCounts.get('priced') ?? 0,
      recorded_no_mcap: laneCounts.get('recorded-nocap') ?? 0,
      house_out: houseOutTotal,
      house_out_reasons: Object.fromEntries(
        [...laneCounts.entries()].filter(([k]) => k.startsWith('out-')).sort(),
      ),
      odds_peers: PN,
      peers_recording_token: pLab.reduce((a, b) => a + b, 0),
      value_fit_tokens: FN,
      watchlist: snap.watchlist.length,
    },
    lanes: Object.fromEntries([...laneCounts.entries()].sort()),
  },
  rows: board.map((b) => ({
    slug: b.r.p.slug, name: b.r.p.name, rank: b.rank,
    implied_value_usd: Math.round(b.implied),
    farm_steps: b.plan.map((s) => s.text),
    tvl_usd: b.r.p.tvl_usd, change_7d: b.r.p.change_7d, listed_at: b.r.p.listed_at,
    category: b.r.cat, chains: b.r.p.chains, watchlist: watchlistSet.has(b.r.p.slug),
    multiple: b.multiple, odds: b.odds, if_it_launches_usd: Math.round(b.ifIt),
    range_p25_p75_usd: [Math.round(b.lo25), Math.round(b.hi75)],
    range_p10_p90_usd: [Math.round(b.lo10), Math.round(b.hi90)],
    rank_range_p10_p90: [b.rankLo, b.rankHi],
    verdict: b.verdict, drop_usd: b.drop, yield_usd: b.yieldUsd,
    fees_usd: b.fees, hours: b.hours, capital_cost_usd: b.capitalCost,
    net_usd: b.net, net_per_hour_usd: b.perHour,
    waterfall: {
      expected_drop_usd: b.drop, yield_usd: b.yieldUsd,
      fees_and_gas_usd: b.fees, capital_cost_usd: b.capitalCost,
      net_after_capital_usd: b.net - b.capitalCost,
    },
    family_token_on_record: b.kin,
    family_count: globalFamCounts.get(b.r.fam) ?? 0,
    first_token_count: globalFtCounts.get(firstTokOf(b.r.p)) ?? 0,
  })),
};

// Gate self-checks mirroring the sealed scorer's board rows.
function boardIssue(): string | null {
  const rs = boardJson.rows;
  if (rs.length < 100 || rs.length > 4000) return `rows ${rs.length}`;
  const slugs = new Set(snap.protocols.map((p) => p.slug));
  const seen = new Set<string>(); const ranks = new Set<number>();
  for (const r of rs) {
    if (!slugs.has(r.slug) || seen.has(r.slug)) return `slug ${r.slug}`;
    seen.add(r.slug);
    if (!r.name) return 'empty name';
    if (!Number.isInteger(r.rank) || r.rank < 1 || ranks.has(r.rank)) return `rank ${r.rank}`;
    ranks.add(r.rank);
    if (!Number.isInteger(r.implied_value_usd) || r.implied_value_usd <= 0 || r.implied_value_usd > 1e14) return 'implied';
    if (r.farm_steps.length < 3 || r.farm_steps.length > 12) return 'farm_steps count';
    for (const s of r.farm_steps) {
      const t = s.trim();
      if (t.length < 20 || t.length > 600) return 'farm_steps length';
    }
  }
  const byRank = rs.slice().sort((a, b) => a.rank - b.rank);
  let prev = Infinity;
  for (const r of byRank) {
    if (r.implied_value_usd > prev) return 'implied rises';
    prev = r.implied_value_usd;
  }
  if (new Set(rs.map((r) => r.implied_value_usd)).size === 1) return 'all implied equal';
  for (const w of snap.watchlist) if (!seen.has(w)) return `watchlist missing ${w}`;
  return null;
}

const issue = boardIssue();
if (issue !== null) {
  process.stderr.write(`token radar: board fails gate self-check: ${issue}\n`);
  process.exit(1);
}

// Packed dashboard data: full-precision coefficients, so the page
// recomputes the board from the same model main.ts priced with.
const catDict = [...new Set(board.map((b) => b.r.cat))].sort();
// Only the primary chain is packed (it prices gas and names the plan's
// wallet); the row also carries its full chain count for the detail view.
const chainDict = [...new Set(board.map((b) => b.r.p.chains[0] ?? 'Ethereum'))].sort();
const famDict = [...new Set(board.map((b) => b.r.fam))].sort();
const famEffPacked: (number | null)[] = famDict.map((f) => {
  const j = oPriceModel.famLevels.indexOf(f);
  return j >= 0 ? oPriceModel.betaFam[j]! : null;
});
const oCatEffPacked: (number | null)[] = catDict.map((c) => {
  const j = oPriceModel.catLevels.indexOf(c);
  return j >= 0 ? oPriceModel.betaCat[j]! : null;
});
const catBetaPacked: (number | null)[] = catDict.map((c) => vCatEffects.get(c) ?? null);
const yieldWheres = [...new Set(catDict.map((c) => yieldOf(c).where))];

const data = {
  asOf: ASOF, asOfDay: asofDay - 18262, floor: snap.floor_usd, scenario: SCENARIO,
  ledger: boardJson.meta.ledger,
  kpi: {
    wfMiss: round4(vFinalWf), flatWfMiss: round4(vTests[0]!.wf), looMiss: round4(vFinalLoo),
    cov25: round4(covWf25), cov90: round4(covWf90), confCov90: round4(confCov90),
    brierWf: round4(oShipped.bwf), brier10: round4(oShipped.b10),
    brierBaseWf: round4(oTests[0]!.bwf), brierV5Wf: round4(oFamB.bwf),
    auc10: round4(oShipped.auc10), aucwf: round4(oShipped.aucwf),
    sym10: round4(oShipped.sym10), symWf: round4(oShipped.symWf),
    symV5: round4(oFamB.sym10),
    farmCount, marginalCount, skipCount,
    ranked: board.length, totalImplied: Math.round(totalImplied),
    watchlist: snap.watchlist.length, ledgerTotal: snap.protocols.length,
    checksum: boardChecksum,
    top10Kept: round4(bootRankStats.top10Kept),
    medianShift: round4(bootRankStats.medianShift),
    halfDropFarm: sens.halfDropFarm, longFarm: sens.longFarm,
  },
  vTests: vTests.map((t) => [t.name, round4(t.loo), round4(t.wf), round4(t.looIn3), round4(t.wfIn3), t.kept ? 1 : 0, t.note]),
  oTests: oTests.map((t) => [t.name, round4(t.b10), round4(t.bwf), round4(t.auc10), round4(t.aucwf), round4(t.sym10), t.kept ? 1 : 0, t.note]),
  coverage: {
    wf25: round4(covWf25),
    loo90: round4(coverageOf(vLooResid, bandQ.p10, bandQ.p90)), wf90: round4(covWf90),
    conf90: round4(confCov90),
    wfIn3: round4(within3Of(vWfResid)),
  },
  fit: {
    tokens: FN, peers: PN, peersRecord: pLab.reduce((a, b) => a + b, 0),
    center: vPriceModel.center, gSd: vPriceModel.gSd,
    b0: vPriceModel.beta[0]!, slope: vPriceModel.beta[1]!, quad: vPriceModel.beta[2]!,
    growthBeta: vPriceModel.beta[3]!,
    multAt100M: round4(multAt100M),
    catRange: vCatEffVals.length
      ? [round4(Math.exp(Math.min(...vCatEffVals))), round4(Math.exp(Math.max(...vCatEffVals)))]
      : [1, 1],
    bands: bandMult,
  },
  oddsFit: {
    stats: oPriceModel.stats,
    betaZ: oPriceModel.betaZ,
    famEff: famEffPacked, catEff: oCatEffPacked,
    medAge,
    fsCoef: { v: round4(oFsCoef.v), se: round4(oFsCoef.se) },
    ftCoef: { v: round4(oFtCoef.v), se: round4(oFtCoef.se) },
    shift: {
      meanPShipped: round4(shiftStats.meanPShipped),
      meanPV5: round4(shiftStats.meanPV5),
      spearmanV5: round4(shiftStats.spearmanV5Shipped),
      spearmanFamA: round4(shiftStats.spearmanFamAShipped),
      meanAbsDp: round4(shiftStats.meanAbsDp),
    },
  },
  catBeta: catBetaPacked,
  gasArr: chainDict.map((c) => gasOf(c)),
  swapByCat: catDict.map((c) => (planTemplateOf(c).swap ? 1 : 0)),
  yieldWheres,
  yieldTable: catDict.map((c) => {
    const y = yieldOf(c);
    return [y.apy, y.share, yieldWheres.indexOf(y.where)];
  }),
  cats: catDict, chains: chainDict,
  // Slugs are derived in the browser from names (lowercase, non-alnum
  // runs to '-'); slugFix carries the rare names whose snapshot slug
  // differs (e.g. 'vfat.io'), so the derived slug is always exact.
  slugFix: Object.fromEntries(board
    .filter((b) => slugify(b.r.p.name) !== b.r.p.slug)
    .map((b) => [b.r.p.name, b.r.p.slug])),
  // Packed row: [name, cat, primaryChain, chainCount, tvl,
  // change7d*100, listedDay-18262, flags (1 watchlist, 2 kin), fam,
  // rankLo, rankHi, firstTokenCount]. The family-size count is 1 for
  // every ranked target (the structural finding), so it is not packed.
  rows: board.map((b) => [
    b.r.p.name, catDict.indexOf(b.r.cat),
    chainDict.indexOf(b.r.p.chains[0] ?? 'Ethereum'), b.r.p.chains.length,
    b.r.p.tvl_usd,
    b.r.p.change_7d === null ? null : Math.round(b.r.p.change_7d * 100),
    b.r.listedDay === null ? null : b.r.listedDay - 18262,
    (watchlistSet.has(b.r.p.slug) ? 1 : 0) + (b.kin ? 2 : 0),
    famDict.indexOf(b.r.fam),
    b.rankLo, b.rankHi,
    globalFtCounts.get(firstTokOf(b.r.p)) ?? 0,
  ]),
};

mkdirSync(outDir, { recursive: true });
writeFileSync(join(outDir, 'board.json'), `${JSON.stringify(boardJson)}\n`);

function copyFiles(from: string, to: string): string[] {
  if (!existsSync(from)) return [];
  mkdirSync(to, { recursive: true });
  const copied: string[] = [];
  for (const name of readdirSync(from)) {
    if (name.startsWith('.')) continue;
    const path = join(from, name);
    if (!statSync(path).isFile()) continue;
    copyFileSync(path, join(to, name));
    copied.push(name);
  }
  return copied;
}

copyFiles(join(here, 'dashboard'), join(outDir, 'dashboard'));
writeFileSync(join(outDir, 'dashboard', 'data.js'), `window.RADAR=${JSON.stringify(data)};\n`);
const shots = copyFiles(join(here, 'screenshots'), join(outDir, 'screenshots'));
if (shots.length < 3) {
  process.stderr.write(`token radar: screenshots/ holds ${shots.length} images, need 3-4\n`);
  process.exit(1);
}
writeFileSync(join(outDir, 'dossier.json'), buildDossierLocal(outDir, {
  text_max_bytes: TEXT_MAX_BYTES,
  screenshots: { max: 4, max_bytes: 524_288 },
  dashboard: { max_files: 400, max_bytes: 4_194_304 },
}));
process.stdout.write(
  `token radar: ${snap.protocols.length} protocols, ${board.length} ranked pre-token rows, ${farmCount} FARM / ${marginalCount} MARGINAL / ${skipCount} SKIP\n`
  + `token radar: value nested LOO x${vFinalLoo.toFixed(3)} WF x${vFinalWf.toFixed(3)} (flat WF x${vTests[0]!.wf.toFixed(3)}); odds nested Brier 10f ${oShipped.b10.toFixed(4)} WF ${oShipped.bwf.toFixed(4)} AUC ${oShipped.auc10.toFixed(4)}/${oShipped.aucwf.toFixed(4)} (v5 form WF ${oFamB.bwf.toFixed(4)})\n`
  + `token radar: value pens ${JSON.stringify(vPens)}; odds pens ${JSON.stringify(oPens)}\n`
  + `token radar: coverage WF P10-P90 ${(covWf90 * 100).toFixed(1)}% conformal ${(confCov90 * 100).toFixed(1)}%; symbol-null subset Brier 10f ${oFamB.sym10.toFixed(4)} -> ${oShipped.sym10.toFixed(4)} (n=${symNullPeers.length})\n`
  + `token radar: target shift vs v5 form: mean |dp| ${shiftStats.meanAbsDp.toFixed(4)}, spearman ${shiftStats.spearmanV5Shipped.toFixed(4)}; checksum ${boardChecksum}\n`
  + `token radar: wrote board.json, dashboard/data.js, dossier.json to ${outDir}\n`,
);
