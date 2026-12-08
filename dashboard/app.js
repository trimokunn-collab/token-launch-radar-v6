'use strict';
/* Token Launch Radar v6 dashboard: recomputes the whole board in the
   browser from data.js coefficients, verifies the FNV-1a checksum
   against board.json, and reprices verdicts live from the sliders.
   The recompute mirrors main.ts formula for formula. */
const D = window.RADAR;
const $ = (id) => document.getElementById(id);
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
const sigmoid = (x) => 1 / (1 + Math.exp(-clamp(x, -30, 30)));
const money = (n) => '$' + Math.round(n).toLocaleString('en-US');
const moneyShort = (n) => {
  const a = Math.abs(n);
  if (a >= 1e9) return '$' + (n / 1e9).toFixed(2) + 'B';
  if (a >= 1e6) return '$' + (n / 1e6).toFixed(2) + 'M';
  if (a >= 1e3) return '$' + (n / 1e3).toFixed(1) + 'K';
  return money(n);
};
const pct = (x, d = 1) => (x * 100).toFixed(d) + '%';
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => (
  { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

/* Farm-plan templates: identical strings to main.ts, so page and board agree. */
const TPL = {
  Dexs: {
    core: 'Split the ticket: swap half into the main {name} pair and provide both sides as liquidity, keeping the LP token in the wallet.',
    second: 'Make two further small swaps a week apart so the wallet shows repeat trading, not one deposit.', swap: true },
  Lending: {
    core: 'Supply the ticket as collateral on {name}, then borrow a small stablecoin sum against it (stay under 20% LTV) so both sides of the market are used.',
    second: 'After a week, repay the borrow and supply again to complete a full lend-borrow-repay cycle.', swap: false },
  Yield: {
    core: 'Deposit the ticket into the main {name} vault on {chain} and leave the vault share token in the wallet untouched.',
    second: 'Once mid-horizon, compound any vault rewards back into the deposit instead of withdrawing them.', swap: false },
  'Risk Curators': {
    core: 'Deposit the ticket into the flagship curated vault on {name} ({chain}); curated-vault deposits are the activity these protocols track.',
    second: 'Leave the deposit in place, adding one small top-up a week later to show a live position.', swap: false },
  RWA: {
    core: 'Complete the onboarding checks on {name}, then buy the tokenised asset with the ticket and hold it in the same wallet.',
    second: 'Keep the asset in the wallet for the full horizon; do not move it to another address.', swap: false },
  CDP: {
    core: 'Mint the {name} stablecoin against the ticket as collateral, keeping collateralisation above 200%.',
    second: 'Hold the minted stablecoin in the wallet; selling it early can read as exit, not use.', swap: false },
  Derivatives: {
    core: 'Deposit the ticket on {name} and open several small positions across liquid markets instead of one large bet.',
    second: 'Roll or settle positions weekly so the account stays active across the horizon.', swap: false },
  'Prediction Market': {
    core: 'Deposit the ticket on {name} and spread it across several liquid markets with small positions.',
    second: 'Resolve or roll positions as markets settle, keeping some balance active throughout.', swap: false },
};
TPL['Yield Aggregator'] = TPL.Yield;
TPL['Onchain Capital Allocator'] = TPL['Risk Curators'];
const TPL_DEFAULT = {
  core: 'Deposit the ticket into the main {name} product on {chain} and keep the position receipt in the wallet.',
  second: 'Use the product once more a week later (a small top-up or repeat action) so the wallet shows repeat use.', swap: false };

function planFor(row, ticket, weeks) {
  const chain = D.chains[row.primIdx] || 'Ethereum';
  const gas = D.gasArr[row.primIdx] ?? 0.5;
  const t = TPL[row.cat] || TPL_DEFAULT;
  const y = D.yieldTable[row.catIdx];
  const apy = y[0], share = y[1], where = D.yieldWheres[y[2]];
  const fill = (s) => s.replaceAll('{name}', row.name).replaceAll('{chain}', chain);
  const swapFee = t.swap ? 0.003 * (ticket / 2) : 0;
  const apyPct = (apy * 100).toFixed(1) + '%';
  const yieldUsd = ticket * apy * share * (weeks / 52);
  const midWeek = Math.max(1, Math.round(weeks / 2));
  return [
    { text: `Open a fresh wallet on ${chain} and fund it with ${money(ticket)} plus gas from an exchange withdrawal; use this wallet only for ${row.name}.`, fee: gas, hours: 0.4 },
    { text: fill(t.core), fee: gas + swapFee, hours: 0.5 },
    { text: `Park the capital while it waits: ${where} earns an assumed ${apyPct} a year on ${share === 1 ? 'the full ticket' : 'half the ticket'}, about ${money(yieldUsd)} over ${weeks} weeks, counted in the net below.`, fee: gas, hours: 0.3 },
    { text: fill(t.second), fee: gas, hours: 0.4 },
    { text: `At week ${midWeek}, compound rewards back into the position and rebalance once, so the wallet shows a living position rather than a forgotten deposit.`, fee: gas, hours: 0.3 },
    { text: `Hold for ${weeks} weeks with a ten-minute check-in each week; watch ${row.name} announcements for a snapshot or token date and top up gas if needed.`, fee: 0, hours: 0.15 * weeks },
    { text: 'In the final week, re-check the eligibility page, confirm the wallet still holds the position receipt, and reserve gas for a claim transaction.', fee: 0, hours: 0.3 },
    { text: `At week ${weeks}, or when a token is announced: claim any airdrop, sell into the launch pool if you choose, and withdraw the principal.`, fee: gas * 2, hours: 0.5 },
  ];
}

function economicsFor(row, scen) {
  const plan = planFor(row, scen.ticket, scen.weeks);
  const fees = plan.reduce((a, s) => a + s.fee, 0);
  const hours = plan.reduce((a, s) => a + s.hours, 0);
  const drop = (scen.ticket / row.tvl) * scen.dropShare * row.ifIt * row.oddsEff;
  const y = D.yieldTable[row.catIdx];
  const yieldUsd = scen.ticket * y[0] * y[1] * (scen.weeks / 52);
  const net = drop + yieldUsd - fees;
  const capitalCost = scen.ticket * D.scenario.capitalRate * (scen.weeks / 52);
  const perHour = (net - capitalCost) / hours;
  const verdict = perHour >= scen.bar ? 'FARM' : net > 0 ? 'MARGINAL' : 'SKIP';
  return { plan, fees, hours, drop, yieldUsd, net, capitalCost, perHour, verdict };
}

/* Recompute one packed row exactly as main.ts priced it. Packed:
   [slug, name, cat, primaryChain, chainCount, tvl, change7d*100,
   listedDay-18262, flags, fam, rankLo, rankHi, firstTokenCount].
   The family-size count is 1 for every ranked target, so fsZ uses
   log(1) = 0, exactly as main.ts computes it. */
const slugify = (name) => name.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '');

function computeRow(p, scen) {
  const catIdx = p[1], tvl = p[4];
  const lnT = Math.log(tvl);
  const age = p[6] === null ? D.oddsFit.medAge : (D.asOfDay - p[6]) / 365.25;
  const chg = p[5] === null ? 0 : p[5] / 100;
  const growth = clamp(chg / 100, -0.5, 0.5);
  const F = D.fit;
  const z = lnT - F.center;
  let logMult = F.b0 + F.slope * z + F.quad * z * z + F.growthBeta * (growth / F.gSd);
  const catBeta = D.catBeta[catIdx];
  if (catBeta !== null) logMult += catBeta;
  const multiple = Math.exp(logMult);
  const st = D.oddsFit.stats, b = D.oddsFit.betaZ;
  const t = lnT - st.center;
  const ageZ = (age - st.ageMu) / st.ageSd;
  const growthZ = (growth - st.gMu) / st.gSd;
  const fsZ = (0 - st.fsMu) / st.fsSd;
  const ftZ = (Math.log(p[11]) - st.exMu) / st.exSd;
  let eta = b[0] + b[1] * ageZ + b[2] * t + b[3] * t * t + b[4] * growthZ + b[5] * fsZ + b[6] * ftZ;
  const famEff = D.oddsFit.famEff[p[8]];
  if (famEff !== null) eta += famEff;
  const catEff = D.oddsFit.catEff[catIdx];
  if (catEff !== null) eta += catEff;
  const odds = sigmoid(eta);
  const oddsEff = Math.min(0.99, odds * scen.oddsScale);
  const ifIt = tvl * multiple;
  const implied = ifIt * oddsEff;
  const row = {
    slug: D.slugFix[p[0]] || slugify(p[0]), name: p[0], catIdx, cat: D.cats[catIdx],
    primIdx: p[2], chainCount: p[3], tvl, lnT, age, growth,
    listedNull: p[6] === null,
    watch: (p[7] & 1) === 1, kin: (p[7] & 2) === 2,
    rankLo: p[9], rankHi: p[10], famCount: 1, ftCount: p[11],
    z, t, ageZ, growthZ, fsZ, ftZ,
    multiple, odds, oddsEff, ifIt, implied,
    lo10: implied * F.bands[0], lo25: implied * F.bands[1],
    hi75: implied * F.bands[2], hi90: implied * F.bands[3],
    famEff, catEff, catBeta,
  };
  Object.assign(row, economicsFor(row, scen));
  return row;
}

function computeBoard(scen) {
  const rows = D.rows.map((p) => computeRow(p, scen));
  rows.sort((a, b) => (b.implied - a.implied) || (a.slug < b.slug ? -1 : 1));
  rows.forEach((r, i) => { r.rank = i + 1; });
  return rows;
}

function fnv1a(s) {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h.toString(16).padStart(8, '0');
}

const DEFAULT_SCEN = {
  ticket: D.scenario.ticketUsd, dropShare: D.scenario.dropShare,
  weeks: D.scenario.horizonWeeks, bar: D.scenario.farmBarPerHour, oddsScale: 1,
};
const scen = { ...DEFAULT_SCEN };
let board = computeBoard(scen);
const bySlug = new Map(board.map((r) => [r.slug, r]));
let sortKey = 'rank', sortDir = 1;
let selected = null;
const pinned = [];

function verifyChecksum() {
  const rows = computeBoard(DEFAULT_SCEN);
  const cs = fnv1a(rows.map((r) => `${r.slug}:${r.rank}:${Math.round(r.implied)}`).join('|'));
  const ok = cs === D.kpi.checksum;
  const badge = $('checksum-badge');
  badge.textContent = ok
    ? `browser recompute: checksum ${cs} matches board.json`
    : `browser recompute: checksum ${cs} does not match board.json (${D.kpi.checksum})`;
  badge.className = 'badge ' + (ok ? 'badge-ok' : 'badge-bad');
  window.__RADAR_CHECK__ = { ok, checksum: cs, rows: rows.length };
  return ok;
}

function renderLedger() {
  const L = D.ledger;
  const parts = [
    ['Ranked pre-token', L.ranked_pre_token, '#2dd4bf'],
    ['Token trades (priced)', L.priced, '#5b8def'],
    ['Token recorded, no market cap', L.recorded_no_mcap, '#8a6fd8'],
    ['Set aside by the house rule', L.house_out, '#54677f'],
  ];
  $('ledger-total').textContent = L.total_protocols;
  $('ledger-bar').innerHTML = parts.map((p) =>
    `<div style="width:${(p[1] / L.total_protocols * 100).toFixed(2)}%;background:${p[2]}" title="${esc(p[0])}: ${p[1]}"></div>`).join('');
  $('ledger-legend').innerHTML = parts.map((p) =>
    `<span><span class="sw" style="background:${p[2]}"></span>${esc(p[0])} <b>${p[1]}</b></span>`).join('');
  const reasons = Object.entries(L.house_out_reasons)
    .map(([k, v]) => `${k.replace('out-', '')} ${v}`).join(' · ');
  $('ledger-note').textContent =
    `${L.ranked_pre_token} ranked + ${L.priced} priced + ${L.recorded_no_mcap} recorded without a market cap `
    + `+ ${L.house_out} set aside = ${L.total_protocols}. Set-asides: ${reasons}. Odds train on the `
    + `${L.odds_peers} peers not set aside (${L.peers_recording_token} record a token); value fits the `
    + `${L.value_fit_tokens} priced tokens with a listing date. All ${L.watchlist} watchlist protocols ranked.`;
}

function renderEvidence() {
  const K = D.kpi;
  const cards = [
    ['Value, walk-forward miss', '×' + K.wfMiss.toFixed(2), `flat multiple ×${K.flatWfMiss.toFixed(2)}`],
    ['Value, leave-one-out miss', '×' + K.looMiss.toFixed(2), 'median miss factor, nested'],
    ['Odds Brier, walk-forward', K.brierWf.toFixed(3), `v5 form ${K.brierV5Wf.toFixed(3)} · base rate ${K.brierBaseWf.toFixed(3)}`],
    ['Odds AUC (10f / WF)', K.auc10.toFixed(2) + ' / ' + K.aucwf.toFixed(2), '0.50 is a coin flip'],
    ['P10–P90 coverage', pct(K.cov90, 0), `80% stated · expanding check ${pct(K.confCov90, 0)}`],
    ['Board', K.ranked + ' ranked', `${moneyShort(K.totalImplied)} total implied · ${K.farmCount} FARM at the shipped scenario`],
  ];
  $('evidence-cards').innerHTML = cards.map((c) =>
    `<div class="card"><div class="big">${esc(c[1])}</div><div class="lbl">${esc(c[0])}</div><div class="vs">${esc(c[2])}</div></div>`).join('');
  $('nv6-b10').textContent = K.brier10.toFixed(4);
  $('nv6-bwf').textContent = K.brierWf.toFixed(4);
  $('nv6-auc').textContent = K.auc10.toFixed(4) + ' / ' + K.aucwf.toFixed(4);
  $('nv6-spear').textContent = D.oddsFit.shift.spearmanV5.toFixed(4);
  $('nv6-dp').textContent = D.oddsFit.shift.meanAbsDp.toFixed(4);
  $('subset-note').textContent =
    `Symbol-null subset (the ${D.ledger.odds_peers - D.ledger.peers_recording_token} peers most like the targets): `
    + `10-fold Brier ${K.symV5.toFixed(4)} (v5 form) vs ${K.sym10.toFixed(4)} shipped; walk-forward `
    + `${K.symWf.toFixed(4)}. No discrimination signal there (every target records no token), so it is `
    + `a calibration check, not a keep/drop test. Mean target odds ${D.oddsFit.shift.meanPShipped.toFixed(3)} `
    + `vs ${D.oddsFit.shift.meanPV5.toFixed(3)} (v5 form).`;
  $('coverage-note').textContent =
    `P10–P90 covers ${pct(D.coverage.wf90, 1)} of walk-forward and ${pct(D.coverage.loo90, 1)} of `
    + `leave-one-out residuals vs 80% stated; the expanding check (each fold banded only from earlier `
    + `folds) covers ${pct(D.coverage.conf90, 1)}. P25–P75: ${pct(D.coverage.wf25, 1)} vs 50%. Within ×3: `
    + `${pct(D.coverage.wfIn3, 0)} of walk-forward predictions. Bootstrap: ${D.kpi.top10Kept.toFixed(1)} of the `
    + `top 10 survive a typical refit; median rank shift ±${Math.round(D.kpi.medianShift)}.`;
  $('mult100').textContent = D.fit.multAt100M.toFixed(2);
  $('catrange').textContent = '×' + D.fit.catRange[0].toFixed(2) + ' to ×' + D.fit.catRange[1].toFixed(2);
  $('foot-sens').textContent =
    `Sensitivity: halving the drop share leaves ${K.halfDropFarm} FARM; a 26-week horizon leaves ${K.longFarm} FARM.`;
}

function renderHeadline() {
  const top = board.filter((r) => r.verdict === 'FARM')
    .sort((a, b) => b.perHour - a.perHour).slice(0, 6);
  $('headline').innerHTML = top.length ? top.map((r) =>
    `<div class="hcard" data-slug="${esc(r.slug)}" tabindex="0">`
    + `<div class="nm">#${r.rank} ${esc(r.name)} <span class="verdict v-FARM">FARM</span></div>`
    + `<div class="net">${money(r.perHour)}/h net</div>`
    + `<div class="meta">drop ${money(r.drop)} + yield ${money(r.yieldUsd)} − fees ${money(r.fees)}`
    + ` − capital ${money(r.capitalCost)} = ${money(r.net - r.capitalCost)} over ${r.hours.toFixed(1)} h`
    + ` · odds ${pct(r.oddsEff)} · implied ${moneyShort(r.implied)}</div></div>`).join('')
    : '<p class="note">No plan clears the FARM bar under this scenario. Lower the bar or raise the drop share.</p>';
  for (const el of document.querySelectorAll('.hcard')) {
    el.addEventListener('click', () => selectProtocol(el.dataset.slug, true));
  }
}

function renderCounts() {
  const f = board.filter((r) => r.verdict === 'FARM').length;
  const m = board.filter((r) => r.verdict === 'MARGINAL').length;
  const s = board.filter((r) => r.verdict === 'SKIP').length;
  $('verdict-counts').textContent =
    `Under this scenario: ${f} FARM · ${m} MARGINAL · ${s} SKIP (of ${board.length} ranked). `
    + `Total implied value ${moneyShort(board.reduce((a, r) => a + r.implied, 0))}.`;
  $('o-ticket').textContent = money(scen.ticket);
  $('o-drop').textContent = (scen.dropShare * 100).toFixed(1) + '%';
  $('o-weeks').textContent = scen.weeks + ' wk';
  $('o-bar').textContent = money(scen.bar) + '/h';
  $('o-odds').textContent = Math.round(scen.oddsScale * 100) + '%';
  for (const el of document.querySelectorAll('.sc-ticket')) el.textContent = money(scen.ticket);
  for (const el of document.querySelectorAll('.sc-weeks')) el.textContent = scen.weeks;
  for (const el of document.querySelectorAll('.sc-drop')) el.textContent = (scen.dropShare * 100).toFixed(1) + '%';
  for (const el of document.querySelectorAll('.sc-bar')) el.textContent = money(scen.bar);
}

function filteredRows() {
  const q = $('f-search').value.trim().toLowerCase();
  const cat = $('f-cat').value, verdict = $('f-verdict').value;
  const watchOnly = $('f-watch').checked;
  const rows = board.filter((r) =>
    (!q || r.name.toLowerCase().includes(q) || r.slug.includes(q))
    && (!cat || r.cat === cat) && (!verdict || r.verdict === verdict)
    && (!watchOnly || r.watch));
  rows.sort((a, b) => {
    const d = sortKey === 'name' ? (a.name < b.name ? -1 : 1) : a[sortKey] - b[sortKey];
    return d * sortDir || (a.rank - b.rank);
  });
  return rows;
}

function renderBoard() {
  const rows = filteredRows();
  $('board-body').innerHTML = rows.map((r) => {
    const pin = pinned.includes(r.slug);
    return `<tr data-slug="${esc(r.slug)}" class="${selected === r.slug ? 'sel' : ''}"><td>${r.rank}</td>`
      + `<td><span class="pname">${esc(r.name)}</span>${r.watch ? '<span class="wl">watchlist</span>' : ''}`
      + `${r.kin ? '<span class="kin">family token on record</span>' : ''}<br><span class="pslug">${esc(r.slug)} · ${esc(r.cat)}</span></td>`
      + `<td>${moneyShort(r.implied)}</td><td>${moneyShort(r.lo10)} – ${moneyShort(r.hi90)}</td>`
      + `<td>${pct(r.oddsEff)}</td><td>×${r.multiple.toFixed(2)}</td><td>${moneyShort(r.tvl)}</td>`
      + `<td>${money(r.perHour)}/h</td><td><span class="verdict v-${r.verdict}">${r.verdict}</span></td>`
      + `<td>${r.rankLo}–${r.rankHi}</td>`
      + `<td><button type="button" class="pin ${pin ? 'on' : ''}" data-pin="${esc(r.slug)}">${pin ? 'pinned' : 'pin'}</button></td></tr>`;
  }).join('');
  $('board-count').textContent = rows.length === board.length
    ? board.length : `${rows.length} of ${board.length}`;
  for (const tr of document.querySelectorAll('#board-body tr')) {
    tr.addEventListener('click', (e) => {
      if (e.target.dataset.pin) return;
      selectProtocol(tr.dataset.slug, true);
    });
  }
  for (const btn of document.querySelectorAll('[data-pin]')) {
    btn.addEventListener('click', () => togglePin(btn.dataset.pin));
  }
}

function togglePin(slug) {
  const at = pinned.indexOf(slug);
  if (at >= 0) pinned.splice(at, 1);
  else {
    if (pinned.length >= 3) pinned.shift();
    pinned.push(slug);
  }
  renderBoard(); renderCompare();
}

function waterfallHtml(r) {
  const parts = [
    ['Expected drop', r.drop, 'pos'], ['Yield on parked capital', r.yieldUsd, 'pos'],
    ['Fees and gas', -r.fees, 'neg'], ['Capital cost (4%/yr)', -r.capitalCost, 'neg'],
    ['Net after capital', r.net - r.capitalCost, 'netbar'],
  ];
  const max = Math.max(...parts.map((p) => Math.abs(p[1])), 1);
  return '<div class="wf">' + parts.map((p) =>
    `<div class="wf-row"><span class="lab">${esc(p[0])}</span><span class="wf-track">`
    + `<span class="wf-bar ${p[2]}" style="width:${(Math.abs(p[1]) / max * 100).toFixed(1)}%"></span></span>`
    + `<span class="amt">${p[1] < 0 ? '−' : ''}${money(Math.abs(p[1]))}</span></div>`).join('')
    + `<div class="wf-row"><span class="lab">Per hour (${r.hours.toFixed(1)} h)</span>`
    + `<span class="wf-track"></span><span class="amt">${money(r.perHour)}/h</span></div></div>`;
}

function kv(k, v) { return `<div class="kv"><span>${esc(k)}</span><b>${v}</b></div>`; }

function detailHtml(r) {
  const F = D.fit, st = D.oddsFit.stats, b = D.oddsFit.betaZ;
  const sizeF = Math.exp(F.slope * r.z + F.quad * r.z * r.z);
  const growthF = Math.exp(F.growthBeta * (r.growth / F.gSd));
  const catF = r.catBeta === null ? 1 : Math.exp(r.catBeta);
  const listed = r.listedNull
    ? 'not listed (median age used)' : r.age.toFixed(2) + ' years listed';
  const why = [
    ['TVL', money(r.tvl)], ['Size-curve factor', '×' + sizeF.toFixed(2)],
    ['Growth factor (7d ' + pct(r.growth) + ')', '×' + growthF.toFixed(2)],
    ['Category factor (' + esc(r.cat) + ')', '×' + catF.toFixed(2)],
    ['Fitted multiple', '×' + r.multiple.toFixed(2)],
    ['Value if a token launches', money(r.ifIt)],
    ['Implied value (× odds)', money(r.implied)],
    ['P25–P75 range', moneyShort(r.lo25) + ' – ' + moneyShort(r.hi75)],
    ['P10–P90 range', moneyShort(r.lo10) + ' – ' + moneyShort(r.hi90)],
    ['Bootstrap rank range', r.rankLo + '–' + r.rankHi],
    ['Chains', esc(D.chains[r.primIdx]) + (r.chainCount > 1 ? ` + ${r.chainCount - 1} more` : '')],
    ['Listed', listed],
  ];
  if (r.watch) why.push(['Watchlist', 'yes — at or above the $50M floor']);
  if (r.kin) why.push(['Family', 'a same-stem protocol records a token']);
  const oddsRows = [
    ['Base (intercept)', b[0].toFixed(3)], ['Age term', (b[1] * r.ageZ).toFixed(3)],
    ['Size terms', (b[2] * r.t + b[3] * r.t * r.t).toFixed(3)],
    ['Growth term', (b[4] * r.growthZ).toFixed(3)],
    ['Family-size term (count 1)', (b[5] * r.fsZ).toFixed(3)],
    ['First-token term (count ' + r.ftCount + ')', (b[6] * r.ftZ).toFixed(3)],
    ['Family effect', r.famEff === null ? '0.000' : r.famEff.toFixed(3)],
    ['Category effect', r.catEff === null ? '0.000' : r.catEff.toFixed(3)],
    ['Token odds', pct(r.odds, 1)],
  ];
  return `
  <div class="dgrid">
    <div>
      <h3>Why this value</h3>
      ${why.map((p) => kv(p[0], p[1])).join('')}
    </div>
    <div>
      <h3>Token odds breakdown</h3>
      ${oddsRows.map((p) => kv(p[0], p[1])).join('')}
      <p class="note">Log-odds contributions sum to the odds. Family-size count is 1
      for every target, so that term shifts all targets together; first-token counts
      (1, 2, 3) separate them. Coefficients: family size ${D.oddsFit.fsCoef.v.toFixed(2)}
      ± ${D.oddsFit.fsCoef.se.toFixed(2)} per log unit; first-token
      ${D.oddsFit.ftCoef.v.toFixed(2)} ± ${D.oddsFit.ftCoef.se.toFixed(2)}.</p>
      <h3>Net waterfall</h3>
      ${waterfallHtml(r)}
      <p class="note">Verdict <span class="verdict v-${r.verdict}">${r.verdict}</span>
      under the current scenario. Expected drop is pro-rata: ticket/TVL × drop
      share × if-it-launches value × odds.</p>
    </div>
    <div><h3>Farm plan — 8 steps, costed</h3>
      <ol class="steps">${r.plan.map((s) => `<li>${esc(s.text)}<br><span class="step-meta">fee ${money(s.fee)} · ${s.hours.toFixed(2)} h</span></li>`).join('')}</ol>
      ${kv('Total fees and gas', money(r.fees))}${kv('Total hours', r.hours.toFixed(2) + ' h')}
    </div></div>`;
}

function selectProtocol(slug, scroll) {
  selected = slug;
  const r = bySlug.get(slug);
  if (!r) return;
  $('detail-section').hidden = false;
  $('detail-title').textContent = detailTitle(r);
  $('detail').innerHTML = detailHtml(r);
  renderBoard();
  if (location.hash !== '#detail/' + slug) {
    history.replaceState(null, '', '#detail/' + slug);
  }
  if (scroll) $('detail-section').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function renderCompare() {
  const sec = $('compare-section');
  if (!pinned.length) { sec.hidden = true; return; }
  sec.hidden = false;
  $('compare').innerHTML = pinned.map((slug) => {
    const r = bySlug.get(slug);
    const rows = [
      ['Implied value', money(r.implied)],
      ['P10–P90 range', moneyShort(r.lo10) + ' – ' + moneyShort(r.hi90)],
      ['Rank range (bootstrap)', r.rankLo + '–' + r.rankHi],
      ['Token odds', pct(r.oddsEff)],
      ['Multiple if launches', '×' + r.multiple.toFixed(2)],
      ['Verdict', r.verdict], ['Net per hour', money(r.perHour) + '/h'],
      ['Fees / hours', money(r.fees) + ' · ' + r.hours.toFixed(1) + ' h'],
    ];
    return `<div class="ccard"><h3>#${r.rank} ${esc(r.name)}</h3>`
      + rows.map((p) => kv(p[0], p[1])).join('') + waterfallHtml(r)
      + `<p class="note">${r.plan.length} farm steps; first: ${esc(r.plan[1].text)}</p></div>`;
  }).join('');
}

function renderTests() {
  const tag = (kept) => `<span class="tag ${kept ? 'tag-kept' : 'tag-drop'}">${kept ? 'SHIPPED' : 'not shipped'}</span>`;
  $('vtests').querySelector('tbody').innerHTML = D.vTests.map((t) =>
    `<tr><td>${esc(t[0])}</td><td>×${t[1].toFixed(3)}</td><td>×${t[2].toFixed(3)}</td>`
    + `<td>${pct(t[3], 0)} / ${pct(t[4], 0)}</td><td>${tag(t[5])}</td><td>${esc(t[6])}</td></tr>`).join('');
  $('otests').querySelector('tbody').innerHTML = D.oTests.map((t) =>
    `<tr><td>${esc(t[0])}</td><td>${t[1].toFixed(4)}</td><td>${t[2].toFixed(4)}</td>`
    + `<td>${t[3].toFixed(3)} / ${t[4].toFixed(3)}</td><td>${t[5].toFixed(4)}</td>`
    + `<td>${tag(t[6])}</td><td>${esc(t[7])}</td></tr>`).join('');
}

function download(name, text, type) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

function exportRows() {
  return board.map((r) => ({
    rank: r.rank, slug: r.slug, name: r.name, category: r.cat,
    primary_chain: D.chains[r.primIdx], chain_count: r.chainCount, tvl_usd: r.tvl,
    implied_value_usd: Math.round(r.implied),
    range_p10_p90_usd: [Math.round(r.lo10), Math.round(r.hi90)],
    rank_range_p10_p90: [r.rankLo, r.rankHi],
    multiple: r.multiple, odds: r.oddsEff, if_it_launches_usd: Math.round(r.ifIt),
    verdict: r.verdict, expected_drop_usd: r.drop, yield_usd: r.yieldUsd,
    fees_usd: r.fees, capital_cost_usd: r.capitalCost, hours: r.hours,
    net_per_hour_usd: r.perHour, watchlist: r.watch,
    farm_steps: r.plan.map((s) => s.text),
  }));
}

function exportCsv() {
  const cols = ['rank', 'slug', 'name', 'category', 'tvl_usd', 'implied_value_usd', 'multiple',
    'odds', 'verdict', 'net_per_hour_usd', 'expected_drop_usd', 'yield_usd', 'fees_usd',
    'capital_cost_usd', 'hours', 'watchlist', 'farm_steps'];
  const cell = (v) => {
    const s = Array.isArray(v) ? v.join(' | ') : String(v);
    return /[",\n]/.test(s) ? '"' + s.replaceAll('"', '""') + '"' : s;
  };
  const text = [cols.join(',')].concat(exportRows().map((r) => cols.map((c) => cell(r[c])).join(','))).join('\n') + '\n';
  download('token-radar-v6-board.csv', text, 'text/csv');
}

function exportJson() {
  download('token-radar-v6-board.json', JSON.stringify({
    title: 'Token Launch Radar v6', as_of: D.asOf,
    scenario: { ...scen, capitalRate: D.scenario.capitalRate },
    checksum: D.kpi.checksum, rows: exportRows(),
  }, null, 1) + '\n', 'application/json');
}

function rerender() {
  board = computeBoard(scen);
  bySlug.clear();
  for (const r of board) bySlug.set(r.slug, r);
  renderCounts(); renderHeadline(); renderBoard(); renderCompare();
  if (selected && bySlug.has(selected)) {
    const r = bySlug.get(selected);
    $('detail-title').textContent = detailTitle(r);
    $('detail').innerHTML = detailHtml(r);
  }
}
const detailTitle = (r) => `#${r.rank} ${r.name} — ${r.verdict} at ${money(r.perHour)}/h`;

function init() {
  $('sub-ranked').textContent = D.kpi.ranked;
  $('sub-asof').textContent = D.asOf;
  $('foot-asof').textContent = D.asOf;
  $('foot-checksum').textContent = D.kpi.checksum;
  $('f-cat').innerHTML += D.cats.map((c) => `<option>${esc(c)}</option>`).join('');
  verifyChecksum();
  renderLedger(); renderEvidence(); renderTests();
  renderCounts(); renderHeadline(); renderBoard();
  const slider = (id, fn) => $(id).addEventListener('input', (e) => { fn(parseFloat(e.target.value)); rerender(); });
  slider('s-ticket', (v) => { scen.ticket = v; });
  slider('s-drop', (v) => { scen.dropShare = v / 100; });
  slider('s-weeks', (v) => { scen.weeks = v; });
  slider('s-bar', (v) => { scen.bar = v; });
  slider('s-odds', (v) => { scen.oddsScale = v / 100; });
  for (const id of ['f-search', 'f-cat', 'f-verdict', 'f-watch']) {
    $(id).addEventListener('input', renderBoard);
  }
  for (const th of document.querySelectorAll('th[data-sort]')) {
    th.addEventListener('click', () => {
      const k = th.dataset.sort;
      if (sortKey === k) sortDir = -sortDir; else { sortKey = k; sortDir = k === 'rank' || k === 'name' ? 1 : -1; }
      renderBoard();
    });
  }
  $('btn-csv').addEventListener('click', exportCsv);
  $('btn-json').addEventListener('click', exportJson);
  const hash = location.hash;
  if (hash.startsWith('#detail/')) {
    selectProtocol(hash.slice(8), false);
  } else if (hash === '#farm' || hash === '#shot-farm') {
    $('f-verdict').value = 'FARM';
    sortKey = 'perHour'; sortDir = -1;
    renderBoard();
    document.querySelector('#board').scrollIntoView();
  } else if (hash === '#shot-detail') {
    selectProtocol(board[0].slug, false);
    $('detail-section').scrollIntoView();
  }
}

init();
