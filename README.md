# Token Launch Radar v6

[![make.fun](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/trimokunn-collab/token-launch-radar-v6/rank.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/trimokunn-collab/token-launch-radar-v6/reward.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)

Which pre-token protocols are worth farming? Token Launch Radar v6 ranks
the 198 pre-token protocols in the sealed DefiLlama snapshot (2026-11-14)
by implied value = TVL × fitted multiple × token odds, and prices an
8-step farm plan for each one — net after fees, gas and capital cost,
per hour, with the waterfall printed.

## Measured accuracy (nested tests)

Every ridge penalty is re-tuned inside each training fold, so these
numbers already include the cost of tuning. A term joins a model only
when **both** held-out tests improve.

| Model | Test | v6 | Baseline |
|---|---|---|---|
| Value (95 traded tokens) | walk-forward median miss | ×2.66 | ×5.40 flat multiple |
| Value | leave-one-out median miss | ×3.08 | ×5.00 flat |
| Odds (442 peers) | walk-forward Brier | 0.168 | 0.330 base rate |
| Odds | 10-fold Brier | 0.162 | 0.248 base rate |
| Odds | AUC 10-fold / walk-forward | 0.84 / 0.78 | 0.50 coin flip |
| P10–P90 range | coverage, stated 80% | 85% walk-forward | 78% expanding check |

New in v6: the odds model's family-size counts are taken over all peers
at every stage (validation included) with penalties retuned for that
form, plus a **first-token term** — the log count of peers sharing the
first token of a protocol's name. Together they cut walk-forward Brier
0.205 → 0.168 against the v5 form. The family-size term is constant
across all 198 ranked targets, so it recalibrates rather than reorders
them; the first-token term varies across targets and reorders them
(rank correlation 0.94 vs the v5 form). The value model is unchanged:
fit-set expansion, a Huber size curve, chain count and cubic terms all
failed the dual test, as did an odds+value blend (value weight 0.017)
and isotonic calibration. Every tested term is printed with its
numbers on the dashboard.

## How it works

- **Value if a token launches** — ridge regression of log(market cap /
  TVL) on a quadratic size curve, category effects and ridge-shrunk
  7-day growth, fitted on the snapshot's 95 traded tokens.
- **Token odds** — ridge logistic model over 442 peer protocols: age,
  size curve, growth, family size, first-token count, family effect,
  category effect.
- **Ranges** — conformal order statistics of walk-forward residuals;
  measured coverage prints next to the stated rate. Bootstrap rank
  ranges (80 refits) show how much of the order is model noise.
- **Farm economics** — each plan nets the expected drop (pro-rata by
  TVL) plus a stated yield on parked capital against per-step fees,
  gas and the ticket's capital cost, per hour; FARM pays ≥ $25/h under
  the shipped scenario. The dashboard prints the full waterfall
  (drop + yield − fees − capital cost = net) for every plan, and
  scenario sliders reprice all verdicts live.
- **Ledger** — all 758 snapshot protocols are accounted for on the
  cover: 198 ranked, 128 priced, 288 recorded without a market cap,
  144 set aside by the house rule.

The dashboard recomputes the whole board in the browser from the
coefficients in `data.js` and verifies its FNV-1a checksum against
`board.json` on the page. It offers search, category and verdict
filters, sortable columns, a detail view per protocol, a compare-3
tray, and CSV/JSON export of the full ranking with farm plans.

## Run

```sh
node main.ts --input <snapshot.json> --output <output-dir>
```

Writes `board.json`, `dashboard/` (index.html, style.css, app.js,
data.js), `screenshots/`, and `dossier.json` (makefun/dossier/v1,
built by `lib-dossier.ts`). Deterministic: two runs produce
byte-identical output. Node 22+, standard library only.

## License

MIT — see `LICENSE`.
