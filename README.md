# Demand or supply? Decomposing Australia's 2026 inflation rebound

Is the inflation pickup that took the RBA cash rate to 4.85% driven by too much
spending, which rate hikes fix, or by constrained supply, which they fix slowly
and at a higher cost?

This repo splits Australian household consumption inflation into **demand-driven**,
**supply-driven** and **ambiguous** parts every quarter. It adapts
[Shapiro (2022, SF Fed)](https://www.frbsf.org/research-and-insights/publications/working-papers/2022/10/decomposing-supply-and-demand-driven-inflation/)
to ABS national accounts data, drawing on the
[RBA's June 2023 estimate](https://www.rba.gov.au/publications/bulletin/2023/jun/estimating-the-relative-contributions-of-supply-and-demand-drivers-to-inflation-in-australia.html),
and runs through 2026. It is not a replication of the RBA model: see [Limitations](#limitations).

![Headline chart](outputs/figures/headline.png)

*Findings go here once the baseline run is complete.*

## Method in brief

1. For each household consumption category in ABS 5206.0, take the implicit price
   deflator (price) and the chain volume measure (quantity), seasonally adjusted.
2. Fit a bivariate VAR in quarterly log changes (4 lags) on the previous 48 quarters
   and forecast the next one. The forecast error, divided by its standard error, is the surprise.
   No label uses later quarters, but the data are today's revised figures, not first releases.
3. Same-sign price and quantity surprises mean demand; opposite signs mean supply.
   Surprises within 0.32 standard errors of zero are labelled ambiguous.
4. Weight each category's inflation by its previous-quarter spending share and add up by label.

All settings live in [`config/baseline.yaml`](config/baseline.yaml). Robustness runs
in [`config/robustness/`](config/robustness/) change one setting each.

## Quick start

```bash
uv sync                    # install Python 3.12 environment and packages
uv run infl fetch          # download ABS 5206.0 and the RBA cash rate
uv run infl inspect        # check the categories and series IDs
uv run infl all --skip-fetch
```

Outputs:

| File | Contents |
| --- | --- |
| `data/processed/panel_<run>.parquet` | Category-by-quarter prices, quantities, inflation and weights |
| `data/processed/decomposition_<run>.parquet` | Residuals, labels and settings for every category and quarter |
| `data/processed/headline_<run>.parquet` | Quarterly and year-ended demand, supply and ambiguous contributions |
| `outputs/benchmark_<run>.csv` | Random-walk and AR(4) forecast errors over the test period |
| `outputs/figures/headline.png` | The headline chart |

Run a robustness variant with `uv run infl all --skip-fetch -c config/robustness/kappa_0p0.yaml`.

## Sensitivity to settings

```bash
uv run infl sensitivity                # after `infl build`
uv run infl sensitivity --us           # same check on the data saved by `infl validate-us`
```

This reruns the decomposition at 18 settings (2, 3 or 4 lags; windows of 40, 48 or 60 quarters;
cutoffs of 0.1 or 0.32). For each quarter it reports the range of results and how many runs have
demand or supply ahead. The runs share the same data, so agreement means the answer does not
hinge on the settings, not that it is certain. On US data, when all 18 runs agreed, they matched
the SF Fed on which side leads in 41 of 50 quarters. It writes `outputs/sensitivity_<run>.csv`
(summary), `outputs/sensitivity_<run>_runs.csv` (every run) and
two charts in `outputs/figures/`: `sensitivity_<run>.png` (demand minus supply) and
`demand_supply_<run>.png` (the two separately, above the RBA cash rate or US federal funds rate).

## Marking major shocks

Add `--events` to `infl chart`, `infl all`, `infl sensitivity` or `infl validate-us` to mark shocks
such as COVID-19 on the charts. These are saved separately, with names ending in `_events.png`.
Edit the list in [`config/events.yaml`](config/events.yaml). Markers give context only: they do not
show that an event caused a move in inflation.

## Validation on US data

```bash
uv run infl validate-us                # add --skip-fetch to reuse saved downloads
```

This runs the same method on US consumption data and compares it with the split the
[SF Fed publishes](https://www.frbsf.org/research-and-insights/data-and-indicators/supply-and-demand-driven-pce-inflation/),
at ambiguity cutoffs of 0, 0.1 and the configured value. It writes `outputs/validation_us.csv`
(scores), `outputs/validation_us_quarters.csv` (the quarterly figures behind them) and
`outputs/figures/validation_us.png`.

Results on 2027-01-02, year-ended percentage points, averaged over 1999Q1 to 2026Q3:

| | Demand | Supply | Ambiguous | Correlation of demand minus supply with SF Fed |
| --- | --- | --- | --- | --- |
| SF Fed | 0.75 | 1.03 | 0.44 | |
| This method, cutoff 0.1 | 0.75 | 1.08 | 0.37 | 0.46 |
| This method, cutoff 0.32 (baseline) | 0.52 | 0.70 | 0.98 | 0.41 |

The average split is close at a cutoff of 0.1, but the balance between demand and supply in a
given quarter is only loosely matched at any cutoff, and it changes with the lag and window
settings. Treat single-quarter splits with caution. [`ISSUES.md`](ISSUES.md) has the details.

## Largest drivers of demand and supply inflation (US)

```bash
uv run infl drivers                          # latest month; needs the download from `forecast-fetch`
uv run infl drivers --reuse --month 2022-06  # rank another month from the saved results
```

This ranks 131 spending categories by how much each adds to year-ended demand and supply inflation, averaged
over the 18 monthly settings. It saves `drivers_us_<month>.png` (top 10 on each side, with the range across
settings) and `drivers_us_history.png` (15 broad groups since 2000) in `outputs/figures/`. Ambiguous price
moves are not shown, so a category can matter for inflation and still be missing from both sides.

## Forecasting US rate moves

```bash
uv run infl forecast-fetch         # about 4 minutes the first time
uv run infl forecast-data          # about 1 minute; add --reuse-split to skip the split
uv run infl forecast-benchmarks    # no change, and a one-year Treasury yield rule
uv run infl forecast-models        # about 6 minutes, using 10 processor cores
```

This is a test bed for forecasting the federal funds target 3 and 12 months ahead. Each forecast uses
only what was known on that date, except that the demand/supply split uses today's revised spending
data. Settings are in [`config/forecast_us.yaml`](config/forecast_us.yaml). The
[proposal](report/forecast_proposal.md) explains the design and the results so far.

`forecast-models` runs a random forest, ridge and boosting with and without the split. On 2027-01-02 no model
clearly beat the yield rule on the size of moves, and adding the split gave no dependable gain.

`uv run infl forecast-chart` draws the results of `forecast-models` and the newest live forecast in
`outputs/figures/`: `forecast_us_history.png`, `forecast_us_scores.png` and `forecast_us_latest.png`.

### Live record

```bash
uv run infl forecast-record        # once a month, soon after the BEA's monthly spending release
git add record && git commit -m "Record live forecast"
```

This downloads the latest data, saves 3-month forecasts to `record/forecast_us_live.csv`, and scores earlier
ones once their outcome is known. Running it twice for the same month changes nothing. Changing anything in
`config/forecast_us.yaml` needs a new record file, so one record never mixes two methods.

## Repository layout

```
config/          run settings (baseline and robustness variants)
src/infl/        fetch, build, var, classify, aggregate, benchmark, charts, cli, validate_us, sensitivity,
                 us_monthly, forecast, forecast_data, backtest, models, live,
                 forecast_charts, drivers
record/          live forecasts, added to each month and never edited
tests/           unit tests and a simulated-shock recovery test
notebooks/       exploration only
report/          Quarto write-up
```

## Tests

```bash
uv run pytest
```

`tests/test_synthetic.py` simulates categories hit by known demand and supply shocks
and checks that the method labels at least 80% of signed quarters correctly.

## Limitations

- About 17 quarterly categories, against 129 monthly categories in the US work, so labels are noisier.
- The RBA used CPI prices, log levels with time trends, and lags chosen by Hannan-Quinn. This repo
  uses consumption deflators, log changes and 4 lags, so its numbers will not match the RBA's.
- The sign rule identifies "at least a demand (or supply) shock", not structural causes.
- Electricity rebates (2023 to 2026) and COVID quarters distort some series. See the robustness configs.
- ABS revises national accounts every quarter. Raw downloads are kept with their date.

## Data

Australian Bureau of Statistics, *Australian National Accounts: National Income,
Expenditure and Product* (5206.0), and Reserve Bank of Australia cash rate data,
downloaded with [`readabs`](https://pypi.org/project/readabs/). ABS material is
licensed under CC BY 4.0. The US check uses Bureau of Economic Analysis national accounts data
and the Federal Reserve Bank of San Francisco's supply- and demand-driven PCE inflation data.
