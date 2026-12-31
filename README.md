# Demand or supply? Decomposing Australia's 2026 inflation rebound

Is the inflation pickup that took the RBA cash rate to 4.85% driven by too much
spending, which rate hikes fix, or by constrained supply, which they fix slowly
and at a higher cost?

This repo splits Australian household consumption inflation into **demand-driven**,
**supply-driven** and **ambiguous** parts every quarter. It adapts
[Shapiro (2022, SF Fed)](https://www.frbsf.org/research-and-insights/publications/working-papers/2022/10/decomposing-supply-and-demand-driven-inflation/)
to ABS national accounts data. It reproduces the
[RBA's June 2023 estimate](https://www.rba.gov.au/publications/bulletin/2023/jun/estimating-the-relative-contributions-of-supply-and-demand-drivers-to-inflation-in-australia.html),
then extends it through 2026.

![Headline chart](outputs/figures/headline.png)

*Findings go here once the baseline run is complete.*

## Method in brief

1. For each household consumption category in ABS 5206.0, take the implicit price
   deflator (price) and the chain volume measure (quantity), seasonally adjusted.
2. Fit a bivariate VAR in quarterly log changes (4 lags) on a rolling 48-quarter window.
   Keep only the final quarter's residuals, so every label uses real-time information.
3. Same-sign price and quantity surprises mean demand; opposite signs mean supply.
   Surprises within 0.32 standard deviations of zero are labelled ambiguous.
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

## Repository layout

```
config/          run settings (baseline and robustness variants)
src/infl/        fetch, build, var, classify, aggregate, benchmark, charts, cli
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
- The sign rule identifies "at least a demand (or supply) shock", not structural causes.
- Electricity rebates (2023 to 2026) and COVID quarters distort some series. See the robustness configs.
- ABS revises national accounts every quarter. Raw downloads are kept with their date.

## Data

Australian Bureau of Statistics, *Australian National Accounts: National Income,
Expenditure and Product* (5206.0), and Reserve Bank of Australia cash rate data,
downloaded with [`readabs`](https://pypi.org/project/readabs/). ABS material is
licensed under CC BY 4.0.
