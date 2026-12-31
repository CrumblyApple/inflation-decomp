# Setting up the repository

These steps take about 30 minutes the first time. Commands are for macOS or Linux;
Windows differences are noted.

## 1. Install the tools

| Tool | Why | Install |
| --- | --- | --- |
| Git | Version control | macOS: `xcode-select --install`. Windows: [git-scm.com](https://git-scm.com/download/win) |
| uv | Installs Python 3.12 and the packages | macOS/Linux: `curl -LsSf https://astral.sh/uv/install.sh \| sh`. Windows (PowerShell): `powershell -c "irm https://astral.sh/uv/install.ps1 \| iex"` |
| VS Code (optional) | Editor | [code.visualstudio.com](https://code.visualstudio.com), then add the Python and Ruff extensions |
| Quarto (week 5) | Renders the write-up | [quarto.org](https://quarto.org/docs/get-started/) |

Check they work:

```bash
git --version
uv --version
```

You do not need to install Python yourself. `uv` downloads Python 3.12 for this project.

## 2. Create the GitHub repository

1. On GitHub, click **New repository**.
2. Name it `aus-inflation-drivers`, set it to **Public**, and leave every "Initialize" box
   unticked (no README, no .gitignore, no licence). The files below provide them.
3. Copy the repository URL, for example `https://github.com/<you>/aus-inflation-drivers.git`.

## 3. Put the base files in a folder

Download the base files into a new folder called `aus-inflation-drivers`, keeping the
folder structure:

```
aus-inflation-drivers/
├── .github/workflows/ci.yml
├── .gitignore
├── .pre-commit-config.yaml
├── README.md
├── SETUP.md
├── pyproject.toml
├── uv.lock
├── config/baseline.yaml
├── config/robustness/*.yaml
├── src/infl/*.py
├── tests/*.py
├── notebooks/.gitkeep
├── outputs/figures/.gitkeep
└── report/writeup.qmd
```

Files that start with a dot are hidden by default. On macOS press Cmd+Shift+. in Finder
to see them.

## 4. Install the environment and run the tests

```bash
cd aus-inflation-drivers
uv sync                  # creates .venv with Python 3.12 and every package
uv run pytest            # 8 tests, all should pass in a few seconds
uv run infl --help       # lists the commands
```

The tests use simulated data, so they pass before any ABS data is downloaded.

## 5. Turn on the code checks

```bash
uv run pre-commit install    # runs ruff on every commit
uv run pre-commit run --all-files
```

## 6. First commit and push

```bash
git init -b main
git add .
git commit -m "Project skeleton: data pipeline, rolling VAR, tests and CI"
git remote add origin https://github.com/<you>/aus-inflation-drivers.git
git push -u origin main
```

On GitHub, open the **Actions** tab. The CI workflow runs lint and tests on every push,
and should show a green tick within a couple of minutes.

## 7. First data run (week 1)

```bash
uv run infl fetch        # downloads ABS 5206.0 and the RBA cash rate to data/raw/
uv run infl inspect      # prints each category with its two series IDs
```

Check the `inspect` output against the household final consumption table in the
[ABS national accounts release](https://www.abs.gov.au/statistics/economy/national-accounts/australian-national-accounts-national-income-expenditure-and-product/latest-release):

- There should be about 17 categories, each with a `nominal` (current prices) and a
  `real` (chain volume measures) series ID.
- No totals should appear.
- If a category is missing, the ABS may word its description differently from the
  pattern in `src/infl/build.py` (`MEASURE_PATTERN`). Adjust the pattern and re-run.

Then run the rest of the pipeline:

```bash
uv run infl build        # validates the panel; fails loudly if a series looks wrong
uv run infl decompose
uv run infl benchmark
uv run infl chart        # writes outputs/figures/headline.png
```

The `data/` folder is git-ignored, so only code, config and the headline chart are committed.

## 8. Day-to-day workflow

- Create a branch for each piece of work: `git switch -c week2-var`.
- Explore in `notebooks/`, then move anything you keep into `src/infl/` with a test.
- Change settings in a config file, never in the code.
- Commit small steps with clear messages, push, and merge once CI is green.
