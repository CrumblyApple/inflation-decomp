"""Run build to chart from raw files saved the way `infl fetch` saves them."""

from dataclasses import replace

import pandas as pd

from infl import fetch, pipeline, sensitivity
from infl.config import Paths, load_config, load_events


def test_stages_run_from_raw_files(synthetic_panel, tmp_path):
    panel, _ = synthetic_panel
    wide, meta = {}, []
    for category, g in panel.groupby("category"):
        for col, measure in {"real": "Chain volume measures", "nominal": "Current prices"}.items():
            sid = f"A{len(meta)}"
            wide[sid] = g.set_index(g["date"].astype(str))[col]
            meta.append(
                {
                    "Data Item Description": f"{category}: {measure} ;",
                    "Series Type": "Seasonally Adjusted",
                    "Series ID": sid,
                }
            )
    paths = Paths(tmp_path / "raw", tmp_path / "processed", tmp_path / "outputs")
    cfg = replace(load_config("config/baseline.yaml"), paths=paths)
    paths.raw.mkdir()
    for day in ("2026-12-02", "2027-01-01"):
        pd.DataFrame(wide).to_parquet(paths.raw / f"hfce_{day}.parquet")
        pd.DataFrame(meta).to_parquet(paths.raw / f"hfce_meta_{day}.parquet")

    assert sensitivity.policy_rate(cfg, us=False) is None
    rate = pd.DataFrame({"cash_rate": 4.0}, index=wide["A0"].index)
    rate.to_parquet(paths.raw / "cash_rate_2027-01-01.parquet")
    assert sensitivity.policy_rate(cfg, us=False).name == "RBA cash rate"

    assert fetch.latest(paths.raw, "hfce").name == "hfce_2027-01-01.parquet"
    assert fetch.latest(paths.raw, "hfce_meta").name == "hfce_meta_2027-01-01.parquet"
    pipeline.run_build(cfg)
    pipeline.run_decompose(cfg)
    assert pipeline.run_benchmark(cfg)["rmse"].notna().all()
    assert pipeline.run_chart(cfg).exists()
    marked = pipeline.run_chart(cfg, events=load_events("australia"))
    assert marked.name == "headline_events.png" and marked.exists()
    assert (sensitivity.run_sensitivity(cfg)["runs"] == 18).all()
    assert (paths.outputs / "sensitivity_baseline.csv").exists()
    assert (paths.outputs / "figures" / "sensitivity_baseline.png").exists()
    assert (paths.outputs / "figures" / "demand_supply_baseline.png").exists()
