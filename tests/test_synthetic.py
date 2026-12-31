"""The method should recover shocks it was built to find."""

from infl.config import Config
from infl.pipeline import decompose_panel


def test_recovers_simulated_shocks(synthetic_panel):
    panel, truth = synthetic_panel
    labelled, contrib = decompose_panel(panel, Config())
    merged = labelled.merge(truth, on=["date", "category"])
    signed = merged[merged["label"] != "ambiguous"]
    accuracy = (signed["label"] == signed["true"]).mean()
    assert accuracy >= 0.8, f"accuracy {accuracy:.2f}"
    # Weighted parts add up to weighted category inflation every quarter.
    parts = contrib[["demand", "supply", "ambiguous"]].sum(axis=1)
    assert (parts - contrib["total"]).abs().max() < 1e-12
