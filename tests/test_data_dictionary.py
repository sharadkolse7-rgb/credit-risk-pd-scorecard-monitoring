"""Guard the data dictionary against drifting away from the generator.

If a column is added to or removed from the synthetic data, this test fails
until docs/data_dictionary.md documents it. It also pins the leakage rule:
simulation-truth, label, policy and post-origination columns must never
enter the model feature list.
"""
from pathlib import Path

from pd_scorecard.data_generation import generate_applications
from pd_scorecard.features import FEATURES

DOC = Path(__file__).resolve().parents[1] / "docs" / "data_dictionary.md"

# Columns that must never be model inputs: the answer key, the label,
# the legacy policy decision, and post-origination monitoring fields.
LEAKAGE_COLUMNS = {
    "true_pd",
    "default_12m_true",
    "default_12m",
    "approved",
    "legacy_score",
    "dpd_bucket_6m",
    "dpd_bucket_12m",
    "application_id",
    "application_month",
}


def test_every_generated_column_is_documented():
    df = generate_applications(n=200, seed=0)
    text = DOC.read_text(encoding="utf-8")
    undocumented = [c for c in df.columns if f"`{c}`" not in text]
    assert not undocumented, f"Columns missing from data dictionary: {undocumented}"


def test_no_leakage_column_is_a_model_feature():
    leaked = LEAKAGE_COLUMNS.intersection(FEATURES)
    assert not leaked, f"Leakage columns in model FEATURES: {sorted(leaked)}"
