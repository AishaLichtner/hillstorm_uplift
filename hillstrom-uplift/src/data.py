"""Load the Hillstrom e-mail dataset as one tidy DataFrame."""
import pandas as pd
from sklift.datasets import fetch_hillstrom


def load_hillstrom(data_home: str | None = None) -> pd.DataFrame:
    """Return features, treatment group and all three outcomes in one frame.

    Columns added:
      segment     - 'Mens E-Mail', 'Womens E-Mail' or 'No E-Mail'
      visit, conversion, spend - outcomes over the two weeks after the campaign
    """
    frames = {}
    for target in ("visit", "conversion", "spend"):
        d = fetch_hillstrom(target_col=target, data_home=data_home)
        frames[target] = d.target
    d = fetch_hillstrom(data_home=data_home)
    df = d.data.copy()
    df["segment"] = d.treatment
    for target, series in frames.items():
        df[target] = series.values
    return df


def binary_experiment(df: pd.DataFrame, arm: str = "Womens E-Mail") -> pd.DataFrame:
    """Keep one treatment arm plus control and add a 0/1 `treatment` column."""
    out = df[df["segment"].isin([arm, "No E-Mail"])].copy()
    out["treatment"] = (out["segment"] == arm).astype(int)
    return out.reset_index(drop=True)
