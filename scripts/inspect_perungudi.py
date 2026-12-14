from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
h = pd.read_parquet(ROOT / "data" / "processed" / "perungudi_hourly.parquet")["pm25"]
for a, b in [("2026-07-10", "2026-07-14"), ("2026-09-04", "2026-09-06")]:
    print(f"\n{a} to {b}")
    print(h.loc[a:b].resample("D").agg(["count", "min", "median", "max", "mean"]).round(1).to_string())