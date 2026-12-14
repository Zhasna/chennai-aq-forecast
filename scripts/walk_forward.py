"""Expanding-window walk-forward evaluation: many small test blocks, not one 57-row test."""
from pathlib import Path

import pandas as pd
from xgboost import XGBRegressor

from aqforecast.evaluate import mae, rmse
from aqforecast.features import make_dataset

ROOT = Path(__file__).resolve().parents[1]
STATIONS = ["manali_village", "perungudi"]
FIRST_TEST = "2025-11-01"
BLOCK_DAYS = 28
MIN_TRAIN, MIN_TEST = 100, 5

PARAMS = dict(n_estimators=150, learning_rate=0.05, max_depth=2, min_child_weight=10,
              subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, random_state=42)


def run_station(name):
    daily = pd.read_parquet(ROOT / "data" / "processed" / f"{name}_daily.parquet")
    X, y = make_dataset(daily)
    X = X.drop(columns=["dow"])

    start = pd.Timestamp(FIRST_TEST, tz="Asia/Kolkata")
    parts, fold = [], 0
    while start <= X.index.max():
        end = start + pd.Timedelta(days=BLOCK_DAYS)
        tr = X.index < start                      # only information available at forecast time
        te = (X.index >= start) & (X.index < end)
        if tr.sum() >= MIN_TRAIN and te.sum() >= MIN_TEST:
            direct = XGBRegressor(**PARAMS).fit(X[tr], y[tr])
            resid = XGBRegressor(**PARAMS).fit(X[tr], y[tr] - X.loc[tr, "lag_0"])
            Xt = X[te]
            parts.append(pd.DataFrame({
                "fold": fold,
                "actual": y[te],
                "persistence": Xt["lag_0"],
                "roll_mean_3": Xt["roll_mean_3"].fillna(Xt["lag_0"]),
                "xgb_direct": direct.predict(Xt),
                "xgb_residual": resid.predict(Xt) + Xt["lag_0"],
            }))
            fold += 1
        start = end
    return pd.concat(parts)


def main():
    methods = ["persistence", "roll_mean_3", "xgb_direct", "xgb_residual"]
    for name in STATIONS:
        res = run_station(name)
        n_folds = res["fold"].nunique()
        print(f"\n{name}: {len(res)} evaluation rows in {n_folds} folds")
        print(f"  {'method':<14}{'MAE':>7}{'RMSE':>8}{'skill':>8}{'folds won':>11}")
        base_mae = mae(res.actual, res.persistence)
        base_fold = res.groupby("fold").apply(lambda g: mae(g.actual, g.persistence))
        for m in methods:
            fold_mae = res.groupby("fold").apply(lambda g, m=m: mae(g.actual, g[m]))
            won = int((fold_mae < base_fold).sum()) if m != "persistence" else "-"
            print(f"  {m:<14}{mae(res.actual, res[m]):>7.2f}{rmse(res.actual, res[m]):>8.2f}"
                  f"{1 - mae(res.actual, res[m]) / base_mae:>+8.1%}{won!s:>11}")


if __name__ == "__main__":
    main()