"""Baselines vs direct XGBoost vs residual XGBoost (predict change from today)."""
from pathlib import Path

import pandas as pd
from xgboost import XGBRegressor

from aqforecast.evaluate import mae, rmse
from aqforecast.features import chronological_split, make_dataset

ROOT = Path(__file__).resolve().parents[1]
STATIONS = ["manali_village", "perungudi"]
DROP = ["dow"]  # ~0 importance at Perungudi

PARAMS = dict(
    n_estimators=500, learning_rate=0.03, max_depth=2, min_child_weight=10,
    subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0,
    early_stopping_rounds=30, random_state=42,
)


def fit(Xtr, ytr, Xva, yva, residual):
    otr = Xtr["lag_0"] if residual else 0
    ova = Xva["lag_0"] if residual else 0
    m = XGBRegressor(**PARAMS)
    m.fit(Xtr, ytr - otr, eval_set=[(Xva, yva - ova)], verbose=False)
    return m


def predict(m, Xs, residual):
    return m.predict(Xs) + (Xs["lag_0"] if residual else 0)


def main():
    for name in STATIONS:
        daily = pd.read_parquet(ROOT / "data" / "processed" / f"{name}_daily.parquet")
        X, y = make_dataset(daily)
        X = X.drop(columns=DROP)
        (Xtr, ytr), (Xva, yva), (Xte, yte) = chronological_split(X, y)

        models = {
            "xgb_direct": (fit(Xtr, ytr, Xva, yva, False), False),
            "xgb_residual": (fit(Xtr, ytr, Xva, yva, True), True),
        }
        print(f"\n{name}")
        print(f"  {'method':<14}{'val MAE':>9}{'val RMSE':>10}{'test MAE':>10}{'test RMSE':>11}")
        rows = {
            "persistence": lambda Xs: Xs["lag_0"],
            "roll_mean_3": lambda Xs: Xs["roll_mean_3"].fillna(Xs["lag_0"]),
            "roll_mean_7": lambda Xs: Xs["roll_mean_7"].fillna(Xs["lag_0"]),
        }
        for k, (m, res) in models.items():
            rows[k] = lambda Xs, m=m, res=res: predict(m, Xs, res)
        for label, fn in rows.items():
            v, t = fn(Xva), fn(Xte)
            print(f"  {label:<14}{mae(yva, v):>9.2f}{rmse(yva, v):>10.2f}"
                  f"{mae(yte, t):>10.2f}{rmse(yte, t):>11.2f}")
        for k, (m, _) in models.items():
            print(f"  {k} best iteration: {m.best_iteration}")


if __name__ == "__main__":
    main()
