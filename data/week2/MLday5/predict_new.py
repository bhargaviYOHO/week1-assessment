from __future__ import annotations

import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
  out = df.copy()
  if "TotalCharges" in out.columns:
    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")

  out["tenure_group"] = pd.cut(
      out["tenure"],
      bins=[-1, 12, 24, 48, 72],
      labels=["0-1 yr", "1-2 yrs", "2-4 yrs", "4+ yrs"],
  ).astype(str)

  if "TotalCharges" in out.columns:
    out["avg_spend_per_month"] = np.where(
        (out["tenure"] > 0) & (out["TotalCharges"].notna()),
        out["TotalCharges"] / out["tenure"].replace(0, np.nan),
        out["MonthlyCharges"],
    )
  else:
    out["avg_spend_per_month"] = out["MonthlyCharges"]

  out["high_monthly_charge"] = (
      out["MonthlyCharges"] >= out["MonthlyCharges"].median()
  ).astype(int)

  internet_flag = (
      (out["InternetService"] != "No").astype(int)
      if "InternetService" in out.columns
      else 0
  )
  tech_flag = (
      (out["TechSupport"] == "Yes").astype(int)
      if "TechSupport" in out.columns
      else 0
  )
  paperless_flag = (
      (out["PaperlessBilling"] == "Yes").astype(int)
      if "PaperlessBilling" in out.columns
      else 0
  )
  out["service_count"] = internet_flag + tech_flag + paperless_flag
  return out


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Predict churn probabilities for new customers CSV."
  )
  parser.add_argument("--input", default="new_customers.csv", help="Input CSV path")
  parser.add_argument("--model", default="churn_model.joblib", help="Saved joblib model path")
  parser.add_argument("--output", default="predictions.csv", help="Output CSV path")
  parser.add_argument(
      "--threshold",
      type=float,
      default=None,
      help="Optional decision threshold override",
  )
  args = parser.parse_args()

  raw_df = pd.read_csv(args.input)
  fe_df = add_engineered_features(raw_df)

  loaded = joblib.load(args.model)
  if isinstance(loaded, dict):
    pipeline = loaded["model"]
    threshold = (
        args.threshold
        if args.threshold is not None
        else float(loaded.get("threshold", 0.5))
    )
  else:
    pipeline = loaded
    threshold = args.threshold if args.threshold is not None else 0.5

  drop_cols = [c for c in ["Churn", "customerID"] if c in fe_df.columns]
  X_new = fe_df.drop(columns=drop_cols)

  churn_prob = pipeline.predict_proba(X_new)[:, 1]
  churn_pred = (churn_prob >= threshold).astype(int)

  out_df = raw_df.copy()
  out_df["churn_probability"] = np.round(churn_prob, 4)
  out_df["churn_prediction"] = churn_pred

  Path(args.output).parent.mkdir(parents=True, exist_ok=True)
  out_df.to_csv(args.output, index=False)
  print(f"Saved {len(out_df)} predictions to {args.output}")


if __name__ == "__main__":
  main()