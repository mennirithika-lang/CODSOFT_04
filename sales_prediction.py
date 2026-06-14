import os
import sys

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# Graphs (matplotlib) + Power BI report outputs
matplotlib.use("Agg")  # headless PNG generation


DATA_PATH = "advertising.csv"
REPORT_DIR = "reports"


def load_data(path: str = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    expected_cols = ["TV", "Radio", "Newspaper", "Sales"]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing columns in {path}: {missing}. Found: {list(df.columns)}"
        )

    X = df[["TV", "Radio", "Newspaper"]].astype(float)
    y = df["Sales"].astype(float)
    return X, y


def train_model(X: pd.DataFrame, y: pd.Series):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=500,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    return model, (mae, r2), X_test, y_test, preds


def prompt_float(name: str) -> float:
    while True:
        raw = input(f"Enter {name}: ").strip()
        try:
            val = float(raw)
            if np.isnan(val) or np.isinf(val):
                raise ValueError
            return val
        except ValueError:
            print("Invalid number. Please try again.")


def generate_reports(model, metrics, X_test, y_test, preds):
    os.makedirs(REPORT_DIR, exist_ok=True)

    # 1) Actual vs Pred CSV (Power BI-friendly)
    actual_vs_pred = pd.DataFrame(
        {
            "Actual": y_test.values,
            "Predicted": preds,
        }
    )
    actual_vs_pred.to_csv(
        os.path.join(REPORT_DIR, "actual_vs_pred.csv"), index=False
    )

    # 2) Metrics CSV (single-row Power BI-friendly table)
    mae, r2 = metrics
    pd.DataFrame(
        [{"Metric": "MAE", "Value": mae}, {"Metric": "R2", "Value": r2}]
    ).to_csv(os.path.join(REPORT_DIR, "metrics.csv"), index=False)

    # 3) Feature importance CSV
    feature_names = list(X_test.columns)
    importances = model.feature_importances_
    feature_importance = pd.DataFrame(
        {"Feature": feature_names, "Importance": importances}
    ).sort_values("Importance", ascending=False)
    feature_importance.to_csv(
        os.path.join(REPORT_DIR, "feature_importance.csv"), index=False
    )

    # 4) PNG graph: Actual vs Pred (scatter + y=x)
    try:
        plt.figure(figsize=(7, 5))
        plt.scatter(actual_vs_pred["Actual"], actual_vs_pred["Predicted"], alpha=0.7)
        min_v = min(actual_vs_pred["Actual"].min(), actual_vs_pred["Predicted"].min())
        max_v = max(actual_vs_pred["Actual"].max(), actual_vs_pred["Predicted"].max())
        plt.plot([min_v, max_v], [min_v, max_v], "r--", linewidth=1)
        plt.title("Actual vs Predicted Sales")
        plt.xlabel("Actual Sales")
        plt.ylabel("Predicted Sales")
        plt.tight_layout()
        plt.savefig(os.path.join(REPORT_DIR, "actual_vs_pred.png"), dpi=160)
        plt.close()
    except Exception as e:
        print(f"Warning: failed to generate actual_vs_pred.png: {e}")

    # 5) PNG graph: Feature importance (bar)
    try:
        plt.figure(figsize=(7, 5))
        plt.bar(feature_importance["Feature"], feature_importance["Importance"])
        plt.title("Feature Importance (Random Forest)")
        plt.xlabel("Feature")
        plt.ylabel("Importance")
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout()
        plt.savefig(
            os.path.join(REPORT_DIR, "feature_importance.png"), dpi=160
        )
        plt.close()
    except Exception as e:
        print(f"Warning: failed to generate feature_importance.png: {e}")


def main():
    X, y = load_data(DATA_PATH)
    model, metrics, X_test, y_test, preds = train_model(X, y)

    mae, r2 = metrics
    print("\nModel trained successfully")
    print(f"Test MAE: {mae:.4f}")
    print(f"Test R² : {r2:.4f}")

    # Always generate Power BI-ready datasets + graphs
    generate_reports(model, metrics, X_test, y_test, preds)
    print(f"\nReports generated in ./{REPORT_DIR}/")

    print("\n--- Sales Prediction ---")
    print("Provide TV, Radio, Newspaper advertising values to predict Sales.")

    if os.environ.get("SKIP_INPUT") == "1":
        print("SKIP_INPUT=1 -> skipping interactive prediction inputs.")
        return

    tv = prompt_float("TV")
    radio = prompt_float("Radio")
    newspaper = prompt_float("Newspaper")

    inp = np.array([[tv, radio, newspaper]], dtype=float)
    pred = float(model.predict(inp)[0])

    print(f"\nPredicted Sales: {pred:.2f}")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError:
        print(f"Error: Could not find {DATA_PATH} in the current folder.")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

