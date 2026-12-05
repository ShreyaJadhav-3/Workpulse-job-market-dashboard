"""
analysis.py - all data processing and machine learning for the project.

Steps (same order as the notebook):
  1. load_data()          -> read the CSV
  2. clean_data()         -> remove duplicates, fill missing wages
  3. forecast_sector()    -> Linear Regression forecast for 2028 and 2030
  4. build_risk_features()-> volatility features per country + sector
  5. train_knn()          -> KNN classifier for Stable / Moderate / High Risk

Author: Shreya Jadhav
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, accuracy_score, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "employment_raw_data.csv")

SECTORS = ["IT", "Services", "Manufacturing", "Agriculture"]
RISK_ORDER = ["Stable", "Moderate Risk", "High Risk"]

# Automation threat score (0-10) per sector, taken from the notebook.
# Higher = more jobs can be replaced by machines / software.
AUTOMATION_THREAT = {"Agriculture": 7.5, "Manufacturing": 8.0, "Services": 5.5, "IT": 4.0}

# Weights for the composite risk score (they add up to 1)
RISK_WEIGHTS = {
    "Volatility": 0.30,          # how bumpy employment is year to year
    "Decline_Years": 0.20,       # how often employment fell ("layoff frequency")
    "Growth_Rate": -0.30,        # growing sectors are safer, so negative weight
    "Automation_Threat": 0.20,   # risk from automation
}
FEATURES = ["Growth_Rate", "Volatility", "Decline_Years", "Automation_Threat"]


# --------------------------------------------------------------------------- 1
def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        # create the sample dataset on first run
        from data.generate_sample_data import df as sample
        sample.to_csv(path, index=False)
    return pd.read_csv(path)


# --------------------------------------------------------------------------- 2
def clean_data(raw: pd.DataFrame):
    """Returns the clean dataframe and a small report of what was fixed."""
    report = {"raw_rows": len(raw)}
    df = raw.copy()

    report["missing_wages"] = int(df["Wages"].isna().sum())
    report["duplicates"] = int(df.duplicated(subset=["Year", "Country", "Sector"]).sum())

    # keep the first record for each Year + Country + Sector
    df = df.drop_duplicates(subset=["Year", "Country", "Sector"], keep="first")

    # fill a missing wage with the median wage of the same country + sector
    df["Wages"] = df.groupby(["Country", "Sector"])["Wages"].transform(lambda s: s.fillna(s.median()))

    # outliers with the IQR rule (reported, not removed - real shocks like 2020 matter)
    q1, q3 = df["Employment"].quantile([0.25, 0.75])
    iqr = q3 - q1
    report["outliers"] = int(((df["Employment"] < q1 - 1.5 * iqr) | (df["Employment"] > q3 + 1.5 * iqr)).sum())

    df = df.sort_values(["Country", "Sector", "Year"]).reset_index(drop=True)
    df["YoY_Change_%"] = df.groupby(["Country", "Sector"])["Employment"].pct_change() * 100
    report["clean_rows"] = len(df)
    return df, report


# --------------------------------------------------------------------------- 3
def forecast_sector(df: pd.DataFrame, sector: str, country: str = "All",
                    years=(2028, 2030), scenario_adj: float = 0.0, test_years: int = 3):
    """
    Linear Regression:  Employment = slope * Year + intercept

    * Model quality is checked on the last `test_years` years (trained on the earlier years).
    * The final model is then trained on all years and used to forecast.
    * scenario_adj changes the yearly trend by a % of current employment (what-if analysis).
    """
    d = df[df["Sector"] == sector]
    if country != "All":
        d = d[d["Country"] == country]
    series = d.groupby("Year")["Employment"].sum().sort_index()
    X = series.index.values.reshape(-1, 1)
    y = series.values

    # --- validation: train on early years, test on the most recent years
    train_X, test_X = X[:-test_years], X[-test_years:]
    train_y, test_y = y[:-test_years], y[-test_years:]
    val_model = LinearRegression().fit(train_X, train_y)
    test_pred = val_model.predict(test_X)
    mape = float(np.mean(np.abs((test_y - test_pred) / test_y)) * 100)

    # --- final model on all data
    model = LinearRegression().fit(X, y)
    fitted = model.predict(X)
    r2 = float(r2_score(y, fitted))
    mae = float(mean_absolute_error(y, fitted))
    resid_sd = float(np.std(y - fitted, ddof=2))

    last_year, last_val = int(X[-1, 0]), float(y[-1])
    future = np.arange(last_year + 1, max(years) + 1)
    base = model.predict(future.reshape(-1, 1))
    # scenario: extra growth per year as % of last observed value
    base = base + (future - last_year) * last_val * scenario_adj / 100
    base = np.clip(base, 0, None)
    # 95% band that widens with distance from the data
    band = 1.96 * resid_sd * np.sqrt(1 + (future - last_year) / len(X))

    forecast = pd.DataFrame({"Year": future, "Forecast": base,
                             "Lower": np.clip(base - band, 0, None), "Upper": base + band})
    return {
        "history": series.reset_index(),
        "fitted": fitted,
        "forecast": forecast,
        "slope": float(model.coef_[0]),
        "r2": r2, "mae": mae, "mape": mape,
        "last_year": last_year, "last_value": last_val,
        "pred": {yr: float(forecast.loc[forecast["Year"] == yr, "Forecast"].iloc[0]) for yr in years},
    }


def forecast_table(df, country="All", scenario_adj=0.0):
    rows = []
    for s in SECTORS:
        f = forecast_sector(df, s, country, scenario_adj=scenario_adj)
        rows.append({
            "Sector": s,
            f"Actual {f['last_year']}": f["last_value"],
            "Forecast 2028": f["pred"][2028],
            "Forecast 2030": f["pred"][2030],
            "Change to 2030 (%)": (f["pred"][2030] / f["last_value"] - 1) * 100,
            "Trend / year": f["slope"],
            "R²": f["r2"],
            "Test error (MAPE %)": f["mape"],
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 4
def build_risk_features(df: pd.DataFrame) -> pd.DataFrame:
    """One row per Country + Sector with the volatility features and the risk label."""
    rows = []
    for (c, s), g in df.groupby(["Country", "Sector"]):
        g = g.sort_values("Year")
        emp = g["Employment"].values
        yrs = len(emp) - 1
        cagr = ((emp[-1] / emp[0]) ** (1 / yrs) - 1) * 100
        yoy = g["YoY_Change_%"].dropna()
        w = g["Wages"].values
        rows.append({
            "Country": c, "Sector": s,
            "Employment": emp[-1],
            "Growth_Rate": cagr,                     # % per year (CAGR)
            "Volatility": yoy.std(),                 # std of yearly % change
            "Decline_Years": int((yoy < 0).sum()),   # years where jobs fell
            "Automation_Threat": AUTOMATION_THREAT.get(s, 5.0),
            "Wage_Growth": ((w[-1] / w[0]) ** (1 / yrs) - 1) * 100,
            "Avg_Wage": w[-1],
        })
    feat = pd.DataFrame(rows)

    # composite risk score = weighted sum of standardised (z-score) features
    z = (feat[list(RISK_WEIGHTS)] - feat[list(RISK_WEIGHTS)].mean()) / feat[list(RISK_WEIGHTS)].std()
    feat["Risk_Score"] = sum(z[k] * w for k, w in RISK_WEIGHTS.items())

    # rule-based labels: split the score into three equal groups (terciles)
    feat["Risk_Label"] = pd.qcut(feat["Risk_Score"], 3, labels=RISK_ORDER).astype(str)
    return feat


# --------------------------------------------------------------------------- 5
def train_knn(feat: pd.DataFrame, k_values=range(1, 10)):
    """
    KNN learns the risk label from the 4 features.
    With only 20 Country+Sector rows we use Leave-One-Out validation:
    each row is predicted by a model trained on the other 19.
    """
    X = feat[FEATURES].values
    y = feat["Risk_Label"].to_numpy(dtype=object)
    loo = LeaveOneOut()

    k_scores = []
    for k in k_values:
        pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
        pred = cross_val_predict(pipe, X, y, cv=loo)
        k_scores.append({"k": k, "accuracy": accuracy_score(y, pred)})
    k_scores = pd.DataFrame(k_scores)
    best_k = int(k_scores.sort_values(["accuracy", "k"], ascending=[False, False]).iloc[0]["k"])

    pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=best_k))
    loo_pred = cross_val_predict(pipe, X, y, cv=loo)
    pipe.fit(X, y)
    return {
        "model": pipe,
        "best_k": best_k,
        "accuracy": accuracy_score(y, loo_pred),
        "k_scores": k_scores,
        "loo_pred": loo_pred,
        "confusion": confusion_matrix(y, loo_pred, labels=RISK_ORDER),
    }


def nearest_neighbours(knn, feat, values):
    """Return the k rows closest to a new input (to show *why* KNN decided)."""
    scaler = knn["model"].named_steps["standardscaler"]
    Xs = scaler.transform(feat[FEATURES].values)
    v = scaler.transform(np.array(values).reshape(1, -1))
    dist = np.sqrt(((Xs - v) ** 2).sum(axis=1))
    out = feat.assign(Distance=dist).nsmallest(knn["best_k"], "Distance")
    return out[["Country", "Sector", "Risk_Label", "Distance"]]


if __name__ == "__main__":
    raw = load_data()
    df, rep = clean_data(raw)
    print(rep)
    print(forecast_table(df).round(2).to_string())
    feat = build_risk_features(df)
    print(feat.round(2).to_string())
    knn = train_knn(feat)
    print("best k", knn["best_k"], "LOO accuracy", knn["accuracy"])
    print(knn["k_scores"])
