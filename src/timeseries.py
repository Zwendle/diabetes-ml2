"""Time series (AR) forecasting for the Shanghai T2DM glucose data. NumPy/pandas only."""
import numpy as np
import pandas as pd


def load_patient(path):
    """read one patient's Excel file, return glucose (mg/dL) indexed by time"""
    df = pd.read_excel(path)

    # find the glucose column (2 files name it "CGM " with no units)
    glucose_col = None
    for c in df.columns:
        if "CGM" in str(c):
            glucose_col = c
    if glucose_col is None:
        return pd.Series(dtype=float)

    s = df[["Date", glucose_col]].copy()
    s["Date"] = pd.to_datetime(s["Date"], errors="coerce")
    s[glucose_col] = pd.to_numeric(s[glucose_col], errors="coerce")
    s = s.dropna().sort_values("Date").set_index("Date")[glucose_col]

    # if values are tiny, the file is in mmol/L, so convert to mg/dL
    if len(s) > 0 and s.max() < 35:
        s = s * 18.0
    return s


def time_split(s, train_frac=0.70, val_frac=0.15):
    """split in time order (not random): train / validation / test"""
    n = len(s)
    i = int(n * train_frac)
    j = int(n * (train_frac + val_frac))
    return s.iloc[:i], s.iloc[i:j], s.iloc[j:]


def rmse(y, yhat):
    return np.sqrt(np.mean((np.array(y) - np.array(yhat)) ** 2))


def mae(y, yhat):
    return np.mean(np.abs(np.array(y) - np.array(yhat)))


def make_lag_table(s, p):
    """glucose column plus p columns for the previous p readings"""
    df = pd.DataFrame({"glucose": s})
    for i in range(1, p + 1):
        df[f"Lag {i}"] = df["glucose"].shift(i)
    return df.dropna()


def fit_weights(s, p):
    """fit AR(p) by OLS on the training part only; last number is the intercept"""
    train, val, test = time_split(s)
    df = make_lag_table(s, p)
    train_df = df[df.index <= train.index[-1]]

    lag_cols = [f"Lag {i}" for i in range(1, p + 1)]
    X_train = np.hstack([train_df[lag_cols].values, np.ones((len(train_df), 1))])
    y_train = train_df["glucose"].values.reshape(-1, 1)

    w = np.dot(np.linalg.inv(np.dot(X_train.T, X_train)), np.dot(X_train.T, y_train))
    return w.flatten()


def forecast_horizon(s, p, h):
    """rolling forecast on the test set, h steps (15 min in each) ahead"""
    train, val, test = time_split(s)
    coef = fit_weights(s, p)
    x = s.values
    start = len(train) + len(val)

    actual = []
    pred = []
    naive = []
    for t in range(start, len(x) - h + 1):
        history = list(x[t - p:t])          # real readings up to t-1
        for step in range(h):
            next_value = coef[p]            # intercept
            for k in range(p):
                next_value = next_value + coef[k] * history[-1 - k]
            history.append(next_value)
        pred.append(history[-1])
        actual.append(x[t - 1 + h])
        naive.append(x[t - 1])
    return np.array(actual), np.array(pred), np.array(naive)
