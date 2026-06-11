import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
import joblib

df = pd.read_csv("data/ecommerce_data_messy.csv")

# Columns
num = ["week", "price", "competitor_price", "sales_quantity", "stock_level",
       "supplier_delay", "return_rate"]
cat = ["category", "season", "promotion"]

X = df[num + cat].copy()
y = df["is_stockout_next_week"].copy()

# ✅ 1) Clean numeric columns: handle 'unknown', commas, symbols -> numeric
bad_tokens = {"unknown", "Unknown", "UNKNOWN", "?", "nan", "NaN", "None", "null", ""}

for c in num:
    X[c] = X[c].astype(str).str.strip()
    X.loc[X[c].isin(bad_tokens), c] = np.nan
    X[c] = (
        X[c]
        .astype(str)
        .str.replace(",", ".", regex=False)
        .str.replace(r"[^0-9\.\-]+", "", regex=True)
    )
    X[c] = pd.to_numeric(X[c], errors="coerce")

# ✅ 2) Clean categorical columns (optional but helps)
for c in cat:
    X[c] = X[c].astype(str).str.strip()
    X[c] = X[c].replace(list(bad_tokens), np.nan)

# Pipeline
pre = ColumnTransformer([
    ("num", Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler())
    ]), num),
    ("cat", Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("oh", OneHotEncoder(handle_unknown="ignore"))
    ]), cat)
])

model = RandomForestClassifier(n_estimators=250, random_state=42)

pipe = Pipeline([
    ("preprocess", pre),
    ("model", model)
])

pipe.fit(X, y)

joblib.dump(pipe, "models/bo3_stockout_clf.joblib")
print("✅ BO3 saved: models/bo3_stockout_clf.joblib")
