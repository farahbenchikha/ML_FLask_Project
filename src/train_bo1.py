import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.impute import SimpleImputer
import joblib

# 1) Load data
df = pd.read_csv("data/ecommerce_data_messy.csv")

# 2) BO1 features
cols = ["price", "competitor_price", "stock_level", "sales_quantity", "supplier_delay", "return_rate"]
X = df[cols].copy()

# ✅ 2.1 Convert to numeric (handles commas, currency symbols, etc.)
for c in cols:
    X[c] = (
        X[c]
        .astype(str)
        .str.replace(",", ".", regex=False)              # 12,5 -> 12.5
        .str.replace(r"[^0-9\.\-]+", "", regex=True)     # remove €, spaces, etc.
    )
    X[c] = pd.to_numeric(X[c], errors="coerce")         # invalid -> NaN

# 3) Feature engineering (after conversion)
X["price_difference"] = X["price"] - X["competitor_price"]
X["sales_volume"] = X["price"] * X["sales_quantity"]

features = cols + ["price_difference", "sales_volume"]
X = X[features]

# 4) Impute + scale
imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()

X_imp = imputer.fit_transform(X)
X_scaled = scaler.fit_transform(X_imp)

# 5) DBSCAN
dbscan = DBSCAN(eps=0.8, min_samples=10)
labels = dbscan.fit_predict(X_scaled)

# 6) NearestNeighbors for inference
nn = NearestNeighbors(n_neighbors=1)
nn.fit(X_scaled)

# 7) Save bundle
joblib.dump({
    "imputer": imputer,
    "scaler": scaler,
    "dbscan": dbscan,
    "X_train": X_scaled,
    "labels": labels,
    "nn": nn,
    "features": features
}, "models/bo1_dbscan_bundle.joblib")

print("✅ BO1 DBSCAN model saved (with NN approximation)")
