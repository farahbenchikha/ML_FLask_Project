import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
import joblib

df = pd.read_csv("data/ecommerce_data_messy.csv")

X = df[["week", "stock_level", "promotion", "competitor_price", "supplier_delay", "return_rate"]]
y = df["sales_quantity"]

num = ["week", "stock_level", "competitor_price", "supplier_delay", "return_rate"]
cat = ["promotion"]

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat)
])

model = RandomForestRegressor(n_estimators=200, random_state=42)

pipe = Pipeline([("preprocess", pre), ("model", model)])
pipe.fit(X, y)

joblib.dump(pipe, "models/bo2_sales_reg.joblib")
print("✅ BO2 saved: models/bo2_sales_reg.joblib")
