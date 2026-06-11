import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
import joblib

df = pd.read_csv("data/data.csv", encoding="latin1")

df = df.dropna(subset=["InvoiceNo","StockCode","InvoiceDate","Quantity","UnitPrice","Country"])
df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
df = df.dropna(subset=["CustomerID"])

df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
df = df.dropna(subset=["InvoiceDate"])
df["hour"] = df["InvoiceDate"].dt.hour
df["weekday"] = df["InvoiceDate"].dt.dayofweek
df["line_amount"] = df["Quantity"] * df["UnitPrice"]

orders = (
    df.groupby("InvoiceNo")
      .agg(total_amount=("line_amount","sum"),
           total_quantity=("Quantity","sum"),
           unique_products=("StockCode","nunique"),
           num_lines=("StockCode","count"),
           country=("Country","first"),
           hour=("hour","first"),
           weekday=("weekday","first"))
      .reset_index()
)

threshold = float(orders["total_amount"].quantile(0.75))
orders["order_size_class"] = (orders["total_amount"] >= threshold).astype(int)

X = orders[["total_amount","total_quantity","unique_products","num_lines","country","hour","weekday"]]
y = orders["order_size_class"]

num = ["total_amount","total_quantity","unique_products","num_lines","hour","weekday"]
cat = ["country"]

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat)
])

model = LogisticRegression(max_iter=2000, class_weight="balanced")
pipe = Pipeline([("preprocess", pre), ("model", model)])

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
pipe.fit(Xtr, ytr)

joblib.dump(pipe, "models/bo4_order_clf.joblib")
joblib.dump({"threshold": threshold}, "models/bo4_meta.joblib")
print("✅ BO4 saved: models/bo4_order_clf.joblib + bo4_meta.joblib")
