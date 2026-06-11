from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# =========================
# Load models once
# =========================
bo1 = joblib.load("models/bo1_dbscan_bundle.joblib")     # dict bundle
bo2 = joblib.load("models/bo2_sales_reg.joblib")         # pipeline
bo3 = joblib.load("models/bo3_stockout_clf.joblib")      # pipeline
bo4 = joblib.load("models/bo4_order_clf.joblib")         # pipeline
bo4_meta = joblib.load("models/bo4_meta.joblib")         # dict {"threshold":...}


# =========================
# SaaS pages
# =========================
@app.route("/")
def home():
    return render_template("home.html", title="Accueil", active="home")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html", title="Dashboard", active="dashboard")


# =========================
# BO1 - DBSCAN
# =========================
@app.route("/bo1", methods=["GET", "POST"])
def bo1_page():
    result = None

    if request.method == "POST":
        price = float(request.form["price"])
        competitor_price = float(request.form["competitor_price"])
        stock_level = float(request.form["stock_level"])
        sales_quantity = float(request.form["sales_quantity"])
        supplier_delay = float(request.form["supplier_delay"])
        return_rate = float(request.form["return_rate"])

        X_new = pd.DataFrame([{
            "price": price,
            "competitor_price": competitor_price,
            "stock_level": stock_level,
            "sales_quantity": sales_quantity,
            "supplier_delay": supplier_delay,
            "return_rate": return_rate,
            "price_difference": price - competitor_price,
            "sales_volume": price * sales_quantity
        }])[bo1["features"]]

        # preprocess
        X_imp = bo1["imputer"].transform(X_new)
        X_scaled = bo1["scaler"].transform(X_imp)

        # nearest neighbor -> label
        dist, idx = bo1["nn"].kneighbors(X_scaled)
        cluster = int(bo1["labels"][idx[0][0]])

        if cluster == -1:
            result = "BO1 → Outlier (produit atypique)"
        else:
            result = f"BO1 → Cluster DBSCAN = {cluster}"

    return render_template("bo1.html", title="BO1", active="bo1", result=result)


# =========================
# BO2 - Regression
# =========================
@app.route("/bo2", methods=["GET", "POST"])
def bo2_page():
    result = None

    if request.method == "POST":
        X = pd.DataFrame([{
            "week": float(request.form["week"]),
            "stock_level": float(request.form["stock_level_bo2"]),
            "promotion": request.form["promotion_bo2"],
            "competitor_price": float(request.form["competitor_price_bo2"]),
            "supplier_delay": float(request.form["supplier_delay_bo2"]),
            "return_rate": float(request.form["return_rate_bo2"]),
        }])

        pred = float(bo2.predict(X)[0])

        # (On garde le chiffre en interne, le front le transforme en Faible/Moyen/Fort)
        result = f"BO2 → Ventes prédites (sales_quantity) = {pred:.2f}"

    return render_template("bo2.html", title="BO2", active="bo2", result=result)


# =========================
# BO3 - Stockout classification
# =========================
@app.route("/bo3", methods=["GET", "POST"])
def bo3_page():
    result = None

    if request.method == "POST":
        X = pd.DataFrame([{
            "week": float(request.form["week_bo3"]),
            "price": float(request.form["price_bo3"]),
            "competitor_price": float(request.form["competitor_price_bo3"]),
            "sales_quantity": float(request.form["sales_quantity_bo3"]),
            "stock_level": float(request.form["stock_level_bo3"]),
            "supplier_delay": float(request.form["supplier_delay_bo3"]),
            "return_rate": float(request.form["return_rate_bo3"]),
            "category": request.form["category_bo3"],
            "season": request.form["season_bo3"],
            "promotion": request.form["promotion_bo3"],
        }])

        pred = int(bo3.predict(X)[0])
        result = "BO3 → Rupture probable ✅" if pred == 1 else "BO3 → Pas de rupture 🟦"

    return render_template("bo3.html", title="BO3", active="bo3", result=result)


# =========================
# BO4 - Order size classification
# =========================
@app.route("/bo4", methods=["GET", "POST"])
def bo4_page():
    result = None

    if request.method == "POST":
        X = pd.DataFrame([{
            "total_amount": float(request.form["total_amount_bo4"]),
            "total_quantity": float(request.form["total_quantity_bo4"]),
            "unique_products": float(request.form["unique_products_bo4"]),
            "num_lines": float(request.form["num_lines_bo4"]),
            "country": request.form["country_bo4"],
            "hour": float(request.form["hour_bo4"]),
            "weekday": float(request.form["weekday_bo4"]),
        }])

        pred = int(bo4.predict(X)[0])
        label = "Grande commande ✅" if pred == 1 else "Petite commande 🟦"
        result = f"BO4 → {label} (seuil total_amount ≈ {bo4_meta['threshold']:.2f})"

    return render_template("bo4.html", title="BO4", active="bo4", result=result)


if __name__ == "__main__":
    app.run(debug=True)
