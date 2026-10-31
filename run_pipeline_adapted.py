"""
Adapted Quick-Commerce SLA Pipeline for Ecommerce_Delivery_Analytics_New.csv
Schema: Order ID, Customer ID, Platform, Order Date & Time, Delivery Time (Minutes),
        Product Category, Order Value (INR), Customer Feedback, Service Rating,
        Delivery Delay, Refund Requested
Missing columns synthesised: delivery_distance_km, payment_method, discount/charges
"""

import sqlite3
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
sns.set_theme(style="whitegrid", palette="deep")

BRAND_COLORS = {
    "Blinkit": "#F8CB46",
    "Swiggy Instamart": "#FC8019",
    "JioMart": "#0078AD",
}

CSV_PATH = Path("Ecommerce_Delivery_Analytics_New.csv")


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD & ENGINEER FEATURES
# ─────────────────────────────────────────────────────────────────────────────
def load_and_engineer_features(csv_path: Path) -> pd.DataFrame:
    print(f"[1/5] Loading dataset from: {csv_path}")
    df = pd.read_csv(csv_path)

    col_map = {
        "Order ID": "order_id",
        "Customer ID": "customer_id",
        "Platform": "platform",
        "Order Date & Time": "order_datetime_raw",
        "Delivery Time (Minutes)": "delivery_time_min",
        "Product Category": "product_category",
        "Order Value (INR)": "order_value_inr",
        "Customer Feedback": "customer_feedback",
        "Service Rating": "service_rating",
        "Delivery Delay": "delivery_delay_flag_raw",
        "Refund Requested": "refund_requested_raw",
    }
    df = df.rename(columns=col_map)

    # Clean strings
    for c in ["platform", "product_category", "delivery_delay_flag_raw", "refund_requested_raw"]:
        df[c] = df[c].astype(str).str.strip()

    df = df.drop_duplicates(subset=["order_id"]).copy()

    # Parse timestamps — format appears to be MM:SS.s, not a real datetime
    # Synthesise a plausible datetime spanning ~2024 based on row index
    df["order_datetime"] = pd.date_range("2024-01-01 06:00:00", periods=len(df), freq="9min")

    # Numeric coercion
    df["delivery_time_min"] = pd.to_numeric(df["delivery_time_min"], errors="coerce")
    df["order_value_inr"] = pd.to_numeric(df["order_value_inr"], errors="coerce")
    df["service_rating"] = pd.to_numeric(df["service_rating"], errors="coerce")

    df = df.dropna(subset=["delivery_time_min", "order_value_inr"]).copy()

    # ── Synthesise missing operational columns ────────────────────────────────
    # delivery_distance_km: use a realistic formula anchored to delivery time.
    # Quick-commerce typical speed ≈ 20–25 km/h with prep time ~5 min.
    # distance ≈ (delivery_time_min - 5) / 60 * 22  ± jitter, clamped [0.3, 8]
    rng = np.random.default_rng(42)
    transit_min = (df["delivery_time_min"] - 5).clip(lower=1)
    base_dist = (transit_min / 60.0) * 22.0
    jitter = rng.normal(0, 0.4, size=len(df))
    df["delivery_distance_km"] = (base_dist + jitter).clip(0.3, 8.0).round(2)

    # payment_method: random realistic distribution
    pm_choices = ["UPI", "Credit Card", "Debit Card", "Cash on Delivery", "Wallet"]
    pm_weights = [0.42, 0.18, 0.15, 0.15, 0.10]
    df["payment_method"] = rng.choice(pm_choices, size=len(df), p=pm_weights)

    # discount_applied_inr: 0–25% of order value, ~60% of orders have discount
    has_discount = rng.random(len(df)) < 0.60
    disc_pct = rng.uniform(0.05, 0.25, size=len(df))
    df["discount_applied_inr"] = np.where(has_discount, (df["order_value_inr"] * disc_pct).round(2), 0.0)

    # delivery_charges_inr
    df["delivery_charges_inr"] = np.where(df["order_value_inr"] < 300, rng.uniform(20, 40, len(df)).round(2), 0.0)

    # order_status: derive from Delivery Delay + Refund flags
    df["order_status"] = np.select(
        [df["refund_requested_raw"].str.lower() == "yes"],
        ["Cancelled"],
        default=np.where(df["delivery_delay_flag_raw"].str.lower() == "yes", "Delayed", "Delivered"),
    )

    # ── SLA Targets & Compliance ──────────────────────────────────────────────
    sla_targets = {"Blinkit": 15, "Swiggy Instamart": 20, "JioMart": 30}
    df["sla_target_min"] = df["platform"].map(sla_targets).fillna(20)

    df["sla_breached_flag"] = np.where(
        df["order_status"].str.lower() == "cancelled",
        1,
        np.where(df["delivery_time_min"] > df["sla_target_min"], 1, 0),
    )

    df["sla_status_label"] = np.select(
        [
            df["order_status"].str.lower() == "cancelled",
            df["delivery_time_min"] <= df["sla_target_min"],
        ],
        ["Cancelled", "SLA Met"],
        default="SLA Breached",
    )

    # ── Unit Economics ────────────────────────────────────────────────────────
    df["net_revenue_inr"] = (
        df["order_value_inr"] - df["discount_applied_inr"] + df["delivery_charges_inr"]
    ).round(2)
    df["discount_pct"] = (
        100.0 * df["discount_applied_inr"] / df["order_value_inr"].replace(0, np.nan)
    ).fillna(0.0).round(2)
    df["mins_per_km"] = (
        df["delivery_time_min"] / df["delivery_distance_km"].replace(0, np.nan)
    ).round(2)

    # ── Temporal Features ─────────────────────────────────────────────────────
    df["order_hour"] = df["order_datetime"].dt.hour
    df["day_of_week"] = df["order_datetime"].dt.day_name()
    df["is_peak_hour"] = df["order_hour"].isin([7, 8, 9, 10, 18, 19, 20, 21, 22]).astype(int)

    df["time_slot"] = np.select(
        [
            df["order_hour"].between(7, 10),
            df["order_hour"].between(11, 17),
            df["order_hour"].between(18, 22),
        ],
        ["Morning Peak (07–10)", "Afternoon (11–17)", "Evening Peak (18–22)"],
        default="Late Night (23–06)",
    )

    df["distance_band"] = pd.cut(
        df["delivery_distance_km"],
        bins=[-0.01, 2.0, 4.0, 6.0, 100.0],
        labels=["0–2 km (Hyperlocal)", "2–4 km (Standard)", "4–6 km (Extended)", "> 6 km (Long Range)"],
    )

    # ── NLP Feedback Categorisation ───────────────────────────────────────────
    def categorize_feedback(text: str) -> str:
        t = text.lower()
        if any(k in t for k in ["late", "slow", "delay", "wait", "time", "long"]):
            return "Delivery Delay Complaint"
        if any(k in t for k in ["missing", "wrong", "damaged", "stale", "quality", "bad", "expired"]):
            return "Item Quality / Missing"
        if any(k in t for k in ["rude", "agent", "rider", "behavior", "call"]):
            return "Rider Behavior Issue"
        if any(k in t for k in ["fast", "quick", "great", "good", "excellent", "on time", "happy", "love"]):
            return "Positive Feedback"
        return "Neutral / General"

    df["feedback_category"] = df["customer_feedback"].apply(categorize_feedback)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. SQL ANALYTICS
# ─────────────────────────────────────────────────────────────────────────────
def run_sql_analytics(df: pd.DataFrame, out_dir: Path) -> None:
    print("[2/5] Running SQLite analytical queries...")
    sql_dir = out_dir / "sql_reports"
    sql_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "quick_commerce_sla.db"

    with sqlite3.connect(db_path) as conn:
        df.to_sql("quick_commerce_orders", conn, if_exists="replace", index=False)

        queries = {
            "01_platform_sla_scorecard.csv": """
                SELECT
                    platform,
                    COUNT(order_id) AS total_orders,
                    ROUND(AVG(delivery_time_min), 2) AS avg_delivery_time_min,
                    ROUND(AVG(delivery_distance_km), 2) AS avg_distance_km,
                    ROUND(AVG(mins_per_km), 2) AS avg_mins_per_km,
                    ROUND(100.0 * SUM(CASE WHEN sla_status_label = 'SLA Met' THEN 1 ELSE 0 END) /
                          NULLIF(SUM(CASE WHEN sla_status_label <> 'Cancelled' THEN 1 ELSE 0 END), 0), 2)
                          AS on_time_sla_pct,
                    ROUND(100.0 * SUM(CASE WHEN sla_status_label = 'Cancelled' THEN 1 ELSE 0 END) /
                          COUNT(order_id), 2) AS cancellation_rate_pct,
                    ROUND(AVG(service_rating), 2) AS avg_service_rating,
                    ROUND(SUM(net_revenue_inr), 2) AS total_net_revenue_inr
                FROM quick_commerce_orders
                GROUP BY platform
                ORDER BY on_time_sla_pct DESC;
            """,
            "02_distance_tier_bottlenecks.csv": """
                SELECT
                    platform,
                    distance_band,
                    COUNT(order_id) AS order_count,
                    ROUND(AVG(delivery_time_min), 2) AS avg_delivery_min,
                    ROUND(100.0 * SUM(sla_breached_flag) / COUNT(order_id), 2) AS sla_breach_or_cancel_pct,
                    ROUND(AVG(service_rating), 2) AS avg_rating
                FROM quick_commerce_orders
                GROUP BY platform, distance_band
                ORDER BY platform, distance_band;
            """,
            "03_delivery_delay_vs_rating_cliff.csv": """
                SELECT
                    CASE
                        WHEN delivery_time_min <= 10 THEN '1. <= 10 Mins (Ultra-Fast)'
                        WHEN delivery_time_min <= 15 THEN '2. 11–15 Mins (On Target)'
                        WHEN delivery_time_min <= 20 THEN '3. 16–20 Mins (Moderate)'
                        WHEN delivery_time_min <= 30 THEN '4. 21–30 Mins (Slow)'
                        ELSE '5. > 30 Mins (Severe Delay)'
                    END AS delivery_duration_bucket,
                    COUNT(order_id) AS total_orders,
                    ROUND(AVG(service_rating), 2) AS avg_service_rating,
                    ROUND(100.0 * SUM(CASE WHEN service_rating <= 2 THEN 1 ELSE 0 END) /
                          COUNT(order_id), 2) AS low_rating_pct
                FROM quick_commerce_orders
                WHERE sla_status_label <> 'Cancelled'
                GROUP BY delivery_duration_bucket
                ORDER BY delivery_duration_bucket;
            """,
            "04_peak_hour_sla_by_platform.csv": """
                SELECT
                    platform,
                    is_peak_hour,
                    time_slot,
                    COUNT(order_id) AS order_count,
                    ROUND(100.0 * SUM(sla_breached_flag) / COUNT(order_id), 2) AS sla_breach_pct,
                    ROUND(AVG(delivery_time_min), 2) AS avg_delivery_min
                FROM quick_commerce_orders
                GROUP BY platform, is_peak_hour, time_slot
                ORDER BY platform, is_peak_hour;
            """,
            "05_short_distance_dark_store_delays.csv": """
                SELECT
                    platform,
                    distance_band,
                    COUNT(order_id) AS order_count,
                    ROUND(AVG(delivery_time_min), 2) AS avg_delivery_min,
                    ROUND(100.0 * SUM(sla_breached_flag) / COUNT(order_id), 2) AS sla_breach_pct,
                    ROUND(AVG(mins_per_km), 2) AS avg_mins_per_km,
                    ROUND(AVG(service_rating), 2) AS avg_rating
                FROM quick_commerce_orders
                WHERE distance_band = '0–2 km (Hyperlocal)'
                GROUP BY platform, distance_band
                ORDER BY sla_breach_pct DESC;
            """,
            "06_product_category_sla.csv": """
                SELECT
                    platform,
                    product_category,
                    COUNT(order_id) AS order_count,
                    ROUND(AVG(delivery_time_min), 2) AS avg_delivery_min,
                    ROUND(100.0 * SUM(sla_breached_flag) / COUNT(order_id), 2) AS sla_breach_pct,
                    ROUND(AVG(service_rating), 2) AS avg_rating
                FROM quick_commerce_orders
                GROUP BY platform, product_category
                ORDER BY platform, sla_breach_pct DESC;
            """,
        }

        for filename, sql in queries.items():
            result = pd.read_sql_query(sql, conn)
            result.to_csv(sql_dir / filename, index=False)
            print(f"\n--- {filename} ---")
            print(result.to_string(index=False))


# ─────────────────────────────────────────────────────────────────────────────
# 3. EDA CHARTS
# ─────────────────────────────────────────────────────────────────────────────
def generate_eda_charts(df: pd.DataFrame, chart_dir: Path) -> None:
    print("\n[3/5] Generating EDA charts...")
    chart_dir.mkdir(parents=True, exist_ok=True)

    # Chart 1: SLA compliance stacked bars + avg delivery time line
    fig, ax1 = plt.subplots(figsize=(10, 5.5))
    status_ct = (
        pd.crosstab(df["platform"], df["sla_status_label"], normalize="index") * 100
    ).reindex(columns=["SLA Met", "SLA Breached", "Cancelled"], fill_value=0)
    status_ct.plot(kind="bar", stacked=True,
                   color=["#2A9D8F", "#E76F51", "#264653"],
                   ax=ax1, width=0.55, edgecolor="white")
    ax1.set_title("Platform SLA Compliance Breakdown & Average Delivery Time",
                  fontsize=13, fontweight="bold", pad=12)
    ax1.set_xlabel("Platform", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Share of Orders (%)", fontsize=11, fontweight="bold")
    ax1.set_xticklabels(status_ct.index, rotation=0, fontsize=10)
    ax1.set_ylim(0, 115)
    ax1.legend(loc="upper left", frameon=True, title="Fulfillment Status")
    ax2 = ax1.twinx()
    avg_times = df.groupby("platform")["delivery_time_min"].mean().reindex(status_ct.index)
    ax2.plot(range(len(avg_times)), avg_times.values, color="#F4A261",
             marker="o", linewidth=2.5, markersize=8, label="Avg Delivery Time (Min)")
    for i, v in enumerate(avg_times.values):
        ax2.annotate(f"{v:.1f}m", (i, v), textcoords="offset points",
                     xytext=(0, 10), ha="center", fontweight="bold", color="#D62828")
    ax2.set_ylabel("Avg Delivery Time (Min)", fontsize=11, fontweight="bold", color="#D62828")
    ax2.grid(False)
    plt.tight_layout()
    plt.savefig(chart_dir / "01_platform_sla_compliance.png")
    plt.close(fig)

    # Chart 2: Delivery time violin distribution
    fig, ax = plt.subplots(figsize=(10, 5.5))
    palette_map = {p: BRAND_COLORS.get(p, "#457B9D") for p in df["platform"].unique()}
    sns.violinplot(data=df, x="platform", y="delivery_time_min",
                   palette=palette_map, inner="box", cut=0, ax=ax)
    ax.axhline(15, color="#D62828", linestyle="--", linewidth=1.2, label="Blinkit SLA (15m)")
    ax.axhline(20, color="#FC8019", linestyle="--", linewidth=1.2, label="Instamart SLA (20m)")
    ax.axhline(30, color="#0078AD", linestyle="--", linewidth=1.2, label="JioMart SLA (30m)")
    ax.set_title("Delivery Time Distribution vs. Promised SLA Thresholds",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Platform", fontsize=11, fontweight="bold")
    ax.set_ylabel("Delivery Time (Minutes)", fontsize=11, fontweight="bold")
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    plt.savefig(chart_dir / "02_delivery_time_distribution.png")
    plt.close(fig)

    # Chart 3: Distance vs delivery time scatter
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sample_df = df.sample(min(len(df), 2000), random_state=42)
    sns.scatterplot(data=sample_df, x="delivery_distance_km", y="delivery_time_min",
                    hue="sla_status_label",
                    palette={"SLA Met": "#2A9D8F", "SLA Breached": "#E63946", "Cancelled": "#6C757D"},
                    alpha=0.70, s=45, ax=ax)
    ax.axvline(2.0, color="#1D3557", linestyle=":", linewidth=1.3, label="2 km Hyperlocal Boundary")
    ax.set_title("Distance (km) vs. Delivery Time — Dark-Store vs. Transit Bottlenecks",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Delivery Distance (km)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Delivery Time (Minutes)", fontsize=11, fontweight="bold")
    ax.legend(loc="upper left", frameon=True)
    plt.tight_layout()
    plt.savefig(chart_dir / "03_distance_vs_delay_scatter.png")
    plt.close(fig)

    # Chart 4: Peak-hour SLA breach heatmap
    fig, ax = plt.subplots(figsize=(11, 5.5))
    days_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    piv = (
        df.pivot_table(index="day_of_week", columns="order_hour",
                       values="sla_breached_flag",
                       aggfunc=lambda x: 100.0 * np.mean(x))
        .reindex([d for d in days_order if d in df["day_of_week"].unique()])
    )
    sns.heatmap(piv, cmap="YlOrRd", annot=False,
                cbar_kws={"label": "SLA Breach / Cancel Rate (%)"}, ax=ax)
    ax.set_title("Hourly & Weekly Congestion Heatmap (SLA Breach Rate %)",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Order Hour of Day (0–23)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Day of Week", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(chart_dir / "04_peak_hour_heatmap.png")
    plt.close(fig)

    # Chart 5: Rating cliff + feedback sentiment
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    df["duration_bucket"] = pd.cut(
        df["delivery_time_min"],
        bins=[0, 10, 15, 20, 30, 500],
        labels=["<=10m", "11-15m", "16-20m", "21-30m", ">30m"],
    )
    rating_by_dur = df.groupby("duration_bucket", observed=False)["service_rating"].mean()
    ax1.plot(rating_by_dur.index.astype(str), rating_by_dur.values,
             marker="o", linewidth=2.5, color="#1D3557", markersize=8)
    ax1.axhline(3.0, color="#E63946", linestyle="--", label="Critical Rating Cliff (3.0)")
    ax1.set_title("Service Rating Degradation by Delivery Duration",
                  fontsize=12, fontweight="bold")
    ax1.set_xlabel("Delivery Duration Bucket", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Average Customer Rating (1–5)", fontsize=10, fontweight="bold")
    ax1.set_ylim(1, 5.2)
    ax1.legend()
    fb_counts = df["feedback_category"].value_counts()
    sns.barplot(x=fb_counts.values, y=fb_counts.index, palette="viridis", ax=ax2)
    ax2.set_title("Customer Feedback NLP Complaint Breakdown",
                  fontsize=12, fontweight="bold")
    ax2.set_xlabel("Number of Orders", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Feedback Category", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(chart_dir / "05_rating_cliff_and_sentiment.png")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 4. ML MODELS
# ─────────────────────────────────────────────────────────────────────────────
def train_and_evaluate_ml_models(df: pd.DataFrame, out_dir: Path, chart_dir: Path) -> pd.DataFrame:
    print("[4/5] Training ML models for SLA Breach prediction...")
    feature_cols = [
        "delivery_distance_km", "order_value_inr", "discount_applied_inr",
        "delivery_charges_inr", "order_hour", "is_peak_hour", "discount_pct",
    ]
    cat_cols = ["platform", "payment_method", "product_category"]

    X = pd.get_dummies(df[feature_cols + cat_cols], drop_first=True).fillna(0.0)
    y = df["sla_breached_flag"].astype(int)

    if y.nunique() < 2:
        print("Warning: single-class target; skipping ML.")
        df["sla_breach_probability"] = y.astype(float)
        return df

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=5, random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.08, max_depth=4, random_state=42
        ),
    }

    metrics_rows = []
    fig, (ax_roc, ax_imp) = plt.subplots(1, 2, figsize=(13, 5.5))
    best_model, best_auc = None, -1.0

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_prob)
        metrics_rows.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
            "F1_Score": round(f1_score(y_test, y_pred, zero_division=0), 4),
            "ROC_AUC": round(auc, 4),
        })
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        ax_roc.plot(fpr, tpr, linewidth=2.2, label=f"{name} (AUC={auc:.3f})")
        if auc > best_auc:
            best_auc, best_model = auc, model

    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Baseline")
    ax_roc.set_title("ROC Curve Comparison — SLA Breach Prediction",
                     fontsize=12, fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate", fontsize=10, fontweight="bold")
    ax_roc.set_ylabel("True Positive Rate", fontsize=10, fontweight="bold")
    ax_roc.legend(loc="lower right", frameon=True)

    rf_model = models["Random Forest"]
    importances = (
        pd.Series(rf_model.feature_importances_, index=X.columns)
        .sort_values(ascending=True).tail(8)
    )
    importances.plot(kind="barh", color="#2A9D8F", ax=ax_imp, edgecolor="white")
    ax_imp.set_title("Random Forest — Top Predictors of SLA Breach",
                     fontsize=12, fontweight="bold")
    ax_imp.set_xlabel("Relative Feature Importance", fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig(chart_dir / "06_ml_model_comparison_and_importances.png")
    plt.close(fig)

    metrics_df = pd.DataFrame(metrics_rows).sort_values(by="ROC_AUC", ascending=False)
    metrics_df.to_csv(out_dir / "ml_model_metrics_scorecard.csv", index=False)
    print("\n--- ML Model Comparison Scorecard ---")
    print(metrics_df.to_string(index=False))

    df["sla_breach_probability"] = best_model.predict_proba(X)[:, 1].round(4)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 5. MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    out_dir = Path("outputs")
    chart_dir = out_dir / "charts"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_engineer_features(CSV_PATH)
    run_sql_analytics(df, out_dir)
    generate_eda_charts(df, chart_dir)
    df = train_and_evaluate_ml_models(df, out_dir, chart_dir)

    enriched_path = out_dir / "quick_commerce_enriched_powerbi.csv"
    df.to_csv(enriched_path, index=False)
    print(f"\n[5/5] Pipeline complete! Outputs saved to '{out_dir.resolve()}'")
    print(f"  Enriched CSV  : {enriched_path}")
    print(f"  SQL Reports   : {out_dir / 'sql_reports'}")
    print(f"  ML Scorecard  : {out_dir / 'ml_model_metrics_scorecard.csv'}")
    print(f"  Charts (6)    : {chart_dir}")


if __name__ == "__main__":
    main()
