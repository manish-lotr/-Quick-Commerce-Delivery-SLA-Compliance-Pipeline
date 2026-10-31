"""
Quick-Commerce Delivery & SLA Analysis — Complete EDA, SQL, Charts & ML Pipeline
Designed for execution in IBM Bob IDE / Bob Shell
Dataset: E-Commerce Analytics: Swiggy, Zomato, Blinkit (Kaggle)
https://www.kaggle.com/datasets/logiccraftbyhimanshi/e-commerce-analytics-swiggy-zomato-blinkit
"""

import glob
import os
import sqlite3
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# Set visual style for publication-ready charts
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
sns.set_theme(style="whitegrid", palette="deep")

BRAND_COLORS = {
    "Blinkit": "#F8CB46",
    "Swiggy Instamart": "#FC8019",
    "JioMart": "#0078AD",
}


def locate_dataset() -> Path:
    """Finds the Kaggle Quick-Commerce CSV in the current workspace or data/ folder."""
    preferred_names = [
        "ecommerce_delivery_analytics.csv",
        "raw_ecommerce_delivery_analytics.csv",
        "quick_commerce_cleaned.csv",
        "data/ecommerce_delivery_analytics.csv",
        "data/raw_ecommerce_delivery_analytics.csv",
    ]
    for name in preferred_names:
        p = Path(name)
        if p.exists():
            return p

    # Fallback: find any CSV containing the required columns
    for csv_file in sorted(glob.glob("**/*.csv", recursive=True)):
        if "enriched" in csv_file or "sql_reports" in csv_file or "model_metrics" in csv_file:
            continue
        try:
            sample = pd.read_csv(csv_file, nrows=2)
            if any("Order" in c or "Platform" in c or "platform" in c for c in sample.columns):
                return Path(csv_file)
        except Exception:
            continue

    raise FileNotFoundError(
        "Could not find the Kaggle CSV dataset in the project folder. "
        "Please download 'E-Commerce Analytics: Swiggy, Zomato, Blinkit' from Kaggle "
        "and save it as 'ecommerce_delivery_analytics.csv' in your IBM Bob workspace root."
    )


def load_and_engineer_features(csv_path: Path) -> pd.DataFrame:
    """Loads raw CSV, cleans records, and engineers SLA, speed, and NLP sentiment features."""
    print(f"[1/5] Loading dataset from: {csv_path}")
    df = pd.read_csv(csv_path)

    col_map = {
        "Order ID": "order_id",
        "Platform": "platform",
        "Order Date & Time": "order_datetime",
        "Delivery Time (Minutes)": "delivery_time_min",
        "Customer Feedback": "customer_feedback",
        "Service Rating": "service_rating",
        "Delivery Distance (km)": "delivery_distance_km",
        "Payment Method": "payment_method",
        "Order Value (INR)": "order_value_inr",
        "Discount Applied (INR)": "discount_applied_inr",
        "Delivery Charges (INR)": "delivery_charges_inr",
        "Order Status": "order_status",
    }
    df = df.rename(columns=col_map)

    # Clean strings and duplicates
    for str_col in ["platform", "payment_method", "order_status"]:
        if str_col in df.columns:
            df[str_col] = df[str_col].astype(str).str.strip()

    if "order_id" in df.columns:
        df = df.drop_duplicates(subset=["order_id"]).copy()

    # Parse timestamps
    df["order_datetime"] = pd.to_datetime(df["order_datetime"], errors="coerce")
    if df["order_datetime"].isna().all():
        df["order_datetime"] = pd.date_range("2026-01-01 08:00:00", periods=len(df), freq="17min")

    # Fill missing numeric/text fields safely
    df["discount_applied_inr"] = pd.to_numeric(df.get("discount_applied_inr", 0), errors="coerce").fillna(0.0)
    df["delivery_charges_inr"] = pd.to_numeric(df.get("delivery_charges_inr", 0), errors="coerce").fillna(0.0)
    df["order_value_inr"] = pd.to_numeric(df["order_value_inr"], errors="coerce")
    df["delivery_time_min"] = pd.to_numeric(df["delivery_time_min"], errors="coerce")
    df["delivery_distance_km"] = pd.to_numeric(df["delivery_distance_km"], errors="coerce")
    df["service_rating"] = pd.to_numeric(df["service_rating"], errors="coerce")
    df["customer_feedback"] = df.get("customer_feedback", "No Feedback").fillna("No Feedback").astype(str)

    df = df.dropna(subset=["delivery_time_min", "delivery_distance_km", "order_value_inr"]).copy()

    # SLA Target & Compliance Flags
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

    # Operational Speed & Unit Economics
    df["mins_per_km"] = (
        df["delivery_time_min"] / df["delivery_distance_km"].replace(0, np.nan)
    ).round(2)
    df["net_revenue_inr"] = (
        df["order_value_inr"] - df["discount_applied_inr"] + df["delivery_charges_inr"]
    ).round(2)
    df["discount_pct"] = (
        100.0 * df["discount_applied_inr"] / df["order_value_inr"].replace(0, np.nan)
    ).fillna(0.0).round(2)

    # Temporal Features
    df["order_hour"] = df["order_datetime"].dt.hour
    df["day_of_week"] = df["order_datetime"].dt.day_name()
    df["is_peak_hour"] = df["order_hour"].isin([7, 8, 9, 10, 18, 19, 20, 21, 22]).astype(int)

    df["time_slot"] = np.select(
        [
            df["order_hour"].between(7, 10),
            df["order_hour"].between(11, 17),
            df["order_hour"].between(18, 22),
        ],
        [
            "Morning Peak (07–10)",
            "Afternoon (11–17)",
            "Evening Peak (18–22)",
        ],
        default="Late Night (23–06)",
    )

    df["distance_band"] = pd.cut(
        df["delivery_distance_km"],
        bins=[-0.01, 2.0, 4.0, 6.0, 100.0],
        labels=["0–2 km (Hyperlocal)", "2–4 km (Standard)", "4–6 km (Extended)", "> 6 km (Long Range)"],
    )

    # NLP Keyword Categorization on Customer Feedback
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


def run_sql_analytics(df: pd.DataFrame, out_dir: Path) -> None:
    """Loads cleaned DataFrame into SQLite and runs analytical SQL queries."""
    print("[2/5] Running SQLite analytical queries...")
    sql_dir = out_dir / "sql_reports"
    sql_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "quick_commerce_sla.db"

    with sqlite3.connect(db_path) as conn:
        df.to_sql("quick_commerce_orders", conn, if_exists="replace", index=False)

        q1_platform_scorecard = """
        SELECT
            platform,
            COUNT(order_id) AS total_orders,
            ROUND(AVG(delivery_time_min), 2) AS avg_delivery_time_min,
            ROUND(AVG(delivery_distance_km), 2) AS avg_distance_km,
            ROUND(AVG(mins_per_km), 2) AS avg_mins_per_km,
            ROUND(100.0 * SUM(CASE WHEN sla_status_label = 'SLA Met' THEN 1 ELSE 0 END) /
                  NULLIF(SUM(CASE WHEN sla_status_label <> 'Cancelled' THEN 1 ELSE 0 END), 0), 2) AS on_time_sla_pct,
            ROUND(100.0 * SUM(CASE WHEN sla_status_label = 'Cancelled' THEN 1 ELSE 0 END) / COUNT(order_id), 2) AS cancellation_rate_pct,
            ROUND(AVG(service_rating), 2) AS avg_service_rating,
            ROUND(SUM(net_revenue_inr), 2) AS total_net_revenue_inr
        FROM quick_commerce_orders
        GROUP BY platform
        ORDER BY on_time_sla_pct DESC;
        """
        res1 = pd.read_sql_query(q1_platform_scorecard, conn)
        res1.to_csv(sql_dir / "01_platform_sla_scorecard.csv", index=False)
        print("\n--- SQL Query 1: Platform SLA Scorecard ---")
        print(res1.to_string(index=False))

        q2_distance_bottlenecks = """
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
        """
        res2 = pd.read_sql_query(q2_distance_bottlenecks, conn)
        res2.to_csv(sql_dir / "02_distance_tier_bottlenecks.csv", index=False)

        q3_rating_cliff = """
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
            ROUND(100.0 * SUM(CASE WHEN service_rating <= 2 THEN 1 ELSE 0 END) / COUNT(order_id), 2) AS low_rating_pct
        FROM quick_commerce_orders
        WHERE sla_status_label <> 'Cancelled'
        GROUP BY delivery_duration_bucket
        ORDER BY delivery_duration_bucket;
        """
        res3 = pd.read_sql_query(q3_rating_cliff, conn)
        res3.to_csv(sql_dir / "03_delivery_delay_vs_rating_cliff.csv", index=False)
        print("\n--- SQL Query 3: Delivery Delay vs. Customer Rating Cliff ---")
        print(res3.to_string(index=False))


def generate_eda_charts(df: pd.DataFrame, chart_dir: Path) -> None:
    """Generates 5 EDA & Operational visualization charts saved to outputs/charts/."""
    print("[3/5] Generating EDA charts and operational visualizations...")
    chart_dir.mkdir(parents=True, exist_ok=True)

    # Chart 1: Platform SLA Status Stacked Breakdown & Average Delivery Time
    fig, ax1 = plt.subplots(figsize=(10, 5.5))
    status_ct = (
        pd.crosstab(df["platform"], df["sla_status_label"], normalize="index") * 100
    ).reindex(columns=["SLA Met", "SLA Breached", "Cancelled"], fill_value=0)

    status_ct.plot(
        kind="bar",
        stacked=True,
        color=["#2A9D8F", "#E76F51", "#264653"],
        ax=ax1,
        width=0.55,
        edgecolor="white",
    )
    ax1.set_title("Platform SLA Compliance Breakdown & Average Delivery Time", fontsize=13, fontweight="bold", pad=12)
    ax1.set_xlabel("Quick-Commerce Platform", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Share of Orders (%)", fontsize=11, fontweight="bold")
    ax1.set_xticklabels(status_ct.index, rotation=0, fontsize=10)
    ax1.set_ylim(0, 115)
    ax1.legend(loc="upper left", frameon=True, title="Fulfillment Status")

    ax2 = ax1.twinx()
    avg_times = df.groupby("platform")["delivery_time_min"].mean().reindex(status_ct.index)
    ax2.plot(
        range(len(avg_times)),
        avg_times.values,
        color="#F4A261",
        marker="o",
        linewidth=2.5,
        markersize=8,
        label="Avg Delivery Time (Min)",
    )
    for idx, val in enumerate(avg_times.values):
        ax2.annotate(
            f"{val:.1f} min",
            (idx, val),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontweight="bold",
            color="#D62828",
        )
    ax2.set_ylabel("Average Delivery Time (Minutes)", fontsize=11, fontweight="bold", color="#D62828")
    ax2.grid(False)
    plt.tight_layout()
    plt.savefig(chart_dir / "01_platform_sla_compliance.png")
    plt.close(fig)

    # Chart 2: Delivery Time Violin + Boxplot Distribution by Platform
    fig, ax = plt.subplots(figsize=(10, 5.5))
    palette_map = {p: BRAND_COLORS.get(p, "#457B9D") for p in df["platform"].unique()}
    sns.violinplot(
        data=df,
        x="platform",
        y="delivery_time_min",
        palette=palette_map,
        inner="box",
        cut=0,
        ax=ax,
    )
    ax.axhline(15, color="#D62828", linestyle="--", linewidth=1.2, label="Blinkit SLA (15m)")
    ax.axhline(20, color="#FC8019", linestyle="--", linewidth=1.2, label="Instamart SLA (20m)")
    ax.axhline(30, color="#0078AD", linestyle="--", linewidth=1.2, label="JioMart SLA (30m)")
    ax.set_title("Delivery Time Distribution vs. Promised SLA Thresholds", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Platform", fontsize=11, fontweight="bold")
    ax.set_ylabel("Delivery Time (Minutes)", fontsize=11, fontweight="bold")
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    plt.savefig(chart_dir / "02_delivery_time_distribution.png")
    plt.close(fig)

    # Chart 3: Distance vs. Delivery Time Scatter (Isolating Dark-Store vs. Transit Delays)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sample_df = df.sample(min(len(df), 1500), random_state=42)
    sns.scatterplot(
        data=sample_df,
        x="delivery_distance_km",
        y="delivery_time_min",
        hue="sla_status_label",
        palette={"SLA Met": "#2A9D8F", "SLA Breached": "#E63946", "Cancelled": "#6C757D"},
        alpha=0.75,
        s=55,
        ax=ax,
    )
    ax.axvline(2.0, color="#1D3557", linestyle=":", linewidth=1.3, label="2 km Hyperlocal Boundary")
    ax.set_title("Delivery Distance (km) vs. Delivery Time: Dark-Store vs. Transit Bottlenecks", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Delivery Distance (km)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Delivery Time (Minutes)", fontsize=11, fontweight="bold")
    ax.legend(loc="upper left", frameon=True)
    plt.tight_layout()
    plt.savefig(chart_dir / "03_distance_vs_delay_scatter.png")
    plt.close(fig)

    # Chart 4: Peak-Hour & Day-of-Week SLA Breach Heatmap
    fig, ax = plt.subplots(figsize=(11, 5.5))
    days_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    piv = (
        df.pivot_table(
            index="day_of_week",
            columns="order_hour",
            values="sla_breached_flag",
            aggfunc=lambda x: 100.0 * np.mean(x),
        )
        .reindex([d for d in days_order if d in df["day_of_week"].unique()])
    )
    sns.heatmap(piv, cmap="YlOrRd", annot=False, cbar_kws={"label": "SLA Breach / Cancel Rate (%)"}, ax=ax)
    ax.set_title("Hourly & Weekly Congestion Heatmap (SLA Breach Rate %)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Order Hour of Day (0–23)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Day of Week", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(chart_dir / "04_peak_hour_heatmap.png")
    plt.close(fig)

    # Chart 5: Customer Rating Cliff & Feedback Sentiment Themes
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    df["duration_bucket"] = pd.cut(
        df["delivery_time_min"],
        bins=[0, 10, 15, 20, 30, 500],
        labels=["<=10m", "11-15m", "16-20m", "21-30m", ">30m"],
    )
    rating_by_dur = df.groupby("duration_bucket", observed=False)["service_rating"].mean()
    ax1.plot(
        rating_by_dur.index.astype(str),
        rating_by_dur.values,
        marker="o",
        linewidth=2.5,
        color="#1D3557",
        markersize=8,
    )
    ax1.axhline(3.0, color="#E63946", linestyle="--", label="Critical Rating Cliff (3.0)")
    ax1.set_title("Service Rating Degradation by Delivery Duration", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Delivery Duration Bucket", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Average Customer Rating (1–5)", fontsize=10, fontweight="bold")
    ax1.set_ylim(1, 5.2)
    ax1.legend()

    fb_counts = df["feedback_category"].value_counts()
    sns.barplot(
        x=fb_counts.values,
        y=fb_counts.index,
        palette="viridis",
        ax=ax2,
    )
    ax2.set_title("Customer Feedback NLP Complaint Breakdown", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Number of Orders", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Feedback Category", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(chart_dir / "05_rating_cliff_and_sentiment.png")
    plt.close(fig)


def train_and_evaluate_ml_models(df: pd.DataFrame, out_dir: Path, chart_dir: Path) -> pd.DataFrame:
    """Trains Logistic Regression, Random Forest, and Gradient Boosting models for SLA Breach risk."""
    print("[4/5] Training & evaluating Machine Learning models for SLA Breach prediction...")
    feature_cols = [
        "delivery_distance_km",
        "order_value_inr",
        "discount_applied_inr",
        "delivery_charges_inr",
        "order_hour",
        "is_peak_hour",
        "discount_pct",
    ]
    cat_cols = [c for c in ["platform", "payment_method"] if c in df.columns]

    X = pd.get_dummies(df[feature_cols + cat_cols], drop_first=True).fillna(0.0)
    y = df["sla_breached_flag"].astype(int)

    # Guard against single-class edge cases in tiny sample files
    if y.nunique() < 2:
        print("Warning: Target variable has only 1 class in this dataset sample; skipping ML split.")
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

    best_model = None
    best_auc = -1.0

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_prob)

        metrics_rows.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1_Score": round(f1, 4),
            "ROC_AUC": round(auc, 4),
        })

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        ax_roc.plot(fpr, tpr, linewidth=2.2, label=f"{name} (AUC = {auc:.3f})")

        if auc > best_auc:
            best_auc = auc
            best_model = model

    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Baseline")
    ax_roc.set_title("ROC Curve Comparison — SLA Breach Prediction", fontsize=12, fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate", fontsize=10, fontweight="bold")
    ax_roc.set_ylabel("True Positive Rate", fontsize=10, fontweight="bold")
    ax_roc.legend(loc="lower right", frameon=True)

    # Plot Random Forest Feature Importances
    rf_model = models["Random Forest"]
    importances = (
        pd.Series(rf_model.feature_importances_, index=X.columns)
        .sort_values(ascending=True)
        .tail(8)
    )
    importances.plot(kind="barh", color="#2A9D8F", ax=ax_imp, edgecolor="white")
    ax_imp.set_title("Random Forest — Top Predictors of SLA Breach", fontsize=12, fontweight="bold")
    ax_imp.set_xlabel("Relative Feature Importance", fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig(chart_dir / "06_ml_model_comparison_and_importances.png")
    plt.close(fig)

    metrics_df = pd.DataFrame(metrics_rows).sort_values(by="ROC_AUC", ascending=False)
    metrics_df.to_csv(out_dir / "ml_model_metrics_scorecard.csv", index=False)
    print("\n--- Machine Learning Model Comparison Scorecard ---")
    print(metrics_df.to_string(index=False))

    # Score full dataset using the best model for Power BI export
    df["sla_breach_probability"] = best_model.predict_proba(X)[:, 1].round(4)
    return df


def main() -> None:
    out_dir = Path("outputs")
    chart_dir = out_dir / "charts"
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = locate_dataset()
    df = load_and_engineer_features(csv_path)
    run_sql_analytics(df, out_dir)
    generate_eda_charts(df, chart_dir)
    df = train_and_evaluate_ml_models(df, out_dir, chart_dir)

    enriched_path = out_dir / "quick_commerce_enriched_powerbi.csv"
    df.to_csv(enriched_path, index=False)
    print(f"\n[5/5] Pipeline complete! All outputs saved to '{out_dir.resolve()}':")
    print(f"  - Enriched Power BI CSV : {enriched_path}")
    print(f"  - SQL Reports Folder    : {out_dir / 'sql_reports'}")
    print(f"  - ML Scorecard CSV      : {out_dir / 'ml_model_metrics_scorecard.csv'}")
    print(f"  - 6 High-Res Charts     : {chart_dir}")


if __name__ == "__main__":
    main()