from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")


def load_olist_datasets(data_dir: str = ".") -> dict[str, pd.DataFrame]:
    """قراءة جميع ملفات Olist التسعة."""
    p = Path(data_dir)
    required_files = {
        "orders": "olist_orders_dataset.csv",
        "order_items": "olist_order_items_dataset.csv",
        "products": "olist_products_dataset.csv",
        "category_translation": "product_category_name_translation.csv",
        "customers": "olist_customers_dataset.csv",
        "sellers": "olist_sellers_dataset.csv",
        "payments": "olist_order_payments_dataset.csv",
        "reviews": "olist_order_reviews_dataset.csv",
        "geolocation": "olist_geolocation_dataset.csv",
    }

    datasets = {}
    for key, filename in required_files.items():
        filepath = p / filename
        if not filepath.exists():
            raise FileNotFoundError(f"الملف غير موجود: {filepath}")
        datasets[key] = pd.read_csv(filepath)

    return datasets


def clean_and_build_sales_df(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """دمج الجداول وتنظيف البيانات للتحليل البيعي."""
    orders = datasets["orders"].drop_duplicates(subset=["order_id"]).copy()
    items = datasets["order_items"].drop_duplicates().copy()
    products = datasets["products"].drop_duplicates(subset=["product_id"]).copy()
    cat_trans = datasets["category_translation"].drop_duplicates(subset=["product_category_name"]).copy()
    customers = datasets["customers"].drop_duplicates(subset=["customer_id"]).copy()

    # تعريب/توحيد أسماء الفئات
    products_cat = products.merge(cat_trans, on="product_category_name", how="left")
    products_cat["category"] = (
        products_cat["product_category_name_english"]
        .fillna(products_cat["product_category_name"])
        .fillna("unknown")
        .astype(str)
        .str.strip()
    )

    df = (
        items.merge(
            orders[["order_id", "customer_id", "order_status", "order_purchase_timestamp"]],
            on="order_id",
            how="left",
        )
        .merge(products_cat[["product_id", "category"]], on="product_id", how="left")
        .merge(
            customers[["customer_id", "customer_city", "customer_state"]],
            on="customer_id",
            how="left",
        )
    )

    # استبعاد الطلبات الملغاة أو غير المتاحة أو التي لم تُنشأ فعليًا
    valid_statuses = ["delivered", "shipped", "approved", "invoiced", "processing"]
    df = df[df["order_status"].isin(valid_statuses)].copy()

    df["order_purchase_timestamp"] = pd.to_datetime(
        df["order_purchase_timestamp"], errors="coerce"
    )
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["freight_value"] = pd.to_numeric(df["freight_value"], errors="coerce").fillna(0.0)

    df = df.dropna(subset=["order_purchase_timestamp", "price", "product_id"])
    df = df[df["price"] >= 0]

    df["category"] = df["category"].fillna("unknown")
    df["customer_state"] = df["customer_state"].fillna("unknown").astype(str).str.strip()
    df["item_total_value"] = df["price"] + df["freight_value"]

    df["year_month"] = df["order_purchase_timestamp"].dt.to_period("M").astype(str)
    df["year_week"] = df["order_purchase_timestamp"].dt.to_period("W").astype(str)

    return df


def analyze_sales(df: pd.DataFrame) -> dict:
    """حساب جميع مؤشرات Module 1: Sales Analytics."""
    total_revenue = float(df["price"].sum())
    total_gmv = float(df["item_total_value"].sum())

    price_series = df["price"]
    stats_summary = {
        "count": int(price_series.count()),
        "mean": float(price_series.mean()),
        "median": float(price_series.median()),
        "std": float(price_series.std()),
        "min": float(price_series.min()),
        "q25": float(price_series.quantile(0.25)),
        "q75": float(price_series.quantile(0.75)),
        "max": float(price_series.max()),
    }

    product_perf = (
        df.groupby(["product_id", "category"], as_index=False)
        .agg(
            total_revenue=("price", "sum"),
            total_gmv=("item_total_value", "sum"),
            units_sold=("order_item_id", "count"),
            orders_count=("order_id", "nunique"),
            avg_price=("price", "mean"),
        )
        .sort_values("total_revenue", ascending=False)
    )

    category_perf = (
        df.groupby("category", as_index=False)
        .agg(
            total_revenue=("price", "sum"),
            total_gmv=("item_total_value", "sum"),
            units_sold=("order_item_id", "count"),
            orders_count=("order_id", "nunique"),
            avg_price=("price", "mean"),
        )
        .sort_values("total_revenue", ascending=False)
    )
    category_perf["revenue_share_%"] = (
        category_perf["total_revenue"] / total_revenue * 100
    ).round(2)

    region_perf = (
        df.groupby("customer_state", as_index=False)
        .agg(
            total_revenue=("price", "sum"),
            total_gmv=("item_total_value", "sum"),
            units_sold=("order_item_id", "count"),
            orders_count=("order_id", "nunique"),
        )
        .sort_values("total_revenue", ascending=False)
    )
    region_perf["revenue_share_%"] = (
        region_perf["total_revenue"] / total_revenue * 100
    ).round(2)

    monthly_trend = (
        df.groupby("year_month", as_index=False)
        .agg(
            total_revenue=("price", "sum"),
            total_gmv=("item_total_value", "sum"),
            orders_count=("order_id", "nunique"),
        )
        .sort_values("year_month")
    )
    monthly_trend["mom_growth_%"] = (
        monthly_trend["total_revenue"].pct_change() * 100
    ).round(2)

    weekly_trend = (
        df.groupby("year_week", as_index=False)
        .agg(
            total_revenue=("price", "sum"),
            total_gmv=("item_total_value", "sum"),
            orders_count=("order_id", "nunique"),
        )
        .sort_values("year_week")
    )
    weekly_trend["wow_growth_%"] = (
        weekly_trend["total_revenue"].pct_change() * 100
    ).round(2)

    return {
        "total_revenue": total_revenue,
        "total_gmv": total_gmv,
        "unique_orders": int(df["order_id"].nunique()),
        "total_items": int(len(df)),
        "stats": stats_summary,
        "product_perf": product_perf,
        "top_products": product_perf.head(10),
        "bottom_products": product_perf.tail(10).sort_values("total_revenue", ascending=True),
        "category_perf": category_perf,
        "region_perf": region_perf,
        "monthly_trend": monthly_trend,
        "weekly_trend": weekly_trend,
    }


def save_outputs_and_charts(results: dict, out_dir: str = "module1_outputs"):
    """حفظ الجداول والرسوم البيانية."""
    out_path = Path(out_dir)
    tables_dir = out_path / "tables"
    charts_dir = out_path / "charts"
    tables_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)

    for key in [
        "product_perf",
        "category_perf",
        "region_perf",
        "monthly_trend",
        "weekly_trend",
    ]:
        results[key].to_csv(tables_dir / f"{key}.csv", index=False)

    # Top Categories
    plt.figure(figsize=(11, 6))
    top_cat = results["category_perf"].head(10)
    sns.barplot(data=top_cat, x="total_revenue", y="category", palette="viridis")
    plt.title("Top 10 Categories by Product Revenue")
    plt.xlabel("Revenue (BRL)")
    plt.ylabel("Category")
    plt.tight_layout()
    plt.savefig(charts_dir / "top_categories.png", dpi=200)
    plt.close()

    # Top States
    plt.figure(figsize=(11, 5))
    top_reg = results["region_perf"].head(10)
    sns.barplot(data=top_reg, x="customer_state", y="total_revenue", palette="magma")
    plt.title("Top 10 States by Product Revenue")
    plt.xlabel("State")
    plt.ylabel("Revenue (BRL)")
    plt.tight_layout()
    plt.savefig(charts_dir / "top_states.png", dpi=200)
    plt.close()

    # Monthly Trend
    plt.figure(figsize=(13, 5))
    m_df = results["monthly_trend"]
    sns.lineplot(data=m_df, x="year_month", y="total_revenue", marker="o")
    plt.title("Monthly Sales Trend")
    plt.xlabel("Month")
    plt.ylabel("Revenue (BRL)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(charts_dir / "monthly_trend.png", dpi=200)
    plt.close()

    # Weekly Trend
    plt.figure(figsize=(14, 5))
    w_df = results["weekly_trend"]
    ax = sns.lineplot(data=w_df, x="year_week", y="total_revenue", marker=".")
    plt.title("Weekly Sales Trend")
    plt.xlabel("Week")
    plt.ylabel("Revenue (BRL)")
    plt.xticks(rotation=60)
    ticks = ax.get_xticks()
    ax.set_xticks(ticks[::5])
    plt.tight_layout()
    plt.savefig(charts_dir / "weekly_trend.png", dpi=200)
    plt.close()


def main(data_dir: str = "."):
    datasets = load_olist_datasets(data_dir)
    clean_df = clean_and_build_sales_df(datasets)
    results = analyze_sales(clean_df)
    save_outputs_and_charts(results)

    print(f"Total Product Revenue: {results['total_revenue']:,.2f} BRL")
    print(f"Total GMV (Price + Freight): {results['total_gmv']:,.2f} BRL")
    print(f"Unique Orders: {results['unique_orders']:,} | Sold Items: {results['total_items']:,}")
    print("\nTop 5 Categories:\n", results["category_perf"].head(5).to_string(index=False))
    print("\nTop 5 States:\n", results["region_perf"].head(5).to_string(index=False))


if __name__ == "__main__":
    main(".")