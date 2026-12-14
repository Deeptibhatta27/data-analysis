import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = BASE_DIR
OUT_DIR = os.path.join(BASE_DIR, "processed")
os.makedirs(OUT_DIR, exist_ok=True)


def run_pipeline():
    print("1. Loading dimension tables (products, aisles, departments)...")
    products = pd.read_csv(
        f"{DATA_DIR}/products.csv",
        dtype={"product_id": "int32", "aisle_id": "int16", "department_id": "int8"},
    )
    aisles = pd.read_csv(f"{DATA_DIR}/aisles.csv", dtype={"aisle_id": "int16"})
    departments = pd.read_csv(f"{DATA_DIR}/departments.csv", dtype={"department_id": "int8"})

    prod_meta = (
        products.merge(aisles, on="aisle_id", how="left")
        .merge(departments, on="department_id", how="left")
        .set_index("product_id")[["department", "aisle", "product_name"]]
    )

    print("2. Loading orders table with memory downcasting...")
    dow_map = {0: "Sat", 1: "Sun", 2: "Mon", 3: "Tue", 4: "Wed", 5: "Thu", 6: "Fri"}
    orders = pd.read_csv(
        f"{DATA_DIR}/orders.csv",
        dtype={
            "order_id": "int32",
            "user_id": "int32",
            "order_number": "int16",
            "order_dow": "int8",
            "order_hour_of_day": "int8",
            "days_since_prior_order": "float32",
        },
    )
    orders["day_name"] = orders["order_dow"].map(dow_map)

    # Aggregation A: Temporal Heatmap (Day x Hour x Cadence bucket)
    orders["cadence_bucket"] = pd.cut(
        orders["days_since_prior_order"].fillna(-1),
        bins=[-2, -0.5, 7, 14, 30],
        labels=["First Order", "1–7 Days (Weekly)", "8–14 Days (Biweekly)", "15–30+ Days (Monthly+)"],
    )
    temporal_agg = (
        orders.groupby(
            ["order_dow", "day_name", "order_hour_of_day", "cadence_bucket"],
            observed=False,
            as_index=False,
        )
        .agg(order_count=("order_id", "count"))
    )
    temporal_agg.to_parquet(f"{OUT_DIR}/temporal_agg.parquet", index=False)

    # Aggregation B: Reorder Cadence by Day and Hour
    cadence_agg = (
        orders.dropna(subset=["days_since_prior_order"])
        .groupby(["order_dow", "day_name", "order_hour_of_day", "days_since_prior_order"], as_index=False)
        .agg(order_count=("order_id", "count"))
    )
    cadence_agg.to_parquet(f"{OUT_DIR}/cadence_agg.parquet", index=False)

    # Keep lightweight order lookup for timeframe filtering on line items
    order_lookup = orders[["order_id", "order_dow", "day_name", "order_hour_of_day"]].set_index("order_id")

    print("3. Streaming order_products__prior in chunks with timeframe & reorder slices...")
    dept_rows = []
    aisle_rows = []
    cart_rows = []

    chunk_iter = pd.read_csv(
        f"{DATA_DIR}/order_products__prior.csv",
        dtype={
            "order_id": "int32",
            "product_id": "int32",
            "add_to_cart_order": "int16",
            "reordered": "int8",
        },
        chunksize=2_000_000,
    )

    for idx, chunk in enumerate(chunk_iter):
        print(f"   Processing chunk {idx + 1}...")
        merged = chunk.join(prod_meta, on="product_id").join(order_lookup, on="order_id")

        d_grp = (
            merged.groupby(["order_dow", "order_hour_of_day", "reordered", "department"], as_index=False)
            .agg(total_items=("product_id", "count"))
        )
        dept_rows.append(d_grp)

        a_grp = (
            merged.groupby(["order_dow", "order_hour_of_day", "reordered", "department", "aisle"], as_index=False)
            .agg(total_items=("product_id", "count"))
        )
        aisle_rows.append(a_grp)

        c_sub = merged[merged["add_to_cart_order"] <= 30]
        c_grp = (
            c_sub.groupby(["order_dow", "order_hour_of_day", "reordered", "add_to_cart_order"], as_index=False)
            .agg(total_items=("product_id", "count"))
        )
        cart_rows.append(c_grp)

    dept_df = (
        pd.concat(dept_rows, ignore_index=True)
        .groupby(["order_dow", "order_hour_of_day", "reordered", "department"], as_index=False)
        .agg(total_items=("total_items", "sum"))
    )
    dept_df.to_parquet(f"{OUT_DIR}/dept_agg.parquet", index=False)

    aisle_df = (
        pd.concat(aisle_rows, ignore_index=True)
        .groupby(["order_dow", "order_hour_of_day", "reordered", "department", "aisle"], as_index=False)
        .agg(total_items=("total_items", "sum"))
    )
    aisle_df.to_parquet(f"{OUT_DIR}/aisle_agg.parquet", index=False)

    cart_df = (
        pd.concat(cart_rows, ignore_index=True)
        .groupby(["order_dow", "order_hour_of_day", "reordered", "add_to_cart_order"], as_index=False)
        .agg(total_items=("total_items", "sum"))
    )
    cart_df.to_parquet(f"{OUT_DIR}/cart_pos_agg.parquet", index=False)

    kpis = pd.DataFrame(
        [
            {
                "total_orders": int(len(orders)),
                "unique_users": int(orders["user_id"].nunique()),
                "total_products": int(len(products)),
            }
        ]
    )
    kpis.to_parquet(f"{OUT_DIR}/kpis.parquet", index=False)
    print(f"Done! Filtered & aggregated files saved to {OUT_DIR}.")


if __name__ == "__main__":
    run_pipeline()