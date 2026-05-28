from pyspark.sql import Window
from pyspark.sql.functions import (
    col,
    max,
    datediff,
    hour,
    dayofweek,
    count,
    when
)

def engineer_contextual_features(df):

    print(" Engineering Contextual Features via PySpark ---")

    # 1. Time of Purchase Features
    df_with_time = df.withColumn(
        "purchase_day_of_week",
        dayofweek(col("t_dat")).cast("string")
    ).withColumn(
        "purchase_month",
        col("t_dat").substr(6, 2)
    )

    # 2. Recency Feature
    max_date_row = df_with_time.select(max("t_dat")).collect()

    user_window = Window.partitionBy("user_id")

    df_with_recency = df_with_time.withColumn(
        "user_max_date",
        max("t_dat").over(user_window)
    ).withColumn(
        "recency_days",
        datediff(col("user_max_date"), col("t_dat"))
    ).withColumn(
        "recency_bucket",
        when(col("recency_days") <= 7, "very_recent")
        .when(col("recency_days") <= 30, "recent")
        .otherwise("stale")
    )

    # 3. Product Popularity
    item_popularity_window = Window.partitionBy("article_id")

    df_final_context = df_with_recency.withColumn(
        "item_total_sales_count",
        count("article_id").over(item_popularity_window)
    ).withColumn(
        "product_popularity_tier",
        when(col("item_total_sales_count") >= 500, "mega_viral")
        .when(col("item_total_sales_count") >= 100, "trending")
        .otherwise("baseline")
    )

    print("Contextual Feature Processing Complete.")

    return df_final_context


def extract_vocabularies(df):

    print("--- Extracting Categorical & Contextual Feature Vocabularies ---")

    user_list = [
        str(r["user_id"])
        for r in df.select("user_id").distinct().collect()
        if r["user_id"] is not None
    ]

    article_list = [
        str(r["article_id"])
        for r in df.select("article_id").distinct().collect()
        if r["article_id"] is not None
    ]

    age_list = [
        str(int(float(r["user_age"])))
        for r in df.select("user_age").distinct().collect()
        if r["user_age"] is not None
    ]

    garment_list = [
        str(r["garment_type"])
        for r in df.select("garment_type").distinct().collect()
        if r["garment_type"] is not None
    ]

    day_list = [
        str(r["purchase_day_of_week"])
        for r in df.select("purchase_day_of_week").distinct().collect()
        if r["purchase_day_of_week"] is not None
    ]

    popularity_tiers = [
        str(r["product_popularity_tier"])
        for r in df.select("product_popularity_tier").distinct().collect()
        if r["product_popularity_tier"] is not None
    ]

    recency_tiers = [
        str(r["recency_bucket"])
        for r in df.select("recency_bucket").distinct().collect()
        if r["recency_bucket"] is not None
    ]

    return {
        "user_ids": user_list,
        "article_ids": article_list,
        "ages": age_list,
        "garment_types": garment_list,
        "purchase_days": day_list,
        "popularity_tiers": popularity_tiers,
        "recency_tiers": recency_tiers
    }