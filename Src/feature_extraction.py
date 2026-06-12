from pyspark.sql import Window
from pyspark.sql.functions import (
    col,
    month,
    dayofweek,
    max,
    count,
    datediff,
    expr
)

def engineer_contextual_features(df):

    # Month Feature
    df = df.withColumn(
        "purchase_month",
        month(col("t_dat"))
    )

    # Day Of Week Feature
    df = df.withColumn(
        "purchase_day_of_week",
        dayofweek(col("t_dat"))
    )

    # Global Recency
    latest_date = df.select(
        max("t_dat")
    ).collect()[0][0]

    df = df.withColumn(
        "days_to_latest",
        datediff(
            expr(
                f"CAST('{latest_date}' AS DATE)"
            ),
            col("t_dat")
        )
    )

    # Customer Recency
    customer_window = Window.partitionBy(
        "customer_id"
    )

    df = df.withColumn(
        "latest_purchase_date",
        max("t_dat").over(
            customer_window
        )
    )

    df = df.withColumn(
        "customer_recency_days",
        datediff(
            col("latest_purchase_date"),
            col("t_dat")
        )
    )

    # Product Popularity
    article_window = (
        Window.partitionBy("article_id")
        .orderBy("t_dat")
        .rowsBetween(
            Window.unboundedPreceding,
            0
        )
    )

    df = df.withColumn(
        "product_popularity",
        count("*").over(
            article_window
        )
    )

    return df


def extract_vocabularies(df):

    user_vocab = [
        str(r["customer_id"])
        for r in (
            df.select("customer_id")
            .distinct()
            .collect()
        )
    ]

    item_vocab = [
        str(r["article_id"])
        for r in (
            df.select("article_id")
            .distinct()
            .collect()
        )
    ]

    return (
        user_vocab,
        item_vocab
    )