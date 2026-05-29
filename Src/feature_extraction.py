from pyspark.sql import Window

from pyspark.sql.functions import (
    col,
    max,
    month,
    dayofweek,
    datediff,
    count,
    when
)


def engineer_contextual_features(
    transactions_df
):

    transactions_df = transactions_df.withColumn(
        "purchase_month",
        month(col("t_dat"))
    )

    transactions_df = transactions_df.withColumn(
        "purchase_day_of_week",
        dayofweek(col("t_dat"))
    )

    customer_window = Window.partitionBy(
        "customer_id"
    )

    transactions_df = transactions_df.withColumn(
        "latest_purchase_date",

        max("t_dat").over(
            customer_window
        )
    )

    transactions_df = transactions_df.withColumn(
        "recency_days",

        datediff(
            col("latest_purchase_date"),
            col("t_dat")
        )
    )

    transactions_df = transactions_df.withColumn(
        "recency_bucket",

        when(
            col("recency_days") <= 7,
            "very_recent"
        ).when(
            col("recency_days") <= 30,
            "recent"
        ).otherwise(
            "stale"
        )
    )

    item_window = Window.partitionBy(
        "article_id"
    )

    transactions_df = transactions_df.withColumn(
        "purchase_count",

        count(
            "article_id"
        ).over(item_window)
    )

    transactions_df = transactions_df.withColumn(
        "popularity_tier",

        when(
            col("purchase_count") >= 500,
            "mega_viral"
        ).when(
            col("purchase_count") >= 100,
            "trending"
        ).otherwise(
            "baseline"
        )
    )

    return transactions_df


def extract_vocabularies(df):

    user_vocab = [

        str(r["customer_id"])

        for r in df.select(
            "customer_id"
        ).distinct().collect()
    ]

    item_vocab = [

        str(r["article_id"])

        for r in df.select(
            "article_id"
        ).distinct().collect()
    ]

    return user_vocab, item_vocab