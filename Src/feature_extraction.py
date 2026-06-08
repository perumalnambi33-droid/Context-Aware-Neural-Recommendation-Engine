from pyspark.sql import Window

from pyspark.sql.functions import (
    col,
    month,
    dayofweek,
    max,
    count,
    datediff
)


def engineer_contextual_features(df):

    df = df.withColumn(
        "purchase_month",
        month(col("t_dat"))
    )

    df = df.withColumn(
        "purchase_day_of_week",
        dayofweek(col("t_dat"))
    )

    customer_window = Window.partitionBy(
        "customer_id"
    )

    df = df.withColumn(
        "latest_purchase_date",
        max("t_dat").over(customer_window)
    )

    df = df.withColumn(
        "recency_days",
        datediff(
            col("latest_purchase_date"),
            col("t_dat")
        )
    )

    return df


def extract_vocabularies(df):

    user_vocab = [
        str(r["customer_id"])
        for r in (
            df.groupBy("customer_id")
            .agg(count("*").alias("cnt"))
            .orderBy(col("cnt").desc())
            .limit(300000)
            .collect()
        )
    ]

    item_vocab = [
        str(r["article_id"])
        for r in (
             df.groupBy("article_id")
            .agg(count("*").alias("cnt"))
            .orderBy(col("cnt").desc())
            .limit(100000)
            .collect()
        )
    ]

    print("User vocab size:", len(user_vocab))
    print("Item vocab size:", len(item_vocab))

    
    return user_vocab, item_vocab