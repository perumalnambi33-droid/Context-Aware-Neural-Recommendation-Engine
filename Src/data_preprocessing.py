from pyspark.sql.functions import col


def clean_customers_data(customers_df):

    customers_df = customers_df.fillna({
        "age": 0,
        "club_member_status": "PRE-CREATE",
        "fashion_news_frequency": "NONE"
    })

    customers_df = customers_df.withColumn(
        "customer_id",
        col("customer_id").cast("string")
    )

    return customers_df


def clean_articles_data(articles_df):

    articles_df = articles_df.withColumn(
        "article_id",
        col("article_id").cast("string")
    )

    return articles_df


def clean_transactions_data(transactions_df):

    transactions_df = transactions_df.withColumn(
        "customer_id",
        col("customer_id").cast("string")
    )

    transactions_df = transactions_df.withColumn(
        "article_id",
        col("article_id").cast("string")
    )

    return transactions_df