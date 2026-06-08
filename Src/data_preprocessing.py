from pyspark.sql.functions import col


def clean_customers_data(customers_df):

    return (
        customers_df
        .fillna({
            "age": 0,
            "club_member_status": "PRE-CREATE",
            "fashion_news_frequency": "NONE"
        })
        .withColumn(
            "customer_id",
            col("customer_id").cast("string")
        )
    )


def clean_articles_data(articles_df):

    return (
        articles_df
        .withColumn(
            "article_id",
            col("article_id").cast("string")
        )
    )



def clean_transactions_data(transactions_df):

    return (
        transactions_df
        .withColumn(
            "customer_id",
            col("customer_id").cast("string")
        )
        .withColumn(
            "article_id",
            col("article_id").cast("string")
        )
        .dropna(
            subset=[
                "customer_id",
                "article_id",
                "t_dat"
            ]
        )
    )



def identify_cold_start_items(
        articles_df,
        transactions_df
):

    return articles_df.join(
        transactions_df.select(
            "article_id"
        ).distinct(),
        on="article_id",
        how="left_anti"
    )



def identify_cold_start_customers(
        customers_df,
        transactions_df
):

    return customers_df.join(
        transactions_df.select(
            "customer_id"
        ).distinct(),
        on="customer_id",
        how="left_anti"
    )


def preprocess_all(
        customers_df,
        articles_df,
        transactions_df
):

    customers_df = clean_customers_data(
        customers_df
    )

    articles_df = clean_articles_data(
        articles_df
    )

    transactions_df = clean_transactions_data(
        transactions_df
    )

    cold_items = identify_cold_start_items(
        articles_df,
        transactions_df
    )

    cold_customers = (
        identify_cold_start_customers(
            customers_df,
            transactions_df
        )
    )

    return (
        customers_df,
        articles_df,
        transactions_df,
        cold_items,
        cold_customers
    )