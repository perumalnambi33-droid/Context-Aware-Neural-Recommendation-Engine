from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    count,
    when
)


def initialize_spark():

    spark = SparkSession.builder \
        .appName(
            "ContextAware_Recommendation_Engine"
        ) \
        .config(
            "spark.driver.memory",
            "8g"
        ) \
        .config(
            "spark.sql.shuffle.partitions",
            "200"
        ) \
        .getOrCreate()

    return spark


def clean_customers_data(customers_df):

    customers_df = customers_df.fillna({
        "age": 0,
        "club_member_status": "PRE-CREATE",
        "fashion_news_frequency": "NONE"
    })

    return customers_df


def clean_articles_data(articles_df):

    articles_df = articles_df.withColumn(
        "article_id",
        col("article_id").cast("string")
    )

    return articles_df


def clean_transactions_data(transactions_df):

    transactions_df = transactions_df.withColumn(
        "article_id",
        col("article_id").cast("string")
    )

    transactions_df = transactions_df.withColumn(
        "customer_id",
        col("customer_id").cast("string")
    )

    return transactions_df


def generate_missing_value_report(df):

    missing_df = df.select([
        count(
            when(
                col(c).isNull(),
                c
            )
        ).alias(c)

        for c in df.columns
    ])

    return missing_df


def identify_cold_start_items(
    articles_df,
    transactions_df
):

    cold_start_df = articles_df.join(
        transactions_df,
        on="article_id",
        how="left_anti"
    )

    return cold_start_df


if __name__ == "__main__":

    spark = initialize_spark()

    customers_df = spark.read.csv(
        "data/customers.csv",
        header=True,
        inferSchema=True
    )

    articles_df = spark.read.csv(
        "data/articles.csv",
        header=True,
        inferSchema=True
    )

    transactions_df = spark.read.csv(
        "data/transactions_train.csv",
        header=True,
        inferSchema=True
    )

    customers_df = clean_customers_data(
        customers_df
    )

    articles_df = clean_articles_data(
        articles_df
    )

    transactions_df = clean_transactions_data(
        transactions_df
    )

    missing_report = generate_missing_value_report(
        customers_df
    )

    missing_report.show()

    cold_start_items = identify_cold_start_items(
        articles_df,
        transactions_df
    )

    print(
        "Cold Start Items Count:",
        cold_start_items.count()
    )

    spark.stop()