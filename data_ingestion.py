from pyspark.sql import SparkSession
from pyspark.sql.types import *


import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable


def initialize_spark(): 

    return (
        SparkSession.builder
        .appName("ContextAwareRecommendationEngine")
        .master("local[1]")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.python.worker.reuse", "false")
        .config("spark.driver.memory", "8g")
        .getOrCreate()
    )


def get_hm_schemas():

    articles_schema = StructType([
        StructField("article_id", StringType(), True),
        StructField("product_code", StringType(), True),
        StructField("prod_name", StringType(), True),
        StructField("product_type_no", StringType(), True),
        StructField("product_type_name", StringType(), True),
        StructField("product_group_name", StringType(), True),
        StructField("department_name", StringType(), True),
        StructField("section_name", StringType(), True),
        StructField("garment_group_name", StringType(), True)
    ])

    customers_schema = StructType([
        StructField("customer_id", StringType(), True),
        StructField("FN", FloatType(), True),
        StructField("Active", FloatType(), True),
        StructField("club_member_status", StringType(), True),
        StructField("fashion_news_frequency", StringType(), True),
        StructField("age", IntegerType(), True),
        StructField("postal_code", StringType(), True)
    ])

    transactions_schema = StructType([
        StructField("t_dat", DateType(), True),
        StructField("customer_id", StringType(), True),
        StructField("article_id", StringType(), True),
        StructField("price", FloatType(), True),
        StructField("sales_channel_id", IntegerType(), True)
    ])

    return (
        articles_schema,
        customers_schema,
        transactions_schema
    )


def load_data(
        spark,
        articles_path,
        customers_path,
        transactions_path
):

    (
        articles_schema,
        customers_schema,
        transactions_schema
    ) = get_hm_schemas()

    articles_df = spark.read.csv(
        articles_path,
        header=True,
        schema=articles_schema
    )

    customers_df = spark.read.csv(
        customers_path,
        header=True,
        schema=customers_schema
    )

    transactions_df = spark.read.csv(
        transactions_path,
        header=True,
        schema=transactions_schema
    )

    return (
        customers_df,
        articles_df,
        transactions_df
    )


if __name__ == "__main__":

    spark = initialize_spark()

    customers_df, articles_df, transactions_df = load_data(
        spark,
        "D:/Studies/banglore_intern/Context-Aware-Neural-Recommendation-Engine/data/articles.csv",
        "D:/Studies/banglore_intern/Context-Aware-Neural-Recommendation-Engine/data/customers.csv",
        "D:/Studies/banglore_intern/Context-Aware-Neural-Recommendation-Engine/data/transactions_train.csv",
    )

    print("Customers :", customers_df.count())
    print("Articles :", articles_df.count())
    print("Transactions :", transactions_df.count())

    spark.stop()