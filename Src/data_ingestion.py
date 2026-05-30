from pyspark.sql import SparkSession


def initialize_spark():

    return SparkSession.builder \
        .appName("HMRecommendationEngine") \
        .config("spark.driver.memory", "8g") \
        .getOrCreate()


def load_data(spark):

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

    return (
        customers_df,
        articles_df,
        transactions_df
    )