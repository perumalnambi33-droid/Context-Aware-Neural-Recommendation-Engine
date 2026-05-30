from pyspark.sql import SparkSession
from pyspark.sql.functions import col


def initialize_spark():

    spark = SparkSession.builder \
        .appName("ContextAware_Recommendation_Engine") \
        .config("spark.driver.memory", "8g") \
        .getOrCreate()

    return spark


def prepare_training_dataset(
        customers_df,
        articles_df,
        transactions_df
):

    print("Preparing Training Dataset...")

    training_df = transactions_df \
        .join(
            customers_df,
            on="customer_id",
            how="inner"
        ) \
        .join(
            articles_df,
            on="article_id",
            how="inner"
        )

    training_df = training_df.select(

        # User Features
        col("customer_id"),
        col("age"),
        col("club_member_status"),
        col("fashion_news_frequency"),

        # Item Features
        col("article_id"),
        col("product_type_no"),
        col("department_no"),
        col("garment_group_no"),

        # Transaction Features
        col("price"),
        col("sales_channel_id"),
        col("t_dat")
    )

    return training_df


def create_train_validation_split(df):

    train_df, valid_df = df.randomSplit(
        [0.8, 0.2],
        seed=42
    )

    return train_df, valid_df


if __name__ == "__main__":

    spark = initialize_spark()

    customers_df = spark.read.csv(
        "D:/Studies/banglore_intern/Context-Aware-Neural-Recommendation-Engine/data/customers.csv",
        header=True,
        inferSchema=True
    )

    articles_df = spark.read.csv(
        "D:/Studies/banglore_intern/Context-Aware-Neural-Recommendation-Engine/data/articles.csv",
        header=True,
        inferSchema=True
    )

    transactions_df = spark.read.csv(
        "D:/Studies/banglore_intern/Context-Aware-Neural-Recommendation-Engine/data/transactions_train.csv",
        header=True,
        inferSchema=True
    )
    
    training_df = prepare_training_dataset(
        customers_df,
        articles_df,
        transactions_df
    )

    train_df, valid_df = create_train_validation_split(
        training_df
    )

    print("Train Count:", train_df.count())
    print("Validation Count:", valid_df.count())

    train_df.show(5)

    spark.stop()