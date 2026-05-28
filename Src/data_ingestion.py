from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, FloatType, DateType
from pyspark.sql.functions import col

def initialize_spark():
    """Initializes a Spark session for the Context-Aware Engine."""
    return SparkSession.builder \
        .appName("HM_Data_Ingestion") \
        .config("spark.driver.memory", "8g") \
        .config("spark.sql.execution.arrow.pyspark.enabled", "true") \
        .getOrCreate()

def get_hm_schemas():
    """Defines explicit schemas for the HM datasets."""
    articles_schema = StructType([
        StructField("article_id", StringType(), False),
        StructField("product_code", StringType(), True),
        StructField("prod_name", StringType(), True),
        StructField("product_type_no", StringType(), True),
        StructField("graphical_appearance_no", StringType(), True),
        StructField("colour_group_code", StringType(), True),
        StructField("perceived_colour_value_id", StringType(), True),
        StructField("perceived_colour_master_id", StringType(), True),
        StructField("index_code", StringType(), True),
        StructField("index_group_no", StringType(), True),
        StructField("section_no", StringType(), True),
        StructField("garment_group_no", StringType(), True)
    ])

    customers_schema = StructType([
        StructField("customer_id", StringType(), False),
        StructField("FN", FloatType(), True),
        StructField("Active", FloatType(), True),
        StructField("club_member_status", StringType(), True),
        StructField("fashion_news_frequency", StringType(), True),
        StructField("age", IntegerType(), True),
        StructField("postal_code", StringType(), True)
    ])

    transactions_schema = StructType([
        StructField("t_dat", DateType(), True),
        StructField("customer_id", StringType(), False),
        StructField("article_id", StringType(), False),
        StructField("price", FloatType(), True),
        StructField("sales_channel_id", IntegerType(), True)
    ])

    return articles_schema, customers_schema, transactions_schema

def load_and_downsample_data(spark):
    """Loads actual H&M Data using explicit schemas and downsamples for a 1-week sprint."""
    art_s, cust_s, trans_s = get_hm_schemas()
    
    # Load separate transactional, customer, and product arrays
    articles_df = spark.read.csv("data/articles.csv", header=True, schema=art_s)
    customers_df = spark.read.csv("data/customers.csv", header=True, schema=cust_s)
    transactions_df = spark.read.csv("data/transactions_train.csv", header=True, schema=trans_s)
    
    # Take a 1% sample fraction to ensure rapid model iterations locally
    tx_sampled = transactions_df.sample(withReplacement=False, fraction=0.01, seed=42)
    
    # Execute distributed relational joins
    joined_df = tx_sampled.join(customers_df, on="customer_id", how="inner") \
                          .join(articles_df, on="article_id", how="inner")
    
    # Extract contextual columns matching our Two-Tower needs
    final_df = joined_df.select(
        col("customer_id").alias("user_id"),
        col("article_id"),
        col("age").alias("user_age"),
        col("index_group_no").alias("garment_type") # Maps product categories to strings
    )
    return final_df

if __name__ == "__main__":
    spark = initialize_spark()
    df = load_and_downsample_data(spark)
    print(f"Ingested distributed joined rows.")
    df.show(5)