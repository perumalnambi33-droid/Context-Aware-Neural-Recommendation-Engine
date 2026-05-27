from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, FloatType, DateType
from pyspark.sql.functions import col, count, when

def initialize_spark():
    """Initializes a Spark session for the Context-Aware Engine."""
    return SparkSession.builder \
        .appName("HM_Data_Ingestion") \
        .config("spark.driver.memory", "8g") \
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

def run_ingestion_check(spark):
    art_s, cust_s, trans_s = get_hm_schemas()
    
    print("Loading datasets with defined schemas...")
    articles_df = spark.read.csv("data/articles.csv", header=True, schema=art_s)
    customers_df = spark.read.csv("data/customers.csv", header=True, schema=cust_s)
    transactions_df = spark.read.csv("data/transactions_train.csv", header=True, schema=trans_s)
    print("Ingestion script ready for execution.")

if __name__ == "__main__":
    spark = initialize_spark()
    run_ingestion_check(spark)