from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, FloatType, DateType
from pyspark.sql.functions import col, count, when

def initialize_spark():
    """Initializes a Spark session optimized for local processing of the H&M dataset."""
    return SparkSession.builder \
        .appName("ContextAware_RecEngine_Ingestion") \
        .config("spark.driver.memory", "8g") \
        .getOrCreate()

def get_schemas():
    """Defines explicit schemas for the H&M CSV files to improve loading performance."""
    
    articles_schema = StructType([
        StructField("article_id", StringType(), False),
        StructField("product_code", StringType(), True),
        StructField("prod_name", StringType(), True),
        StructField("product_type_no", StringType(), True),
        StructField("graphical_appearance_no", StringType(), True),
        StructField("colour_group_code", StringType(), True),
        StructField("department_no", StringType(), True),
        StructField("index_code", StringType(), True),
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