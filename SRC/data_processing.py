from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, when, lit

def initialize_spark():
    return SparkSession.builder \
        .appName("ContextAware_RecEngine_Cleaning") \
        .config("spark.driver.memory", "8g") \
        .getOrCreate()

def handle_missing_values(df, dataset_name):
    """Fills nulls based on the specific H&M metadata requirements."""
    if dataset_name == "customers":
        return df.fillna({
            'age': 0, 
            'club_member_status': 'PRE-CREATE',
            'fashion_news_frequency': 'NONE'
        })
    elif dataset_name == "articles":
        return df.withColumn("article_id", col("article_id").cast("string"))
    return df

def identify_cold_start_items(articles_df, transactions_df):
    """Identifies items with no historical interactions to flag for the RecEngine."""
    cold_start_df = articles_df.join(
        transactions_df, 
        articles_df.article_id == transactions_df.article_id, 
        "left_anti"
    )
    return cold_start_df

if __name__ == "__main__":
    spark = initialize_spark()
    print("Spark Session ready for Week 1 cleaning tasks.")
 from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when

def init_spark():
    return SparkSession.builder \
        .appName("ContextAware_RecEngine_Processing") \
        .config("spark.driver.memory", "8g") \
        .getOrCreate()

def clean_data(df_type, df):
    """Handles missing values as per Project 3 requirements """
    if df_type == "customers":
        return df.fillna({'age': 0, 'club_member_status': 'PRE-CREATE'})
    return df

if __name__ == "__main__":
    spark = init_spark()