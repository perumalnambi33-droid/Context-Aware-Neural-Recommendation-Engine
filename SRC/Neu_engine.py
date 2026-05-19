from pyspark.sql import SparkSession
from pyspark.sql.functions import col, month, dayofweek, max as spark_max, datediff, lit, count
from pyspark.sql.window import Window

def initialize_spark():
    """Initializes Spark session optimized for feature engineering."""
    return SparkSession.builder \
        .appName("HM_Feature_Engineering") \
        .config("spark.driver.memory", "8g") \
        .getOrCreate()

def engineer_contextual_features(transactions_df):
    print("Engineering time and trend context features...")
    
    df = transactions_df.withColumn("purchase_month", month(col("t_dat")))
    df = transactions_df.withColumn("purchase_day_of_week", dayofweek(col("t_dat")))
    
    max_date_row = transactions_df.select(spark_max("t_dat")).collect()
    latest_dataset_date = max_date_row[0][0]
    
    df = df.withColumn("days_since_baseline", datediff(lit(latest_dataset_date), col("t_dat")))
    
    item_window = Window.partitionBy("article_id").orderBy("t_dat").rowsBetween(Window.unboundedPreceding, 0)
    df = df.withColumn("historical_item_popularity", count("customer_id").over(item_window))
    
    return df

if __name__ == "__main__":
    spark = initialize_spark()
    print("Feature engineering module initialized.")
