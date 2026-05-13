from pyspark.sql import SparkSession
from pyspark.sql.functions import col, month, year, dayofweek, max as spark_max, datediff

def initialize_spark():
    return SparkSession.builder \
        .appName("ContextAware_RecEngine_Features") \
        .getOrCreate()

def extract_temporal_features(df):
    """
    Extracts time-based context from the transaction date.
    This is crucial for capturing seasonal fashion trends.
    """
    df = df.withColumn("year", year(col("t_dat")))
    df = df.withColumn("month", month(col("t_dat")))
    df = df.withColumn("day_of_week", dayofweek(col("t_dat")))

    max_date = df.select(spark_max("t_dat")).collect()[0][0]
    df = df.withColumn("days_since_latest", datediff(col("t_dat"), col("t_dat")))
    
    return df

if __name__ == "__main__":
    spark = initialize_spark()
    print("Feature Engineering module initialized.")