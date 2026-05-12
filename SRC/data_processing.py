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