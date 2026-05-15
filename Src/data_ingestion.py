from pyspark.sql import SparkSession

# Create Spark Session
spark = SparkSession.builder \
    .appName("RecommendationEngine") \
    .getOrCreate()

# Load transactions dataset
transactions_df = spark.read.csv(
    "data/transactions.csv",
    header=True,
    inferSchema=True
)

# Show schema
transactions_df.printSchema()

# Show first rows
transactions_df.show(5)

# Count records
print("Total Records:", transactions_df.count())