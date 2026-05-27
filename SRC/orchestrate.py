from pyspark.sql import SparkSession
from ingestion import initialize_spark, get_hm_schemas
from cleaning_ops import  get_cold_start_entities
from features import compute_product_popularity, compute_recency_features
from data_processing import handle_missing_values

def main():
    print("Starting Unified Data Preprocessing Pipeline...")
    
    spark = initialize_spark()
    art_schema, cust_schema, trans_schema = get_hm_schemas()
    
    print("Loading raw data...")
    articles_df = spark.read.csv("data/articles.csv", header=True, schema=art_schema)
    customers_df = spark.read.csv("data/customers.csv", header=True, schema=cust_schema)
    transactions_df = spark.read.csv("data/transactions_train.csv", header=True, schema=trans_schema)
    
    print("Cleaning datasets...")
    customers_cleaned = handle_missing_values(customers_df, "customers")
    articles_cleaned = handle_missing_values(articles_df, "articles")
    
    print("Identifying cold-start entities...")
    cold_articles, cold_customers = get_cold_start_entities(articles_cleaned, customers_cleaned, transactions_df)
    
    print("Engineering contextual features...")
    featured_transactions = compute_product_popularity(transactions_df)
    final_transactions = compute_recency_features(featured_transactions)
    
    print(" Saving processed datasets...")
    final_transactions.write.parquet("data/processed/transactions.parquet", mode="overwrite")
    customers_cleaned.write.parquet("data/processed/customers.parquet", mode="overwrite")
    articles_cleaned.write.parquet("data/processed/articles.parquet", mode="overwrite")
    
    print(f" Cold-start articles: {cold_articles.count()}, Cold-start customers: {cold_customers.count()}")
    print(" Preprocessing complete! Pipeline executed successfully.")

if __name__ == "__main__":
    main()