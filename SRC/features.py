from pyspark.sql import SparkSession
from pyspark.sql.functions import col

def initialize_spark():
    return SparkSession.builder \
        .appName("ContextAware_RecEngine_Cleaning") \
        .config("spark.driver.memory", "8g") \
        .getOrCreate()

def get_cold_start_entities(articles_df, customers_df, transactions_df):
    """
    Identifies users and items with no transaction history.
    Required for handling the cold-start problem in Week 1.
    """
    
    # Identify items never purchased
    cold_start_articles = articles_df.join(
        transactions_df, 
        articles_df.article_id == transactions_df.article_id, 
        "left_anti"
    )
    
    # Identify customers with no purchase history
    cold_start_customers = customers_df.join(
        transactions_df, 
        customers_df.customer_id == transactions_df.customer_id, 
        "left_anti"
    )
    
    return cold_start_articles, cold_start_customers

if __name__ == "__main__":
    spark = initialize_spark()
    print("Cold-start identification module initialized.")
    # articles = spark.read.csv("data/articles.csv", header=True, inferSchema=True)
    # customers = spark.read.csv("data/customers.csv", header=True, inferSchema=True)
    # transactions = spark.read.csv("data/transactions_train.csv", header=True, inferSchema=True)
    
    # cold_articles, cold_customers = get_cold_start_entities(articles, customers, transactions)