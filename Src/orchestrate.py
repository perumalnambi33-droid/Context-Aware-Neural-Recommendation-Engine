import os
import sys
import subprocess

os.environ["HADOOP_HOME"] = r"D:/hadoop"
os.environ["hadoop.home.dir"] = r"D:/hadoop"

from data_ingestion import (
    initialize_spark,
    load_data
)

from data_preprocessing import (
    preprocess_all
)

from data_preparation import (
    prepare_complete_dataset,
    save_training_dataset
)

from feature_extraction import (
    engineer_contextual_features
)


ARTICLES_PATH = "D:/Studies/banglore_intern/Context-Aware-Neural-Recommendation-Engine/data/articles.csv"
CUSTOMERS_PATH =  "D:/Studies/banglore_intern/Context-Aware-Neural-Recommendation-Engine/data/customers.csv"
TRANSACTIONS_PATH = "D:/Studies/banglore_intern/Context-Aware-Neural-Recommendation-Engine/data/transactions_train.csv"

OUTPUT_PATH = "D:/Studies/banglore_intern/Context-Aware-Neural-Recommendation-Engine/data/processed"


def main():

    spark = initialize_spark()

    customers_df, articles_df, transactions_df = load_data(
        spark,
        
        ARTICLES_PATH,
        CUSTOMERS_PATH,
        TRANSACTIONS_PATH
    )

    (
        customers_df,
        articles_df,
        transactions_df,
        cold_items,
        cold_customers
    ) = preprocess_all(
        customers_df,
        articles_df,
        transactions_df
    )

    training_df = prepare_complete_dataset(
        customers_df,
        articles_df,
        transactions_df
    )

    training_df = engineer_contextual_features(
        training_df
    )

    os.makedirs(
        "processed",
        exist_ok=True
    )

    save_training_dataset(
        training_df,
        OUTPUT_PATH
    )

    print(
        f"Cold Start Items : {cold_items.count()}"
    )

    print(
        f"Cold Start Customers : {cold_customers.count()}"
    )

    spark.stop()

    train_script = os.path.join(
    os.path.dirname(__file__),
    "train_two_tower_model.py"
)

    subprocess.run(
    [sys.executable, train_script],
    check=True
    )
    print(
        "Pipeline Completed Successfully"
    )


if __name__ == "__main__":
    main()