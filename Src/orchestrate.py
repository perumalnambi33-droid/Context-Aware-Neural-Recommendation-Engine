from data_ingestion import (
    initialize_spark,
    load_data
)

from data_preprocessing import (
    clean_customers_data,
    clean_articles_data,
    clean_transactions_data
)

from data_preparation import (
    prepare_training_dataset,
    create_train_validation_split
)

from feature_extraction import (
    engineer_contextual_features,
    extract_vocabularies
)

from train_two_tower_model import (
    train_model
)


def main():

    spark = initialize_spark()

    print("STEP 1 : Loading Data")

    customers_df, articles_df, transactions_df = \
        load_data(spark)

    print("STEP 2 : Cleaning Data")

    customers_df = clean_customers_data(
        customers_df
    )

    articles_df = clean_articles_data(
        articles_df
    )

    transactions_df = clean_transactions_data(
        transactions_df
    )

    print("STEP 3 : Preparing Dataset")

    training_df = prepare_training_dataset(
        customers_df,
        articles_df,
        transactions_df
    )

    print("STEP 4 : Feature Engineering")

    feature_df = engineer_contextual_features(
        training_df
    )

    print("STEP 5 : Train Validation Split")

    train_df, valid_df = \
        create_train_validation_split(
            feature_df
        )

    print("STEP 6 : Vocabulary Extraction")

    user_vocab, item_vocab = \
        extract_vocabularies(
            train_df
        )

    print("STEP 7 : Training Two Tower Model")

    model = train_model(
        train_df,
        user_vocab,
        item_vocab
    )

    print("Pipeline Completed Successfully")

    spark.stop()


if __name__ == "__main__":
    main()