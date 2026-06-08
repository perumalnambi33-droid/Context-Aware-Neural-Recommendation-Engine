from pyspark.sql.functions import col


def prepare_training_dataset(
        customers_df,
        articles_df,
        transactions_df
):

    training_df = (
        transactions_df
        .join(
            customers_df,
            on="customer_id",
            how="inner"
        )
        .join(
            articles_df,
            on="article_id",
            how="inner"
        )
    )

    training_df = training_df.select(

        col("customer_id"),
        col("article_id"),

        col("age"),
        col("club_member_status"),
        col("fashion_news_frequency"),

        col("product_type_no"),
        col("product_type_name"),
        col("product_group_name"),
        col("department_name"),
        col("section_name"),
        col("garment_group_name"),

        col("price"),
        col("sales_channel_id"),
        col("t_dat")
    )

    return training_df

def create_train_validation_split(df):

    return df.randomSplit(
        [0.8, 0.2],
        seed=42
    )


def save_training_dataset(
        df,
        output_path
):

    (
        df.write
        .mode("overwrite")
        .parquet(output_path)
    )


# =====================================================
# LOAD PARQUET
# =====================================================

def load_training_dataset(
        spark,
        parquet_path
):

    return spark.read.parquet(
        parquet_path
    )


def prepare_complete_dataset(
        customers_df,
        articles_df,
        transactions_df
):

    return prepare_training_dataset(
        customers_df,
        articles_df,
        transactions_df
    )