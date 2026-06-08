import os
import tensorflow as tf
import tensorflow_recommenders as tfrs
import pandas as pd
import numpy as np
from pyspark.sql import SparkSession
from pyspark.sql.types import *
os.environ["TF_USE_LEGACY_KERAS"] = "1"

def initialize_spark():

    return (
        SparkSession.builder
        .appName("ContextAwareRecommendationEngine")
        .master("local[1]")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.python.worker.reuse", "false")
        .config("spark.driver.memory", "8g")
        .getOrCreate()
    )


df = pd.read_parquet(
    "data/processed/"
)

df["customer_id"] = df["customer_id"].astype(str)
df["article_id"] = df["article_id"].astype(str)

df["club_member_status"] = (
    df["club_member_status"]
    .fillna("UNKNOWN")
    .astype(str)
)

df["age"] = df["age"].fillna(0)


dataset = tf.data.Dataset.from_tensor_slices({

    "customer_id":
        df["customer_id"].values,

    "article_id":
        df["article_id"].values,

    "age":
        df["age"].astype(np.float32).values,

    "purchase_month":
        df["purchase_month"]
        .astype(np.float32)
        .values,

    "club_member_status":
        df["club_member_status"].values
})


user_vocab = np.unique(
    df["customer_id"]
)

item_vocab = np.unique(
    df["article_id"]
)

club_vocab = np.unique(
    df["club_member_status"]
)

EMBEDDING_DIM = 64


class UserModel(tf.keras.Model):

    def __init__(self):

        super().__init__()

        self.user_embedding = tf.keras.Sequential([
            tf.keras.layers.StringLookup(
                vocabulary=user_vocab,
                mask_token=None
            ),
            tf.keras.layers.Embedding(
                len(user_vocab) + 1,
                EMBEDDING_DIM
            )
        ])

        self.club_embedding = tf.keras.Sequential([
            tf.keras.layers.StringLookup(
                vocabulary=club_vocab,
                mask_token=None
            ),
            tf.keras.layers.Embedding(
                len(club_vocab) + 1,
                16
            )
        ])

        self.dense = tf.keras.Sequential([
            tf.keras.layers.Dense(
                128,
                activation="relu"
            ),
            tf.keras.layers.Dense(
                EMBEDDING_DIM
            )
        ])

    def call(self, features):

        user_emb = self.user_embedding(
            features["customer_id"]
        )

        club_emb = self.club_embedding(
            features["club_member_status"]
        )

        age = tf.expand_dims(
            features["age"],
            axis=1
        )

        month = tf.expand_dims(
            features["purchase_month"],
            axis=1
        )

        x = tf.concat([
            user_emb,
            club_emb,
            age,
            month
        ], axis=1)

        return self.dense(x)


class ItemModel(tf.keras.Model):

    def __init__(self):

        super().__init__()

        self.model = tf.keras.Sequential([
            tf.keras.layers.StringLookup(
                vocabulary=item_vocab,
                mask_token=None
            ),
            tf.keras.layers.Embedding(
                len(item_vocab) + 1,
                EMBEDDING_DIM
            )
        ])

    def call(self, item_id):

        return self.model(
            item_id
        )

class TwoTowerModel(tfrs.Model):

    def __init__(self):

        super().__init__()

        self.query_model = UserModel()

        self.candidate_model = ItemModel()

        self.task = tfrs.tasks.Retrieval(

        )

    def compute_loss(
        self,
        features,
        training=False
    ):

        query_embeddings = (
            self.query_model(features)
        )

        candidate_embeddings = (
            self.candidate_model(
                features["article_id"]
            )
        )

        return self.task(
            query_embeddings,
            candidate_embeddings,
            compute_metrics=not training
        )


train_ds = (
    dataset
    .shuffle(100000)
    .batch(4096)
    .prefetch(
        tf.data.AUTOTUNE
    )
)

model = TwoTowerModel()

model.compile(
    optimizer=tf.keras.optimizers.Adagrad(
        learning_rate=0.1
    )
)

print("Training Started...")

model.fit(
    train_ds,
    epochs=1,
    verbose=1
)


os.makedirs(
    "models",
    exist_ok=True
)

model.save(
    "models/two_tower_weights.keras"
)


index = tfrs.layers.factorized_top_k.BruteForce(
    model.query_model
)

index.index_from_dataset(

    tf.data.Dataset
    .from_tensor_slices(
        item_vocab
    )
    .batch(256)
    .map(
        lambda x: (
            x,
            model.candidate_model(x)
        )
    )
)

tf.saved_model.save(
    index,
    "models/recommender_index"
)

print("Training Complete")