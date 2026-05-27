import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import tensorflow as tf
import tensorflow_recommenders as tfrs
import pandas as pd
import numpy as np

transactions = pd.read_parquet("data/processed/transactions.parquet")
transactions['customer_id'] = transactions['customer_id'].astype(str)
transactions['article_id'] = transactions['article_id'].astype(str)

transactions_ds = tf.data.Dataset.from_tensor_slices(dict(transactions[['customer_id', 'article_id']]))

unique_user_ids = np.unique(transactions['customer_id'])
unique_item_ids = np.unique(transactions['article_id'])
embedding_dimension = 64 

class UserModel(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.user_embedding = tf.keras.Sequential([
            tf.keras.layers.StringLookup(vocabulary=unique_user_ids, mask_token=None),
            tf.keras.layers.Embedding(len(unique_user_ids) + 1, embedding_dimension)
        ])
    def call(self, inputs):
        return self.user_embedding(inputs)

class ItemModel(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.item_embedding = tf.keras.Sequential([
            tf.keras.layers.StringLookup(vocabulary=unique_item_ids, mask_token=None),
            tf.keras.layers.Embedding(len(unique_item_ids) + 1, embedding_dimension)
        ])
    def call(self, inputs):
        return self.item_embedding(inputs)

class ContextAwareRecModel(tfrs.Model):
    def __init__(self, user_model, item_model):
        super().__init__()
        self.query_model = user_model
        self.candidate_model = item_model
        self.task = tfrs.tasks.Retrieval(
            metrics=tfrs.metrics.FactorizedTopK(
                candidates=tf.data.Dataset.from_tensor_slices(unique_item_ids).batch(128).map(self.candidate_model)
            )
        )
    def compute_loss(self, features, training=False):
        query_embeddings = self.query_model(features["customer_id"])
        candidate_embeddings = self.candidate_model(features["article_id"])
        return self.task(query_embeddings, candidate_embeddings, compute_metrics=not training)

model = ContextAwareRecModel(UserModel(), ItemModel())
model.compile(optimizer=tf.keras.optimizers.Adagrad(learning_rate=0.1))

cached_ds = transactions_ds.shuffle(100_000).batch(8192).cache().prefetch(tf.data.AUTOTUNE)
model.fit(cached_ds, epochs=5)

index = tfrs.layers.factorized_top_k.BruteForce(model.query_model)
index.index_from_dataset(
    tf.data.Dataset.from_tensor_slices(unique_item_ids).batch(100).map(lambda x: (x, model.candidate_model(x)))
)
tf.saved_model.save(index, "model/recommender_index")