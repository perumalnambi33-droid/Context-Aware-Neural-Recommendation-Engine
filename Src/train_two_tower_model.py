import tensorflow as tf
import tensorflow_recommenders as tfrs


# ===================================================
# USER TOWER
# ===================================================

class UserModel(tf.keras.Model):

    def __init__(self, user_vocab):

        super().__init__()

        self.user_embedding = tf.keras.Sequential([
            tf.keras.layers.StringLookup(
                vocabulary=user_vocab,
                mask_token=None
            ),
            tf.keras.layers.Embedding(
                len(user_vocab) + 1,
                64
            )
        ])

    def call(self, inputs):

        return self.user_embedding(
            inputs["customer_id"]
        )


# ===================================================
# ITEM TOWER
# ===================================================

class ItemModel(tf.keras.Model):

    def __init__(self, item_vocab):

        super().__init__()

        self.item_embedding = tf.keras.Sequential([
            tf.keras.layers.StringLookup(
                vocabulary=item_vocab,
                mask_token=None
            ),
            tf.keras.layers.Embedding(
                len(item_vocab) + 1,
                64
            )
        ])

    def call(self, inputs):

        return self.item_embedding(
            inputs["article_id"]
        )


# ===================================================
# TWO TOWER MODEL
# ===================================================

class TwoTowerModel(tfrs.models.Model):

    def __init__(
        self,
        user_vocab,
        item_vocab
    ):

        super().__init__()

        self.query_model = tf.keras.Sequential([
            UserModel(user_vocab),
            tf.keras.layers.Dense(
                128,
                activation="relu"
            ),
            tf.keras.layers.Dense(64)
        ])

        self.candidate_model = tf.keras.Sequential([
            ItemModel(item_vocab),
            tf.keras.layers.Dense(
                128,
                activation="relu"
            ),
            tf.keras.layers.Dense(64)
        ])

        self.task = tfrs.tasks.Retrieval()

    def compute_loss(
        self,
        features,
        training=False
    ):

        user_embeddings = self.query_model({
            "customer_id":
                features["customer_id"]
        })

        item_embeddings = self.candidate_model({
            "article_id":
                features["article_id"]
        })

        return self.task(
            user_embeddings,
            item_embeddings
        )


# ===================================================
# DATASET CREATION
# ===================================================

def create_tf_dataset(df):

    sample_df = df.select(
        "customer_id",
        "article_id"
    ).sample(
        withReplacement=False,
        fraction=0.01,
        seed=42
    )

    pandas_df = sample_df.toPandas()

    dataset = tf.data.Dataset.from_tensor_slices({
        "customer_id":
            pandas_df["customer_id"].astype(str).values,

        "article_id":
            pandas_df["article_id"].astype(str).values
    })

    return dataset.batch(1024).prefetch(tf.data.AUTOTUNE)

# ===================================================
# TRAIN MODEL
# ===================================================

def train_model(
    feature_df,
    user_vocab,
    item_vocab
):

    print("Creating TensorFlow Dataset...")

    train_ds = create_tf_dataset(
        feature_df
    )

    print("Building Two Tower Model...")

    model = TwoTowerModel(
        user_vocab,
        item_vocab
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        )
    )

    print("Training Started...")

    model.fit(
        train_ds,
        epochs=3,
        verbose=1
    )

    print("Saving Model...")

    model.save(
    "D:/Studies/banglore_intern/Context-Aware-Neural-Recommendation-Engine/models/two_tower_weights.keras"
    )

    print(
        "Model Saved Successfully"
    )

    return model