import redis
import numpy as np
import tensorflow as tf

# ==========================================
# REDIS CONNECTION
# ==========================================

redis_client = redis.Redis(
    host="localhost",
    port=6379,
    db=0,
    decode_responses=False
)

# ==========================================
# LOAD TRAINED MODEL
# ==========================================

model = tf.saved_model.load(
    "models/exported_model"
)

# ==========================================
# STORE ITEM EMBEDDINGS
# ==========================================

def sync_item_embeddings(
    item_ids,
    item_embeddings
):

    for item_id, embedding in zip(
        item_ids,
        item_embeddings
    ):

        redis_client.set(
            f"item:{item_id}",
            np.array(
                embedding,
                dtype=np.float32
            ).tobytes()
        )

    print(
        f"Stored {len(item_ids)} item embeddings"
    )

# ==========================================
# STORE USER EMBEDDINGS
# ==========================================

def sync_user_embeddings(
    user_ids,
    user_embeddings
):

    for user_id, embedding in zip(
        user_ids,
        user_embeddings
    ):

        redis_client.set(
            f"user:{user_id}",
            np.array(
                embedding,
                dtype=np.float32
            ).tobytes()
        )

    print(
        f"Stored {len(user_ids)} user embeddings"
    )

# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    item_ids = np.load(
        "models/item_ids.npy",
        allow_pickle=True
    )

    item_embeddings = np.load(
        "models/item_embeddings.npy"
    )

    user_ids = np.load(
        "models/user_ids.npy",
        allow_pickle=True
    )

    user_embeddings = np.load(
        "models/user_embeddings.npy"
    )

    sync_item_embeddings(
        item_ids,
        item_embeddings
    )

    sync_user_embeddings(
        user_ids,
        user_embeddings
    )

    print(
        "Redis synchronization completed."
    )