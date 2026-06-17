import redis
import numpy as np

r = redis.Redis(
    host="localhost",
    port=6379
)

user_ids = np.load(
    "models/user_ids.npy",
    allow_pickle=True
)

user_embeddings = np.load(
    "models/user_embeddings.npy"
)

for uid, emb in zip(
    user_ids,
    user_embeddings
):
    r.set(
        f"user_embedding:{uid}",
        emb.astype("float32").tobytes()
    )

print(
    f"{len(user_ids)} user embeddings synced"
)