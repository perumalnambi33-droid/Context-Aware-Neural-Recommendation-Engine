from fastapi import FastAPI, HTTPException
import redis
import numpy as np
import faiss

app = FastAPI()

# Redis
r = redis.Redis(
    host="localhost",
    port=6379
)

# Item IDs
item_ids = np.load(
    "models/item_ids.npy",
    allow_pickle=True
)

# FAISS
index = faiss.read_index(
    "models/ann_index.faiss"
)

@app.get("/recommend/{customer_id}")
def recommend(customer_id: str):

    embedding_bytes = r.get(
        f"user_embedding:{customer_id}"
    )

    if embedding_bytes is None:

        raise HTTPException(
            status_code=404,
            detail="User embedding not found"
        )

    user_embedding = np.frombuffer(
        embedding_bytes,
        dtype=np.float32
    ).reshape(1, -1)

    distances, indices = index.search(
        user_embedding,
        10
    )

    recommendations = [
        str(item_ids[idx])
        for idx in indices[0]
    ]

    return {
        "customer_id": customer_id,
        "recommendations": recommendations
    }