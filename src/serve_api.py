from fastapi import FastAPI, HTTPException
import redis
import numpy as np
import pandas as pd
import faiss

app = FastAPI()

# Redis
r = redis.Redis(
    host="localhost",
    port=6379
)

# Load Article Metadata
articles = pd.read_csv(
    "data/articles.csv",
    dtype={"article_id": str}
)

# Item IDs
item_ids = np.load(
    "models/item_ids.npy",
    allow_pickle=True
).astype(str)

# FAISS Index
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

    recommended_products = []

    for idx in indices[0]:

        article_id = str(item_ids[idx])

        product = articles[
            articles["article_id"] == article_id
        ]

        if not product.empty:

            row = product.iloc[0]

            recommended_products.append({

                "article_id": row["article_id"],

                "product_name": row["prod_name"],

                "product_type": row["product_type_name"],

                "product_group": row["product_group_name"],

                "colour": row["colour_group_name"],

                "graphical_appearance": row["graphical_appearance_name"],

                "garment_group": row["garment_group_name"],

                "department": row["department_name"]

            })

    return {

        "customer_id": customer_id,

        "recommendations": recommended_products

    }