import faiss
import numpy as np
import os

item_embeddings = np.load(
    "models/item_embeddings.npy"
).astype("float32")

item_ids = np.load(
    "models/item_ids.npy",
    allow_pickle=True
)

print(
    "Embeddings Shape:",
    item_embeddings.shape
)

index = faiss.IndexFlatL2(
    item_embeddings.shape[1]
)

index.add(item_embeddings)

os.makedirs(
    "models",
    exist_ok=True
)

faiss.write_index(
    index,
    "models/ann_index.faiss"
)

print(
    "Indexed Items:",
    index.ntotal
)

print(
    "ANN Index Created Successfully"
)