import numpy as np
import faiss

emb = np.load(
    "models/item_embeddings.npy"
)

index = faiss.read_index(
    "models/ann_index.faiss"
)

correct = 0

for i in range(100):

    query = emb[i].reshape(1, -1)

    D, I = index.search(
        query,
        1
    )

    if I[0][0] == i:
        correct += 1

print(
    "ANN Accuracy:",
    correct / 100 * 100,
    "%"
)

