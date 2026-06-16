import numpy as np
import pandas as pd
import faiss
from sklearn.metrics import ndcg_score

# ==========================================
# LOAD FILES
# ==========================================

index = faiss.read_index(
    "models/ann_index.faiss"
)

item_ids = np.load(
    "models/item_ids.npy",
    allow_pickle=True
)

user_ids = np.load(
    "models/user_ids.npy",
    allow_pickle=True
)

user_embeddings = np.load(
    "models/user_embeddings.npy"
)

# Ground Truth Purchases
transactions = pd.read_csv(
    "data/transactions_train.csv"
)

# ==========================================
# BUILD GROUND TRUTH
# ==========================================

ground_truth = (
    transactions
    .groupby("customer_id")["article_id"]
    .apply(set)
    .to_dict()
)

# ==========================================
# METRICS
# ==========================================

def recall_at_k(
    actual,
    predicted,
    k
):
    predicted = predicted[:k]

    hits = len(
        set(predicted)
        &
        set(actual)
    )

    return hits / len(actual)


def ndcg_at_k(
    actual,
    predicted,
    k
):
    predicted = predicted[:k]

    y_true = [
        1 if item in actual else 0
        for item in predicted
    ]

    y_score = list(
        range(
            len(predicted),
            0,
            -1
        )
    )

    return ndcg_score(
        [y_true],
        [y_score],
        k=k
    )

# ==========================================
# EVALUATION
# ==========================================

K = 10

recalls = []
ndcgs = []

for uid, emb in zip(
    user_ids,
    user_embeddings
):

    if uid not in ground_truth:
        continue

    distances, indices = index.search(
        emb.reshape(1, -1).astype(
            "float32"
        ),
        K
    )

    recommendations = [
        str(item_ids[i])
        for i in indices[0]
    ]

    actual_items = [
        str(x)
        for x in ground_truth[uid]
    ]

    recalls.append(
        recall_at_k(
            actual_items,
            recommendations,
            K
        )
    )

    ndcgs.append(
        ndcg_at_k(
            actual_items,
            recommendations,
            K
        )
    )

# ==========================================
# RESULTS
# ==========================================

print(
    f"Recall@{K}: "
    f"{np.mean(recalls):.4f}"
)

print(
    f"NDCG@{K}: "
    f"{np.mean(ndcgs):.4f}"
)