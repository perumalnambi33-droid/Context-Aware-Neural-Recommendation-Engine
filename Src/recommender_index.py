import tensorflow as tf

MODEL_PATH = (
    r"D:/Studies/banglore_intern/"
    r"Context-Aware-Neural-Recommendation-Engine/"
    r"models/recommender_index"
)

model = tf.saved_model.load(
    MODEL_PATH
)

def get_recommendations(
    customer_id,
    top_k=10
):

    scores, article_ids = model(
        tf.constant(
            [str(customer_id)]
        )
    )

    recommendations = [
        article.decode("utf-8")
        for article in article_ids.numpy()[0]
    ]

    return recommendations[:top_k]