from fastapi import FastAPI

from recommendation_engine import (
    get_recommendations
)

app = FastAPI(
    title="Context Aware Recommendation Engine"
)

@app.get("/")
def home():

    return {
        "status": "running"
    }

@app.get("/recommend/{customer_id}")
def recommend(
    customer_id: str,
    top_k: int = 10
):

    recommendations = get_recommendations(
        customer_id,
        top_k
    )

    return {
        "customer_id": customer_id,
        "recommendations": recommendations
    }