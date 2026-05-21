from fastapi import FastAPI, HTTPException
import tensorflow as tf
import redis
import json

app = FastAPI(title="Context-Aware RecEngine API")
r = redis.Redis(host='localhost', port=6379, db=0, decode_responses=True)

model = tf.saved_model.load("model/recommender_index")

@app.get("/recommend/{customer_id}")
async def get_recommendations(customer_id: str, k: int = 10):
    cached_recs = r.get(f"recs:{customer_id}")
    if cached_recs:
        return {"customer_id": customer_id, "recommendations": json.loads(cached_recs), "source": "redis_cache"}

    try:
        scores, item_ids = model(tf.constant([customer_id]))
        recommendations = [item.decode("utf-8") for item in item_ids[0, :k].numpy()]
        r.setex(f"recs:{customer_id}", 3600, json.dumps(recommendations))
        return {"customer_id": customer_id, "recommendations": recommendations, "source": "tf_model"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))