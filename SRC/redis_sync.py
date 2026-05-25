import redis
import pandas as pd

r = redis.Redis(host='localhost', port=6379, db=0, decode_responses=True)

def sync_features_to_redis():
   try:
        customers = pd.read_parquet("data/processed/customers.parquet")
    except FileNotFoundError:
        print("Processed customers parquet not found. Run preprocessing first.")
        return

    pipe = r.pipeline()
    count = 0
    
    for _, row in customers.iterrows():
        cust_id = str(row['customer_id'])
        features = {k: str(v) for k, v in row.drop('customer_id').to_dict().items()}
        
        pipe.hset(f"user_features:{cust_id}", mapping=features)
        
        count += 1
        if count % 10000 == 0:
            pipe.execute()
            pipe = r.pipeline()
            print(f"Synced {count} records...")
            
    pipe.execute()
    print(f"Successfully synced {count} total user profiles to Redis Feature Store.")

if __name__ == "__main__":
    sync_features_to_redis()                                                                                       