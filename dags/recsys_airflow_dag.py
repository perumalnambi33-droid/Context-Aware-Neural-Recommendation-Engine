# dags/daily_embedding_update_dag.py

from airflow import DAG
from airflow.providers.standard.operators.bash import BashOperator
from datetime import datetime

with DAG(
    dag_id="daily_embedding_update",
    start_date=datetime(2026, 1, 1),
    schedule="@daily",
    catchup=False,
    tags=["recommendation"]
) as dag:

    generate_embeddings = BashOperator(
        task_id="generate_embeddings",
        bash_command="""
        cd D:/Studies/banglore_intern/Context-Aware-Neural-Recommendation-Engine &&
        .venv/Scripts/python src/train_two_tower_model.py
        """
    )

    sync_redis = BashOperator(
        task_id="sync_redis",
        bash_command="""
        cd D:/Studies/banglore_intern/Context-Aware-Neural-Recommendation-Engine &&
        .venv/Scripts/python src/redis_sync.py
        """
    )

    generate_embeddings >> sync_redis

    print("DAG Loaded Successfully")