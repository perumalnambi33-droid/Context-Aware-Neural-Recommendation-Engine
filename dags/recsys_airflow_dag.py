from airflow import DAG
from airflow.operators.bash import BashOperator
from datetime import datetime, timedelta

default_args = {
    'owner': 'somadharsini',  # Aligned with project branch conventions
    'depends_on_past': False,
    'email_on_failure': False,
    'retries': 2,
    'retry_delay': timedelta(minutes=5),
}

with DAG(
    dag_id='recsys_weekly_retraining_pipeline',
    default_args=default_args,
    description='Orchestrates data preprocessing, Two-Tower training, and Redis feature sync',
    schedule_interval='@weekly',
    start_date=datetime(2026, 5, 22),
    catchup=False,
    tags=['recommendation_engine', 'production'],
) as dag:

    preprocess_task = BashOperator(
        task_id='run_pyspark_preprocessing',
        bash_command='python /opt/airflow/src/run_preprocessing.py',
    )

    train_task = BashOperator(
        task_id='retrain_twotower_model',
        bash_command='python /opt/airflow/src/train_twotower.py',
    )

    sync_task = BashOperator(
        task_id='sync_redis_feature_store',
        bash_command='python /opt/airflow/src/redis_sync.py',
    )

    deploy_task = BashOperator(
        task_id='reload_fastapi_service',
        bash_command='pkill -HUP -f uvicorn', 
    )

    preprocess_task >> train_task >> sync_task >> deploy_task