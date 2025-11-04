# dags/capstone_etl/dag_etl.py
from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
from capstone_etl.dependencies.mongo_extractor import extract_from_mongo
from capstone_etl.dependencies.transform_data import transform_data
from capstone_etl.dependencies.postgres_loader import load_to_postgres
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv(os.path.expanduser("~/airflow/.env"))

default_args = {
    'owner': 'mbudis23',
    'depends_on_past': False,
    'email_on_failure': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}



with DAG(
    dag_id='etl_mongo_to_postgres',
    default_args=default_args,
    description='ETL from MongoDB capstone_d06 to PostgreSQL analytics.clean_data',
    schedule_interval='@hourly',
    start_date=datetime(2025, 11, 1),
    catchup=False,
    tags=['etl', 'mongo', 'postgres']
) as dag:


    extract_task = PythonOperator(
        task_id='extract_mongo',
        python_callable=extract_from_mongo,
    )

    transform_task = PythonOperator(
        task_id='transform_data',
        python_callable=transform_data,
    )


    load_task = PythonOperator(
        task_id='load_postgres',
        python_callable=load_to_postgres,
    )

    extract_task >> transform_task >> load_task