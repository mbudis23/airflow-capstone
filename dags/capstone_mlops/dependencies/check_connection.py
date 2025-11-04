# dags/capstone_mlops/dependencies/check_connection.py
import psycopg2
from airflow.decorators import task

@task()
def check_connection(postgre_uri: str):
    conn = psycopg2.connect(postgre_uri)
    cur = conn.cursor()
    cur.execute("SELECT 1;")
    cur.close()
    conn.close()
    return "PostgreSQL connection successful"
