
# dags/capstone_mlops/dependencies/fetch_clean_data.py
import psycopg2
from airflow.decorators import task
from airflow.exceptions import AirflowSkipException

@task()
def fetch_clean_data(postgre_uri: str):
    conn = psycopg2.connect(postgre_uri)
    cur = conn.cursor()
    cur.execute("""
        SELECT cow_id, eat_speed, temperature
        FROM analytics.clean_data
        WHERE eat_speed IS NOT NULL AND temperature IS NOT NULL;
    """)
    rows = cur.fetchall()
    cur.close()
    conn.close()
    if not rows:
        raise AirflowSkipException("No data found in analytics.clean_data")
    return [{"cow_id": r[0], "eat_speed": r[1], "temperature": r[2]} for r in rows]
