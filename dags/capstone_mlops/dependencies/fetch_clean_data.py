# dags/capstone_mlops/dependencies/fetch_clean_data.py
import psycopg2
import pandas as pd
from airflow.decorators import task
from airflow.exceptions import AirflowSkipException
from capstone_mlops.dependencies.feature_engineering import add_temporal_features

@task()
def fetch_clean_data(postgre_uri: str):
    conn = psycopg2.connect(postgre_uri)
    cur = conn.cursor()
    cur.execute("""
        SELECT time_generated, cow_id, eat_speed, temperature
        FROM analytics.clean_data
        WHERE eat_speed IS NOT NULL AND temperature IS NOT NULL;
    """)
    rows = cur.fetchall()
    cur.close()
    conn.close()
    if not rows:
        raise AirflowSkipException("No data found in analytics.clean_data")
    df = pd.DataFrame(rows, columns=["time_generated", "cow_id", "eat_speed", "temperature"])
    df = add_temporal_features(df)
    df["time_generated"] = df["time_generated"].astype(str)
    return df.to_dict(orient="records")
