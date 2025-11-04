# dags/capstone_etl/dependencies/postgres_loader.py
import os
import logging
import psycopg2
from psycopg2.extras import execute_batch
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
load_dotenv(os.path.expanduser("~/airflow/.env"))

def load_to_postgres(**context):
    data = context['ti'].xcom_pull(key='transformed_data', task_ids='transform_data')
    if not data:
        logger.warning("⚠️ No transformed data to load.")
        return

    postgres_uri = os.getenv("POSTGRE_URI")
    if not postgres_uri:
        raise ValueError("❌ Missing POSTGRE_URI in .env file")

    conn = psycopg2.connect(postgres_uri)
    cur = conn.cursor()

    cur.execute("""
    CREATE SCHEMA IF NOT EXISTS analytics;
    CREATE TABLE IF NOT EXISTS analytics.clean_data (
        time_generated TIMESTAMP NOT NULL,
        cow_id VARCHAR(50) NOT NULL,
        sensor_id VARCHAR(50) NOT NULL,
        eat_speed FLOAT,
        temperature FLOAT,
        anomaly_score FLOAT,
        PRIMARY KEY (time_generated, cow_id, sensor_id)
    );
    """)

    insert_query = """
        INSERT INTO analytics.clean_data (
            time_generated, cow_id, sensor_id, eat_speed, temperature, anomaly_score
        ) VALUES (%s, %s, %s, %s, %s, %s)
        ON CONFLICT (time_generated, cow_id, sensor_id)
        DO UPDATE SET
            eat_speed = EXCLUDED.eat_speed,
            temperature = EXCLUDED.temperature,
            anomaly_score = EXCLUDED.anomaly_score;
    """

    try:
        records = [
            (
                record.get("time_generated"),
                record.get("cow_id"),
                record.get("sensor_id"),
                record.get("eat_speed"),
                record.get("temperature"),
                record.get("anomaly_score"),
            )
            for record in data
        ]

        execute_batch(cur, insert_query, records, page_size=1000)
        conn.commit()
        logger.info(f"✅ Successfully loaded {len(records)} records into PostgreSQL.")

    except Exception as e:
        conn.rollback()
        logger.error(f"❌ Error loading data to PostgreSQL: {e}")
        raise

    finally:
        cur.close()
        conn.close()
        logger.info("🔒 PostgreSQL connection closed.")
