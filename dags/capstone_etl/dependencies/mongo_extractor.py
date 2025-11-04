# dags/capstone_etl/dependencies/mongo_extractor.py
import os
import logging
from pymongo import MongoClient
from psycopg2 import connect
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
load_dotenv(os.path.expanduser("~/airflow/.env"))

def get_last_timestamp_from_postgres():
    conn = connect(os.getenv("POSTGRE_URI"))
    cursor = conn.cursor()
    cursor.execute("SELECT MAX(time_generated) FROM analytics.clean_data;")  # ✅ perbaikan
    last_ts = cursor.fetchone()[0]
    conn.close()
    return last_ts

def extract_from_mongo(**context):
    mongo_uri = os.getenv("MONGO_URI")
    mongo_db = os.getenv("MONGO_DB")
    if not mongo_uri or not mongo_db:
        raise ValueError("Missing MONGO_URI or MONGO_DB in .env")

    client = MongoClient(mongo_uri)
    db = client[mongo_db]
    collection = db["sensor_data"]

    last_ts = get_last_timestamp_from_postgres()
    query = {"timestamp": {"$gt": last_ts.isoformat()}} if last_ts else {}
    data = list(collection.find(query, {"_id": 0}))

    context["ti"].xcom_push(key="raw_data", value=data)
    logger.info(f"✅ Extracted {len(data)} records from MongoDB")
    client.close()