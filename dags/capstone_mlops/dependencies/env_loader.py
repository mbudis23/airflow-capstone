# dags/capstone_mlops/dependencies/env_loader.py
import os
from dotenv import load_dotenv

def load_postgre_uri() -> str:
    dotenv_path = os.path.expanduser("~/airflow/.env")
    load_dotenv(dotenv_path=dotenv_path)
    uri = os.getenv("POSTGRE_URI")
    if not uri:
        raise ValueError("POSTGRE_URI not set or .env file not found")
    return uri

