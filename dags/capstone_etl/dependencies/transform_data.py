import logging
import pandas as pd
import os

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def transform_data(**context):
    raw_data = context['ti'].xcom_pull(key='raw_data', task_ids='extract_mongo')

    if not raw_data:
        logger.warning("⚠️ No data received for transformation.")
        return

    df = pd.DataFrame(raw_data)
    if df.empty:
        logger.warning("⚠️ Empty DataFrame after loading raw data.")
        return

    AGG_SECONDS = int(os.getenv("AGG_SECONDS", 16))
    freq_str = f"{AGG_SECONDS}S"
    logger.info(f"⏱️ Aggregation interval set to every {AGG_SECONDS} seconds.")

    df = df.rename(columns={'uid': 'cow_id', 'temp': 'temperature'})
    if 'sensor_id' not in df.columns:
        df['sensor_id'] = df['topic'].apply(
            lambda x: x.split('/')[-1] if isinstance(x, str) else 'unknown'
        )

    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df = df.dropna(subset=['timestamp', 'cow_id', 'weight'])
    df = df.sort_values(by=['cow_id', 'timestamp']).reset_index(drop=True)

    df['time_generated'] = df['timestamp'].dt.floor(freq_str)
    agg_df = (
        df.groupby(['cow_id', 'sensor_id', 'time_generated'])
          .agg({
              'weight': ['first', 'last'],
              'temperature': 'mean'
          })
          .reset_index()
    )
    agg_df.columns = ['cow_id', 'sensor_id', 'time_generated', 'weight_first', 'weight_last', 'temperature']

    agg_df['eat_speed'] = (agg_df['weight_last'] - agg_df['weight_first']) / (AGG_SECONDS / 60)
    agg_df['anomaly_score'] = None
    agg_df['time_generated'] = agg_df['time_generated'].astype(str)

    transformed_data = agg_df.to_dict(orient='records')
    context['ti'].xcom_push(key='transformed_data', value=transformed_data)

    logger.info(f"✅ Transformed {len(transformed_data)} records with {AGG_SECONDS}s aggregation window.")
    if len(transformed_data) > 0:
        logger.info(f"📊 Sample transformed data:\n{transformed_data[:2]}")
