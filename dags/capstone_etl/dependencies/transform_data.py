# dags/capstone_etl/dependencies/transform_data.py
import logging
import pandas as pd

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

    # Normalisasi kolom
    df = df.rename(columns={'uid': 'cow_id', 'temp': 'temperature'})
    if 'sensor_id' not in df.columns:
        df['sensor_id'] = df['topic'].apply(lambda x: x.split('/')[-1] if isinstance(x, str) else 'unknown')

    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df = df.dropna(subset=['timestamp', 'cow_id', 'weight'])
    df = df.sort_values(by=['cow_id', 'timestamp'])

    # Hitung kecepatan makan (kg per menit)
    df['prev_weight'] = df.groupby('cow_id')['weight'].shift(1)
    df['prev_timestamp'] = df.groupby('cow_id')['timestamp'].shift(1)
    df['delta_weight'] = df['weight'] - df['prev_weight']
    df['delta_time_min'] = (df['timestamp'] - df['prev_timestamp']).dt.total_seconds() / 60
    df['eat_speed'] = df['delta_weight'] / df['delta_time_min']
    df.loc[df['delta_time_min'] <= 0, 'eat_speed'] = None
    df['eat_speed'] = df['eat_speed'].fillna(0)

    # Agregasi per menit, ambil rata-rata temperature juga
    df['time_generated'] = df['timestamp'].dt.floor('min')
    agg_df = (
        df.groupby(['cow_id', 'sensor_id', 'time_generated'])
        .agg({
            'eat_speed': 'mean',
            'temperature': 'mean'
        })
        .reset_index()
    )

    # Tambahkan kolom anomaly_score (kosong untuk sekarang)
    agg_df['anomaly_score'] = None
    agg_df['time_generated'] = agg_df['time_generated'].astype(str)

    transformed_data = agg_df.to_dict(orient='records')

    context['ti'].xcom_push(key='transformed_data', value=transformed_data)
    logger.info(f"✅ Transformed {len(transformed_data)} records.")
    if len(transformed_data) > 0:
        logger.info(f"📊 Sample transformed data:\n{transformed_data[:2]}")
