
from pathlib import Path
import os
import psycopg
from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_DIR / ".env"

load_dotenv(ENV_PATH, override=True)

try:
    conn = psycopg.connect(
        host=os.getenv("POSTGRES_HOST"),
        port=os.getenv("POSTGRES_PORT"),
        dbname=os.getenv("POSTGRES_DB"),
        user=os.getenv("POSTGRES_USER"),
        password=os.getenv("POSTGRES_PASSWORD")
    )

    print("PostgreSQL connection successful!")

    with conn.cursor() as cur:
        cur.execute("SELECT current_user, current_database();")
        print("Connection details:", cur.fetchone())

    conn.close()

except Exception as e:
    print("PostgreSQL connection failed:")
    print(e)
