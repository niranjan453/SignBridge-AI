FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/backend:/app/ml
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY backend/requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY backend/ ./backend/
COPY ml/ ./ml/
WORKDIR /app/ml
RUN python prepare_pose.py && useradd --create-home signbridge && mkdir -p /app/temp/uploads && chown -R signbridge /app/temp
USER signbridge
EXPOSE 8000
CMD ["sh", "-c", "alembic -c ../backend/alembic.ini upgrade head && exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --ws websockets --ws-max-size 524288 --ws-max-queue 30 --no-access-log"]
