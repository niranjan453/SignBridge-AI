FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app/backend:/app/ml \
    INFERENCE_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 MPLBACKEND=Agg
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 libportaudio2 ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY backend/requirements-render.txt .
RUN pip install --no-cache-dir --only-binary=:all: -r requirements-render.txt && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu && \
    pip install --no-cache-dir --no-deps mediapipe==0.10.21
COPY backend/app /app/backend/app
COPY backend/migrations /app/backend/migrations
COPY backend/alembic.ini /app/backend/alembic.ini
COPY ml /app/ml
WORKDIR /app/ml
ENV PALM_CACHE=/app/palm.npz
RUN python freeze_palm.py && python prepare_pose.py && useradd --create-home spring && mkdir -p /app/temp/uploads && chown -R spring /app/temp
USER spring
RUN python -c "from inference import Predictor; p=Predictor('cpu'); p.close()"
CMD ["sh","-c","alembic -c ../backend/alembic.ini upgrade head && exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1 --ws websockets --ws-max-size 524288 --ws-max-queue 2 --no-access-log"]
