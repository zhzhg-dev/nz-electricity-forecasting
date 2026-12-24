FROM python:3.12-slim
WORKDIR /opt/uni
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
COPY requirements*.txt ./
RUN python -m pip install --no-cache-dir -r requirements-api.txt
COPY src ./src
COPY models/v5_*.npz models/v5_*.json ./models/
COPY models/v6_long_gap.npz models/v6_long_gap.json ./models/
COPY models/v6_nowcast.npz models/v6_nowcast.json ./models/
COPY config/config.yaml ./config/
COPY data/snapshots/uni_demand_2023_2025.csv* ./data/snapshots/
COPY reports/monitor_reference.json ./reports/
RUN python -m src.models.registry && mkdir -p data/interim/observations && chown 10001 data/interim/observations
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=20s --timeout=8s --start-period=15s CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health',timeout=5)"
CMD ["uvicorn","src.api:app","--host","0.0.0.0","--port","8000"]
