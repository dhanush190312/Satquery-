# SatQuery AI - Production Dockerfile
FROM python:3.10-slim

WORKDIR /app

# Install system dependencies (including GDAL/GEOS libraries if needed)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy project files
COPY pyproject.toml README.md ./
COPY satquery ./satquery
COPY tools ./tools

# Install dependencies and project in editable mode
RUN pip install --no-cache-dir -e ".[data,api]"

# Generate demo scenes on build
RUN python tools/make_demo_scenes.py

# Expose port
EXPOSE 8000

# Run satquery serve
CMD ["python", "-m", "satquery.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
