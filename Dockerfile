FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV CMAKE_BUILD_PARALLEL_LEVEL=2
COPY pyproject.toml README.md LICENSE CMakeLists.txt ./
COPY src ./src
COPY cpp ./cpp
COPY vendor ./vendor
RUN pip install --no-cache-dir .
COPY examples ./examples
CMD ["python", "examples/diffuse_crossing_planes.py"]
