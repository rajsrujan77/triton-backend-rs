#!/bin/bash
set -e

IMAGE_NAME="triton-rust-jit"
CONTAINER_NAME="triton-jit-test"

echo "=== Building Docker Image ==="
# Ensure we run from project root context
# Navigate to script dir then up one level
pushd "$(dirname "$0")/.." > /dev/null
sudo docker build -f tests/Dockerfile -t $IMAGE_NAME .
popd > /dev/null

echo "=== Starting Triton Server ==="
# Remove existing container if any
sudo docker rm -f $CONTAINER_NAME || true

sudo docker run -d --name $CONTAINER_NAME \
    -p 8000:8000 -p 8001:8001 -p 8002:8002 \
    $IMAGE_NAME tritonserver --model-repository=/opt/tritonserver/model_repository --log-verbose=1

echo "=== Waiting for Triton to start... ==="
# Loop until health endpoint returns 200
for i in {1..30}; do
    if curl -s -f http://localhost:8000/v2/health/ready; then
        echo "Triton is ready!"
        break
    fi
    echo -n "."
    sleep 2
done

echo "=== Running Test Client ==="
# Using user provided environment
/home/raj/Documents/Envs/py310_env/bin/python test_client.py

echo "=== Cleaning Up ==="
# sudo docker stop $CONTAINER_NAME
