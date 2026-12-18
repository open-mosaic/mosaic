---
icon: fontawesome/brands/docker
title: Quick Start (AMD, Docker)
---

<!--
SPDX-FileCopyrightText: 2025 Delos Data Inc
SPDX-License-Identifier: Apache-2.0
-->

This guide will help you set up Mosaic to monitor collective metrics across multiple AMD GPUs using vLLM.
For NVIDIA GPUs, see [Quick Start (NVIDIA, Docker)](./quickstart.md).

# Prerequisites

## Hardware

A minimum of 2 GPUs is required to generate collective metrics.
This tutorial assumes a single server equipped with 2 AMD GPUs.

## Software

ROCm on the host and a Docker runtime with the Compose plugin are required.

- [Install ROCm](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/)
- [Install Docker Engine](https://docs.docker.com/engine/install/)

Your user must be in the `docker`, `render` and `video` groups:

``` bash title="Check group membership"
id -nG | tr ' ' '\n' | grep -E '^(docker|render|video)$'   # all three should appear
```

# Environment Setup

Fetch the source repository and build the ROCm image.
Run all later commands from the root of the repository.

``` bash title="Clone the Mosaic repository"
git clone https://github.com/open-mosaic/mosaic.git
cd mosaic
```

``` bash title="Build the ROCm vLLM image"
docker build -t openmosaic/mosaic-vllm:rocm -f profiler/Dockerfile.rocm profiler
```

The first build downloads the ROCm vLLM base image (about 31 GB) and takes 10–15 minutes after that.
Later builds reuse the cache and finish in seconds.

# Generate Mosaic Metrics Scraping Configuration

We need to generate one metric scraping configuration per GPU server in production deployment.
For this quick start tutorial, we only need to do it for one host:

``` bash title="Scrape configuration from Docker host"
./deployments/file_sd_configs/file-sd-config-generate.sh "$(hostname)" -i 172.17.0.1 \
  --gpu-exporter-port 5053 \
  --vllm-port 8080
```

``` bash title="Add the GPU PCIe exporter target"
cat >> "deployments/file_sd_configs/$(hostname).yaml" <<EOF
- targets:
  - "172.17.0.1:5052"
  labels:
    job: gpu_pcie_exporter-$(hostname)
    host: $(hostname)
    __scrape_interval__: "10s"
    __scrape_timeout__: "5s"
EOF
```

!!! tip
    The generator overwrites the file. If you run it again, run the `cat` command again too.

Make sure `$(hostname).yaml` is the only `.yaml` file in the folder. Delete any others, or their targets show as `down` in Prometheus:

``` bash title="List scrape configurations"
ls deployments/file_sd_configs/*.yaml
```

# Launch Mosaic Infrastructure

Mosaic relies on the LGTM (Loki, Grafana, Tempo, Mimir) stack and specific hardware exporters to collect and visualize data.

First check that no Mosaic containers are running. This command should print nothing:

``` bash title="Check for running Mosaic containers"
docker ps --format '{{.Names}}' | grep mosaic
```

``` bash title="Launch LGTM stack"
docker compose -f ./deployments/docker-compose.yml up -d
```

``` bash title="Launch GPU and System exporters"
docker compose -f ./deployments/amd-gpu-monitoring/docker-compose.yml \
  --profile=node-exporter \
  --profile=amd-device-exporter \
  --profile=process-exporter \
  up -d
```

``` bash title="Check the GPU exporters"
curl -s localhost:5053/metrics | grep -m1 '^gpu_'          # AMD device metrics
curl -s localhost:5052/metrics | grep '^gpu_pcie_port'     # one line per GPU
```

# Deploy Reference Workload

The following commands launch a vLLM container with the Mosaic profiler plugin and serve the `Qwen/Qwen3-8B` model.
Metrics are configured to stream to Mosaic while the inference is running.

``` bash title="Launch vLLM"
export RENDER_GID=$(getent group render | cut -d: -f3)
export MOSAIC_HOSTNAME=$(hostname)

docker compose -f ./deployments/docker-compose-vllm-rocm.yml up -d
docker logs -f mosaic-vllm      # wait for "Application startup complete.", then press Ctrl+C
```

The first start downloads the model (about 16 GB). When the model is already downloaded, vLLM is ready in about 1 minute.

!!! note
    Compose may warn about `orphan containers ([mosaic-pipeline-analyzer mosaic-otel-lgtm])`. Ignore it.
    Both compose files are in `deployments/`, so Compose treats them as one project.
    **Do not** add `--remove-orphans`: it would remove Grafana and Prometheus.

# Verification

## Confirm Model Status

Verify that the model is being served correctly:

``` bash
curl -s localhost:8080/v1/models | jq '.data[].root'
```

Expected Output: `"Qwen/Qwen3-8B"`

## Verify Metrics Generation

Send inference requests to generate workload and populate the Mosaic metrics.
The dashboards show rates over the last 30 seconds, so keep requests running while you look at them.
This loop sends 30 requests, one after another, for about 4 minutes:

``` bash
for i in $(seq 1 30); do
  curl -s -o /dev/null -w "request $i: HTTP %{http_code} in %{time_total}s\n" \
    localhost:8080/v1/completions -H "Content-Type: application/json" \
    -d '{"model":"Qwen/Qwen3-8B","prompt":"Once upon a time","max_tokens":512}'
done
```

Each line should show `HTTP 200`. On 2x Radeon AI PRO R9700, each request takes about 8 seconds.

Check that the profiler metrics reached Prometheus:

``` bash
curl -s localhost:9090/api/v1/label/__name__/values | jq -r '.data[]' | grep '^nccl_profiler' | head
```

You should see names such as `nccl_profiler_collective_bytes_total` and `nccl_profiler_collective_time_microseconds_bucket`.

You can then observe the metrics via Grafana dashboard at [http://localhost:3000](http://localhost:3000).
For a remote server, use `ssh -L 3000:localhost:3000 <server>`.

- **NCCL Profiler - Comprehensive Dashboard**: collective operations measured by the profiler.
- **System Details - AMD** and **Overall Status**: GPU and host metrics from the exporters.

# Clean Up

``` bash title="Stop all Mosaic containers"
docker compose -f ./deployments/docker-compose-vllm-rocm.yml down
docker compose -f ./deployments/amd-gpu-monitoring/docker-compose.yml \
  --profile=node-exporter --profile=amd-device-exporter --profile=process-exporter down
docker compose -f ./deployments/docker-compose.yml down
```

# Congratulations

You have successfully:

- Deployed the Mosaic observability stack with AMD GPU exporters.
- Built the ROCm vLLM image with the Mosaic profiler.
- Served a large language model using vLLM on AMD GPUs.
- Triggered and verified live metric collection.

Interested in learning more about Mosaic?
Visit [Architecture](./architecture.md) and [Profiler Design](./design.md) for more details.
