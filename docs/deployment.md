# Deploy InferGrid

The reference stack has one gateway, two independent inference workers, Prometheus and Grafana. The gateway holds the queue, adaptive rate histories and prefix estimates in memory. A gateway restart resets that state. Each worker serves a full model replica. This distributes requests across processes, with no model sharding. A laptop still shares one physical CPU and memory pool.

## Native demo on Apple Silicon

The local launcher uses the Mac's installed Ollama executable, existing Qwen2.5 0.5B weights, Python 3.10 or newer, curl and tar. It requests CPU-only inference with two parallel slots per worker. If you normally keep the Ollama app running on 11434, quit it before starting this demo. The launcher checks for port conflicts before starting any service. It will not stop a service owned by another process.

```sh
python3 scripts/local_stack.py start
python3 scripts/local_stack.py status
python3 scripts/check_stack.py --gateway 18080
python3 -m infergrid observe --backend gateway --port 18080 "Explain prefill in one sentence."
python3 -m infergrid benchmark --backend gateway --port 18080 --clients 4 8 --requests 20 --slo-ms 1000 2500 4000
```

| Component | Local address |
| --- | --- |
| Gateway | [Health and worker assignments](http://127.0.0.1:18080/health) |
| Workers | 127.0.0.1 on ports 11434 and 11435 |
| Grafana | [Inference traffic](http://127.0.0.1:3000/d/infergrid) |
| Prometheus | [Scrape targets](http://127.0.0.1:9090/targets) |

First start downloads pinned macOS ARM64 releases of Prometheus and Grafana, verifies their SHA-256 checksums, and installs them inside the ignored `results/local/` directory. Logs, worker state, provisioning files and the last 24 hours of Prometheus data also live there. The launcher uses the existing model store. Keep this directory in place while the stack is running.

The supervisor survives closing the launching terminal. It restarts a lost worker after eight seconds and shuts the stack down if the gateway, Prometheus or Grafana exits. It installs no login item. After a reboot, run `start` again. The dashboard refreshes every five seconds. Its default window is 15 minutes, so send new traffic if it is idle.

```sh
python3 scripts/local_stack.py restart
python3 scripts/local_stack.py stop
```

## Docker Compose on a development machine

```sh
docker compose up --build --wait --wait-timeout 600
python3 scripts/check_stack.py
python3 -m infergrid benchmark --backend gateway --workload shared --clients 1 4 --requests 100
```

The two CPU workers have different limits of two CPUs and one CPU. Each worker downloads Qwen2.5 0.5B into its own named volume if missing. Their model servers stay inside the Compose network. The gateway uses EDF and adaptive routing. Requests without deadlines retain FIFO order. Predictive rejection is off until the performance model has been calibrated.

| Local service | Address |
| --- | --- |
| Gateway | [Readiness](http://127.0.0.1:8080/ready) and [metrics](http://127.0.0.1:8080/metrics) |
| Grafana | [Inference traffic](http://127.0.0.1:3000/d/infergrid) |
| Prometheus | [Scrape targets](http://127.0.0.1:9090/targets) |

The smoke test expects two ready workers, completes one generation, checks the provisioned Grafana dashboard against the repository, and sends each panel query through the Prometheus datasource. After first startup, allow time for a scrape and for the rates to populate. No data for cache observations means that no successful requests reported that measurement.

Use `docker compose stop worker-b` and `docker compose start worker-b` during a load test to exercise partial failure. Use `--dynamic-workers` for that benchmark. A worker lost during generation can leave an incomplete stream. The client records the failure and the gateway does not replay it. Stop the stack with `docker compose down` to keep downloaded models.

## Kubernetes

Choose an isolated development cluster. Build the gateway and make the `infergrid:local` image available to the nodes. For kind, use `kind load docker-image infergrid:local` with the appropriate cluster name. For a remote cluster, use a registry image available to the cluster and update the image reference. Check the selected context before deployment.

```sh
docker build -t infergrid:local .
kubectl config current-context
kubectl apply -k deploy/base
kubectl -n infergrid rollout status deployment/workers --timeout=10m
kubectl -n infergrid rollout status deployment/gateway
kubectl -n infergrid get pods
```

The base configuration runs CPU Ollama workers. An init container populates a pod-local model volume. A new pod downloads the model again. Readiness verifies model availability. A headless Service exposes ready worker addresses and the gateway checks them every three seconds. The gateway uses IPv4 DNS discovery, so its service account needs no Kubernetes API access.

Use port forwarding in separate terminals for the local client and dashboard.

```sh
kubectl -n infergrid port-forward service/gateway 8080:8080
kubectl -n infergrid port-forward service/grafana 3000:3000
```

Then use the same smoke test and benchmark commands as Compose. To test membership changes with the autoscaler disabled, scale the workers during a long benchmark.

```sh
python3 -m infergrid benchmark --backend gateway --dynamic-workers --clients 8 --requests 500 --slo-ms 800 1800 2600
```

```sh
kubectl -n infergrid scale deployment/workers --replicas=3
```

Dynamic runs make a single unmeasured warm-up and record the observed worker pool on each successful request. The gateway model, policy, concurrency, queue settings and engine must remain stable. Use fixed membership and full warm-up when comparing policies.

### Optional NVIDIA workers

The [NVIDIA overlay](../deploy/nvidia/kustomization.yaml) uses vLLM and a Hugging Face Qwen2.5 0.5B Instruct checkpoint. Render with `kubectl kustomize deploy/nvidia`. On a cluster with the NVIDIA device plugin and suitable GPU capacity, select `kubectl apply -k deploy/nvidia` in place of the base deployment. It requests one GPU per worker and starts two workers. This can incur cloud charges. Model download time and cost differ from the CPU deployment.

### Optional demand-based scaling

Install [KEDA](https://keda.sh/docs/latest/deploy/) on the cluster first. Enable the optional resource with `kubectl apply -f deploy/base/kubernetes/autoscaling.yaml`. Inspect `kubectl -n infergrid get scaledobject,hpa`.

The Prometheus trigger looks at the peak estimated queued work over one minute. It targets 0.5 seconds of queued work per replica, with a range of one to four workers and a five-minute scale-down stabilization window. This is an experimental threshold. It uses the original Qwen time estimates and excludes work already dispatched to inference engines. Model startup, delayed scrapes and the fixed global concurrency cap can limit the benefit of adding replicas. Test on sustained traffic and compare goodput, time to first text and rejections against fixed capacity.

## Operational scope

The manifests use ClusterIP services, no external ingress, and an anonymous read-only Grafana viewer. Keep these services in a trusted development environment. They lack application authentication, TLS, durable telemetry storage, multi-gateway coordination and graceful draining during pod termination. Use local port forwarding for inspection. Load shedding and deadlines are documented in the [scheduling guide](scheduling.md).
