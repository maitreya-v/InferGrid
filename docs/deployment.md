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

The CPU profile has one generation slot per worker and two to four replicas. The gateway caps active calls at the smaller of four and the current ready-worker count. With two replicas, extra requests wait in the gateway. Newly discovered capacity wakes queued requests. On scale-in, active calls retain their reservations until release. A pod termination can still interrupt a live stream.

The [KEDA trigger](../deploy/base/kubernetes/autoscaling.yaml) adds the last 30 seconds’ peak active and waiting counts to increases in queue-limit and queue-full rejections. One unit of demand targets one replica. This is an intentionally aggressive signal for a small demo. Peak counts at different times may overlap and a rejected call is not necessarily still waiting. Recent rejections help detect bursts between scrapes. The HPA uses a 45-second scale-down stabilization window. Scale-down also depends on scrape and controller timing. The [Prometheus fixture](../scripts/scaling_rules.py) checks the input signal against simulated idle, queue, rejection and recovery intervals.

The CPU gateway limits queue waits to 1,200 ms and asks Ollama for one generation thread per pod. Compose assigns two threads to worker A and one to B, matching their respective CPU limits. Each has one slot, and the Compose queue limit is 2,500 ms. Rebuild the gateway and recreate workers when changing these settings. See the [Compose comparison](../examples/traffic/#containers-with-unequal-capacity) and [Kubernetes recovery test](../examples/traffic/#kubernetes-scale-out) for measurements before and after these changes.

## Operational scope

The manifests use ClusterIP services, no external ingress, and an anonymous read-only Grafana viewer. Keep these services in a trusted development environment. They lack application authentication, TLS, durable telemetry storage, multi-gateway coordination and graceful draining during pod termination. Use local port forwarding for inspection. Load shedding and deadlines are documented in the [scheduling guide](scheduling.md).

## Side-by-side Docker demo

From the repository root, run `sh scripts/docker_demo.sh`. It builds a separate Compose project named `infergrid-demo` with its own volumes and image tag, waits for readiness, validates the dashboard, and benchmarks the two CPU workers. The [playground](http://127.0.0.1:28080/), [Grafana](http://127.0.0.1:23000/d/infergrid) and [Prometheus](http://127.0.0.1:29090/) use separate host ports. The default Compose ports remain unchanged. Let one benchmark finish before starting another. Use `sh scripts/docker_demo.sh check` to retest or `sh scripts/docker_demo.sh stop` to remove the containers while retaining model volumes.

## Disposable scale-out test

Install Docker, kubectl, kind, Helm and Python 3.10+ on a development machine. Run `sh scripts/cluster_test.sh`. The script creates a new kind cluster with a temporary kubeconfig, builds and loads the image, installs KEDA 2.21.0 and deploys the CPU stack. It needs network access to download images, the chart and Qwen weights. Allow space for four worker pods and keep local port 38080 free.

The test verifies that two workers are initially visible, sends sustained traffic for two minutes and checks for four desired replicas and four discovered workers. It saves a sampled gateway timeline under `results/clusters/` and checks generation after scaling. A load replay with HTTP or stream errors still returns a nonzero exit code, even if scaling succeeded. It deletes only its own temporary cluster on exit. After the replay drains, it waits for two desired replicas, checks that the gateway sees two workers and two slots, and verifies another generation. The initial warm-up, scale-out and scale-in each require an available cluster. Use a separate idle development machine when comparing performance.

## Experimental split serving

The [split overlay](../deploy/disaggregated/kustomization.yaml) assigns one NVIDIA GPU to a single prefill producer and one to a decode consumer. It uses vLLM 0.35.0 and the [NIXL pull protocol](https://docs.vllm.ai/en/v0.35.0/features/nixl_connector_usage/). Keep the worker network private. Provision compatible NIXL and UCX transports with direct pod connectivity, including the side channels on ports 5600 and 5601. Model weights and cache layouts must agree. GPU infrastructure can incur charges.

Render with `kubectl kustomize deploy/disaggregated`. To test on an isolated GPU cluster with the gateway image already available, use the Kubernetes steps above with `deploy/disaggregated` as the overlay. Wait for both producer and workers deployments, then port-forward the gateway and run a streaming observation. Check producer and consumer logs for a successful block transfer before drawing conclusions about GPU performance.

1. The gateway receives a prompt and picks a decode worker. It sends a one-token, nonstreaming prefill request to its configured producer.
2. The gateway passes the producer's transfer descriptor and original token budget to the consumer. The consumer reads KV blocks directly from the producer. Incomplete descriptors fail the request.
3. Only the consumer's text and usage reach the client. The gateway retains no KV tensors or cross-request transfer handles. With health checks enabled, missing producer capacity removes consumers from readiness.

This experiment supports one model and one producer. It tests per-request KV handoff. Persistent cross-request distributed cache eviction, high availability for the producer, and automatic GPU provisioning remain outside its scope. The HTTP contract is covered with test doubles. Hardware transfer requires a separate live test.


## Verify a GPU deployment

Run one profile at a time on a dedicated test cluster with the matching overlay already deployed. Supply its explicit kubectl context. The checks open a temporary loopback port-forward and send four real prompts. They create no cluster resources and never request new GPUs.

```sh
python3 -m scripts.gpu_test --context "$GPU_CONTEXT" --mode replicas
python3 -m scripts.gpu_test --context "$GPU_CONTEXT" --mode split
```

For replicas, both ready GPU workers must complete requests. For split serving, the test requires one producer and one consumer. It reads [NIXL metrics](https://docs.vllm.ai/en/v0.35.0/features/nixl_connector_usage/) before and after generation through the Kubernetes pod proxy. The consumer must report increases in successful transfers and transferred bytes, with no increase in failures. Reading pod metrics requires access to the pod proxy. Run without other traffic because those metrics are cumulative across clients. Results are written to `results/gpu/`. A manifest validation or a test with mocked counters does not verify GPU hardware.
