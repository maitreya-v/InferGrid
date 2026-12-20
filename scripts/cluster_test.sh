#!/bin/sh
# Disposable kind cluster with its own kubeconfig. Never target the user's current cluster.
set -eu
cd "$(dirname "$0")/.."
for tool in docker kubectl kind helm python3; do
    command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 1; }
done
docker version --format '{{.Server.Version}}'
tmp=$(mktemp -d)
export KUBECONFIG="$tmp/config"
name="infergrid-$(date +%s)-$$"
created=no
forward=
watcher=
load=
cleanup() {
    code=$?
    if [ "$created" = yes ] && [ "$code" -ne 0 ]; then
        kubectl -n infergrid get pods,hpa,scaledobject || true
    fi
    if [ -n "$load" ]; then kill "$load" 2>/dev/null || true; fi
    if [ -n "$watcher" ]; then kill "$watcher" 2>/dev/null || true; fi
    if [ -n "$forward" ]; then kill "$forward" 2>/dev/null || true; fi
    if [ "$created" = yes ]; then kind delete cluster --name "$name"; fi
    rm -f "$KUBECONFIG" "$tmp/port.log"
    rmdir "$tmp" || true
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM
kind create cluster --name "$name" --kubeconfig "$KUBECONFIG" --wait 180s
created=yes
test "$(kubectl config current-context)" = "kind-$name"
docker build -t infergrid:local .
kind load docker-image infergrid:local --name "$name"
helm install keda keda --repo https://kedacore.github.io/charts --namespace keda \
    --create-namespace --version 2.21.0 --wait --timeout 5m
kubectl apply -k deploy/base
kg() { kubectl -n infergrid "$@"; }
for app in workers gateway prometheus; do kg rollout status deployment/"$app" --timeout=12m; done
kubectl -n infergrid port-forward service/gateway 38080:8080 >"$tmp/port.log" 2>&1 &
forward=$!
wait_for_workers() {
    python3 - "$1" "$2" <<'PY'
import json, sys, time, urllib.request
target, deadline = int(sys.argv[1]), time.monotonic() + int(sys.argv[2])
while time.monotonic() < deadline:
    try:
        with urllib.request.urlopen("http://127.0.0.1:38080/health", timeout=3) as r:
            state = json.load(r)
            workers = state["workers"]
        print("Ready workers", [w["port"] for w in workers], flush=True)
        if len(workers) == target and state["capacity"] == target:
            break
    except OSError:
        pass
    time.sleep(5)
else:
    sys.exit(f"Gateway did not converge to {target} workers and slots")
PY
}
sleep 2
kill -0 "$forward" || { cat "$tmp/port.log"; exit 1; }
mkdir -p results/clusters
samples="results/clusters/$name.csv"
echo "Worker timeline will be saved to $samples"
python3 scripts/watch_workers.py "$samples" &
watcher=$!
wait_for_workers 2 120
python3 -m infergrid observe --port 38080 --backend gateway "Say hello."
kubectl apply -f deploy/base/kubernetes/autoscaling.yaml
kg wait --for=condition=Ready scaledobject/worker-demand --timeout=180s
python3 -m infergrid replay --port 38080 --requests 1440 --burst 24 --rate 12 --inflight 24 &
load=$!
# Both the HPA and the gateway must observe an increase over the initial two replicas.
kg wait --for=jsonpath='{.spec.replicas}'=4 deployment/workers --timeout=120s
kg get hpa
wait_for_workers 4 600
echo "Gateway discovered all four workers."
# A stress run can fail independently of KEDA. Always check recovery after draining.
status=0
wait "$load" || status=$?
load=
kg get hpa
python3 -m infergrid observe --port 38080 --backend gateway "Say hello again."
echo "Waiting for KEDA to return to two replicas."
kg wait --for=jsonpath='{.spec.replicas}'=2 deployment/workers --timeout=300s
kg rollout status deployment/workers --timeout=180s
wait_for_workers 2 120
python3 -m infergrid observe --port 38080 --backend gateway "Say hello after scaling down."
kg get pods,hpa
echo "Verified KEDA scale-out, scale-in, worker discovery and post-load generation."
if [ "$status" -ne 0 ]; then
    echo "The load generator reported failed requests. Inspect the replay CSV." >&2
fi
exit "$status"
