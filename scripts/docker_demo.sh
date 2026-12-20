#!/bin/sh
# Keep this Compose project separate from the native stack and default Compose demo.
set -eu
cd "$(dirname "$0")/.."
export INFERGRID_GATEWAY_PORT=28080 INFERGRID_GRAFANA_PORT=23000 INFERGRID_PROMETHEUS_PORT=29090
export INFERGRID_IMAGE=infergrid:demo
compose() { docker compose -p infergrid-demo "$@"; }
case "${1:-start}" in
    stop) compose down; exit ;;
    config) compose config; exit ;;
    start) compose up --build --wait --wait-timeout 900 ;;
    check) ;;
    *) echo "Usage: $0 [start|check|config|stop]" >&2; exit 2 ;;
esac
python3 scripts/check_stack.py --gateway 28080 --grafana 23000
python3 -m infergrid benchmark --backend gateway --port 28080 --clients 2 4 --requests 8
echo "Docker gateway http://127.0.0.1:28080/health"
echo "Docker dashboard http://127.0.0.1:23000/d/infergrid"
