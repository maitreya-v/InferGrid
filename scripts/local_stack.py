"""Run the InferGrid CPU demo on Apple Silicon without a container runtime."""

import argparse
from contextlib import contextmanager
import fcntl
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "results/local"
MONITORING = ROOT / "deploy/base/monitoring"
HOST = "127.0.0.1"
GATEWAY = 18080
WORKERS = (11434, 11435)
PORTS = {"gateway": GATEWAY, "prometheus": 9090, "grafana": 3000,
         **{f"worker-{port}": port for port in WORKERS}}
RELEASES = {
    "prometheus": (
        "https://github.com/prometheus/prometheus/releases/download/v3.17.0/"
        "prometheus-3.17.0.darwin-arm64.tar.gz",
        "9b104a44c145964e774e03a846a81a7021afc2647410a8d486119ca72e8523df",
        "prometheus",
    ),
    "grafana": (
        "https://dl.grafana.com/grafana/release/12.4.17/grafana_12.4.17_47432725128_darwin_arm64.tar.gz",
        "3b7923df51e073b0117546dfbfd25fb4a0195ec6f5697fbe4fced4ca9ebf6238",
        "bin/grafana",
    ),
}


def install(name):
    url, expected, binary = RELEASES[name]
    destination = STATE / f"{name}-{expected[:12]}"
    if (destination / binary).is_file():
        return destination
    downloads = STATE / "downloads"
    downloads.mkdir(exist_ok=True)
    archive = downloads / f"{name}.tgz"
    if not archive.exists():
        print(f"Downloading {name}…", flush=True)
        subprocess.run(["curl", "-fsSL", "--retry", "2", "--max-time", "300",
                        "--proto", "=https", url, "-o", str(archive)], check=True)
    digest = sha256()
    with archive.open("rb") as stream:
        for piece in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(piece)
    if digest.hexdigest() != expected:
        archive.unlink()
        raise RuntimeError(f"Checksum mismatch for {name}. Discarded the archive.")
    with TemporaryDirectory(dir=STATE) as tmp:
        folder = Path(tmp) / "release"
        folder.mkdir()
        subprocess.run(["tar", "xzf", str(archive), "--strip-components", "1", "-C", str(folder)],
                       check=True)
        if not (folder / binary).is_file():
            raise RuntimeError(f"Missing {binary} in the {name} distribution")
        folder.rename(destination)
    archive.unlink()
    return destination


def configure():
    """Reuse the container dashboard and replace only the local addresses and paths."""
    provisioning = STATE / "provisioning"
    files = [
        ("prometheus.yml", STATE / "prometheus.yml", "gateway:8080", f"{HOST}:{GATEWAY}"),
        ("provisioning/datasources/prometheus.yaml", provisioning / "datasources/prometheus.yaml",
         "http://prometheus:9090", f"http://{HOST}:9090"),
        ("provisioning/dashboards/provider.yaml", provisioning / "dashboards/provider.yaml",
         "/var/lib/grafana/dashboards", json.dumps(str(MONITORING / "dashboards"))),
    ]
    for source, target, old, new in files:
        content = (MONITORING / source).read_text()
        if content.count(old) != 1:
            raise RuntimeError(f"Unexpected monitoring template {source}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content.replace(old, new))


@contextmanager
def lock(name):
    with (STATE / name).open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def running():
    with lock("supervisor.lock") as acquired:
        return not acquired


def check_ports():
    for name, port in PORTS.items():
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((HOST, port))
            except OSError as exc:
                raise RuntimeError(f"{name} needs {HOST}:{port} ({exc}). No services changed.") from exc


def get(port, path):
    client = HTTPConnection(HOST, port, timeout=2)
    try:
        client.request("GET", path)
        with client.getresponse() as response:
            if response.status != 200:
                return {}
            return json.load(response)
    except (OSError, HTTPException, ValueError):
        return {}
    finally:
        client.close()


def ready():
    return (get(GATEWAY, "/ready").get("ready_workers") == len(WORKERS)
            and get(3000, "/api/datasources/uid/infergrid-prom/health").get("status") == "OK"
            and get(3000, "/api/dashboards/uid/infergrid").get("dashboard", {}).get("panels")
            and any(t.get("health") == "up" and t.get("labels", {}).get("job") == "infergrid"
                    for t in get(9090, "/api/v1/targets").get("data", {}).get("activeTargets", [])))


def services():
    for port in WORKERS:
        home = STATE / f"worker-{port}"
        home.mkdir(exist_ok=True)
        env = dict(HOME=str(home), OLLAMA_HOST=f"{HOST}:{port}", OLLAMA_NO_CLOUD="1",
                   OLLAMA_MODELS=os.getenv("OLLAMA_MODELS") or str(Path.home() / ".ollama/models"),
                   OLLAMA_NUM_PARALLEL="2", LLAMA_ARG_DEVICE="none", LLAMA_ARG_N_GPU_LAYERS="0")
        yield f"worker-{port}", ["ollama", "serve"], env

    yield "gateway", [sys.executable, "-u", "-m", "infergrid", "serve", "--port", str(GATEWAY),
                      "--workers", *map(str, WORKERS), "--policy", "edf", "--routing", "adaptive",
                      "--health-interval", "3", "--worker-slots", "2"], {}
    prom = install("prometheus")
    yield "prometheus", [str(prom / "prometheus"), f"--web.listen-address={HOST}:9090",
                         f"--config.file={STATE}/prometheus.yml", f"--storage.tsdb.path={STATE}/tsdb",
                         "--storage.tsdb.retention.time=24h"], {}
    grafana = install("grafana")
    yield "grafana", [str(grafana / "bin/grafana"), "server", "--homepath", str(grafana)], dict(
        GF_SERVER_HTTP_ADDR=HOST, GF_SERVER_HTTP_PORT="3000", GF_AUTH_ANONYMOUS_ENABLED="true",
        GF_AUTH_ANONYMOUS_ORG_ROLE="Viewer", GF_SECURITY_DISABLE_INITIAL_ADMIN_CREATION="true",
        GF_ANALYTICS_REPORTING_ENABLED="false", GF_ANALYTICS_CHECK_FOR_UPDATES="false",
        GF_PLUGINS_PREINSTALL_DISABLED="true", GF_PATHS_PROVISIONING=str(STATE / "provisioning"),
        GF_PATHS_DATA=str(STATE / "grafana-data"), GF_PATHS_LOGS=str(STATE / "grafana-logs"),
        GF_DASHBOARDS_DEFAULT_HOME_DASHBOARD_PATH=str(MONITORING / "dashboards/infergrid.json"))


def stop_children(children):
    for proc in reversed(children):
        if proc.poll() is None:
            proc.terminate()
    for proc in children:
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def launch(name, cmd, env):
    with (STATE / f"{name}.log").open("w") as log:
        return subprocess.Popen(cmd, cwd=ROOT, env={**os.environ, **env},
                                stdout=log, stderr=subprocess.STDOUT)


def supervise():
    with lock("supervisor.lock") as acquired:
        if not acquired:
            raise RuntimeError("Supervisor already running")
        children = {}
        stop = STATE / "stop"
        signal.signal(signal.SIGTERM, lambda *_: stop.touch())
        try:
            specs = {name: (cmd, env) for name, cmd, env in services()}
            for name, spec in specs.items():
                children[name] = launch(name, *spec)
            retry_at = {}
            while not stop.exists():
                for name, process in children.items():
                    if process.poll() is None:
                        continue
                    if not name.startswith("worker-"):
                        raise RuntimeError(f"{name} exited. See {STATE}/{name}.log")
                    # Let the gateway retire the failed worker before a fresh
                    # process reuses its address and starts with an empty cache.
                    if monotonic() >= retry_at.setdefault(name, monotonic() + 8):
                        children[name] = launch(name, *specs[name])
                        retry_at.pop(name)
                sleep(.5)
        finally:
            stop_children(list(children.values()))


def stop_stack():
    if running():
        (STATE / "stop").touch()
        for _ in range(150):
            if not running():
                break
            sleep(.2)
        else:
            raise RuntimeError("Shutdown timed out. Check the supervisor log.")
    print("InferGrid local stack stopped.")


def status():
    if not running():
        print("InferGrid local stack is stopped.")
        return False
    if not ready():
        print(f"Stack is starting or unhealthy. Check logs under {STATE}")
        return False
    print(f"Ready · 2 Ollama workers · http://{HOST}:{GATEWAY}/health")
    print(f"Playground http://{HOST}:{GATEWAY}/")
    print(f"Grafana http://{HOST}:3000/d/infergrid")
    print(f"Prometheus http://{HOST}:9090")
    return True


def start():
    if running():
        return status()
    check_ports()
    if not shutil.which("ollama"):
        raise RuntimeError("Install Ollama and pull qwen2.5:0.5b first")
    for name in RELEASES:
        install(name)
    configure()
    (STATE / "stop").unlink(missing_ok=True)
    log = STATE / "supervisor.log"
    with log.open("w") as out:
        proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "_run"], cwd=ROOT,
                                start_new_session=True, stdin=subprocess.DEVNULL, stdout=out,
                                stderr=subprocess.STDOUT)
    deadline = monotonic() + 75
    while monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Startup failed. See {log}\n{log.read_text()[-500:]}")
        if running() and ready():
            return status()
        sleep(1)
    stop_stack()
    raise RuntimeError(f"Readiness timed out. Check qwen2.5:0.5b and logs under {STATE}")


def main():
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise SystemExit("The native launcher requires Apple Silicon macOS. See docs/deployment.md for Compose.")
    STATE.mkdir(parents=True, exist_ok=True, mode=0o700)
    if sys.argv[1:] == ["_run"]:
        supervise()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start", "stop", "restart", "status"])
    action = parser.parse_args().action
    with lock("command.lock") as acquired:
        if not acquired:
            raise RuntimeError("Another stack command is in progress")
        if action == "status":
            return 0 if status() else 1
        if action in ("stop", "restart"):
            stop_stack()
        if action in ("start", "restart"):
            return 0 if start() else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
