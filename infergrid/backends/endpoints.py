"""Worker identities come only from operator configuration or service discovery."""

import re


class Unavailable(RuntimeError):
    """Worker could not accept a request. The gateway can try another endpoint."""


def endpoint(value):
    """Preserve integer identities for local workers and canonicalize DNS names."""
    text = str(value).lower()
    host, sep, port = text.rpartition(":")
    if sep and (len(host) > 253 or any(not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", part)
                                      for part in host.split("."))):
        raise ValueError("Expected worker DNS name or IPv4 address")
    if not re.fullmatch(r"[0-9]{1,5}", port) or not 1 <= int(port) <= 65535:
        raise ValueError("Expected port 1 through 65535")
    if host in ("", "localhost", "127.0.0.1"):
        return int(port)
    return f"{host}:{int(port)}"


def address(worker):
    worker = endpoint(worker)
    if isinstance(worker, int):
        return "127.0.0.1", worker
    host, number = worker.split(":")
    return host, int(number)
