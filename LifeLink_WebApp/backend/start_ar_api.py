"""Start the read-only AR API on one trusted local IPv4 interface.

For the original private V7 demo only, read its matching address/token from
the team's own package; never print the token. A rebuilt APK should use its
own matching private demo token in backend/.ar-token.local.
"""
from __future__ import annotations
import argparse
import io
import ipaddress
import os
from pathlib import Path
import re
import socket
import time
from urllib.parse import urlsplit
from zipfile import ZipFile, BadZipFile

BACKEND = Path(__file__).resolve().parent
TOKEN_PATH = BACKEND / ".ar-token.local"
SCENE_SUFFIX = "Unity_Source/Assets/Scenes/SampleScene.unity"
APK_NAME = "LifeLink_AR_V7.apk"
PRIVATE_NETWORKS = tuple(ipaddress.IPv4Network(n) for n in (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.0/8",
))


def local_ipv4(value):
    addr = ipaddress.IPv4Address(value)
    if not any(addr in network for network in PRIVATE_NETWORKS):
        raise ValueError("Use a trusted private IPv4 address or loopback, not a public address or 0.0.0.0.")
    return str(addr)


def read_package(path: Path):
    if path.is_file() and path.suffix.lower() == ".zip":
        with ZipFile(path) as package:
            scenes = [n for n in package.namelist() if n.endswith(SCENE_SUFFIX)]
            apks = [n for n in package.namelist() if n.rsplit("/", 1)[-1] == APK_NAME]
            if len(scenes) != 1 or len(apks) != 1:
                raise ValueError("Choose the original hafez_AR1.zip with the Unity scene and V7 APK.")
            scene = package.read(scenes[0]).decode("utf-8-sig").replace("\r\n", "\n")
            apk = io.BytesIO(package.read(apks[0]))
    elif path.is_dir():
        # Support the extracted hafez_AR1 folder or its parent.
        candidates = [p for p in (path, path / "hafez_AR1") if (p / SCENE_SUFFIX).is_file() and (p / APK_NAME).is_file()]
        if len(candidates) != 1:
            raise ValueError("Choose the extracted hafez_AR1 folder with Unity_Source and the V7 APK.")
        scene = (candidates[0] / SCENE_SUFFIX).read_text(encoding="utf-8-sig")
        apk = candidates[0] / APK_NAME
    else:
        raise ValueError("Original AR ZIP or extracted folder not found.")

    configs = {}
    for block in re.split(r"(?m)^--- !u!\d+ &", scene):
        def value(key):
            match = re.search(r"(?m)^\s*" + key + r":[ \t]*([^\r\n]*)$", block)
            return match.group(1).strip().strip("'\"") if match else ""
        url, room, token = value("serverUrl"), value("roomNumber"), value("apiToken")
        if url and token and room in {"204", "205"}:
            if room in configs:
                raise ValueError("Duplicate AR room configuration found.")
            configs[room] = (url.rstrip("/"), token)
    if set(configs) != {"204", "205"} or configs["204"] != configs["205"]:
        raise ValueError("Room 204 and 205 must have the same server address and authorized demo token.")
    url, token = configs["204"]
    parts = urlsplit(url)
    if parts.scheme != "http" or parts.port != 8010 or parts.path or parts.query or parts.fragment or parts.username:
        raise ValueError("Expected the original private HTTP AR V7 URL on port 8010.")
    host = local_ipv4(parts.hostname)
    if not re.fullmatch(r"[A-Za-z0-9_-]{16,128}", token):
        raise ValueError("Invalid demo token format.")
    # The README alone is not enough: verify the actual V7 binary contains
    # the same configuration, without printing or exporting the credential.
    with ZipFile(apk) as archive:
        data = archive.read("assets/bin/Data/data.unity3d")
        if url.encode() not in data or token.encode() not in data:
            raise ValueError("The V7 APK does not match its scene configuration. Rebuild it before using this token.")
    return host, token


def match_token(token, replace=False):
    if TOKEN_PATH.exists():
        current = TOKEN_PATH.read_text(encoding="utf-8-sig").strip()
        if current == token:
            return
        if not replace:
            raise ValueError("Existing local AR token differs from the V7 APK. If this is your private demo, rerun with --replace-token. Other old builds may need reconfiguration.")
    # This file belongs in the user's local backend, never in the patch zip.
    TOKEN_PATH.write_text(token + "\n", encoding="utf-8")
    print("Private local demo credential synchronized (not displayed).")


def can_bind(host, port):
    """Check the exact private interface, never a wildcard listener."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            probe.bind((host, port))
            return True
        except OSError:
            return False


def wait_for_managed_ready(host, api):
    """Wait in the launcher-owned background process, not in the WebApp."""
    last_message = None
    while True:
        if not can_bind(host, 0):
            message = f"Waiting for Windows Mobile Hotspot ({host}). WebApp can be used normally."
        elif not api.database_ready():
            message = "Waiting for LifeLink database / requests schema."
        elif not can_bind(host, 8010):
            message = f"Waiting for {host}:8010 to become free. Stop any manually launched AR API; no process will be killed automatically."
        else:
            return
        if message != last_message:
            print(message, flush=True)
            last_message = message
        time.sleep(2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package", type=Path, help="Original hafez_AR1.zip or extracted folder for the private V7 demo")
    p.add_argument("--replace-token", action="store_true", help="Explicitly replace a different local demo token with the package credential")
    p.add_argument("--host", help="Trusted local IPv4 for a rebuilt APK; default is original hotspot address")
    p.add_argument("--managed", action="store_true", help="LifeLink launcher: bootstrap missing local demo token from the project ZIP and wait for private hotspot/database without blocking the WebApp")
    args = p.parse_args()
    try:
        if args.replace_token and not args.package:
            raise ValueError("--replace-token requires --package.")
        host = local_ipv4(args.host or "192.168.137.1")
        token = None
        # First managed launch can provision the same original V7 credential
        # from the archive placed beside START_LIFELINK.bat. Once configured,
        # startup no longer needs the archive or any user input.
        if args.managed and not args.package and not TOKEN_PATH.is_file():
            if args.host:
                raise ValueError("A custom managed host requires an existing matching local AR token or an explicit package.")
            args.package = BACKEND.parent / "hafez_AR1.zip"
            if not args.package.is_file():
                raise ValueError("First AR setup: put hafez_AR1.zip next to START_LIFELINK.bat, then restart LifeLink.")
        if args.package:
            expected, token = read_package(args.package)
            if args.host and host != expected:
                raise ValueError("The existing APK is configured for a different address. Use its hotspot IP or rebuild the APK.")
            host = expected
        # Fail before updating local credentials when the interface is absent.
        if not args.managed and not can_bind(host, 0):
            raise ValueError(f"IP {host} is not assigned to this PC. Enable Windows Mobile Hotspot, check ipconfig, or rebuild the APK for your trusted LAN IP.")
        import uvicorn
        if not args.managed and not (BACKEND / "lifelink.db").is_file():
            raise ValueError("backend/lifelink.db is missing. Start the normal LifeLink WebApp first.")
        if token is not None:
            match_token(token, args.replace_token)
        if not TOKEN_PATH.is_file():
            raise ValueError("Local AR token missing. Use --package with your original V7 archive, or configure a matching private token for a rebuilt APK.")
        token = TOKEN_PATH.read_text(encoding="utf-8-sig").strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{16,128}", token):
            raise ValueError("Local AR token is empty or invalid.")
        os.environ["LIFELINK_AR_TOKEN"] = token
        import ar_api
        if args.managed:
            wait_for_managed_ready(host, ar_api)
        elif not ar_api.database_ready():
            raise ValueError("Database or requests schema unavailable. Verify the latest LifeLink WebApp is running.")
        print(f"LifeLink AR API: http://{host}:8010")
        print(f"Phone health test: http://{host}:8010/health")
        print("Reading existing backend/lifelink.db (read-only).")
        if args.managed:
            print("Managed by START_LIFELINK.bat / STOP_LIFELINK.bat.")
        else:
            print("Ctrl+C stops only AR.")
        uvicorn.run(ar_api.app, host=host, port=8010, log_level="info")
    except (ValueError, OSError, ImportError, KeyError, BadZipFile) as exc:
        print(f"AR startup failed: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
