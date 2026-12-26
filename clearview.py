#!/usr/bin/env python3
"""Launch Clear View's local dashboard and persistent, single-worker queue."""

import argparse
import ipaddress
import os
from pathlib import Path
import re
import secrets
import threading

from jobs import Queue, ENGINE, HERE
from web import httpd, auth


def private_network(value):
    net = ipaddress.IPv4Interface(value)
    if "/" not in value or not any(
        net.network.subnet_of(ipaddress.IPv4Network(block))
        for block in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
    ):
        raise argparse.ArgumentTypeError(
            "Provide a private IPv4 interface address including the subnet prefix."
        )
    return net


def main(argv=None, legacy=None, code=None):
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source-root",
        required=True,
        type=Path,
        action="append",
        help="Allowed source directory. Repeatable.",
    )
    p.add_argument(
        "--output-root",
        required=True,
        type=Path,
        action="append",
        help="Allowed destination directory. Repeatable.",
    )
    p.add_argument("--state", type=Path, default=Path.home() / ".local/state/clear-view")
    p.add_argument("--profile", choices=("flashvsr", "demo"), default="flashvsr")
    p.add_argument("--gpu", default="0", help="Physical GPU UUID or index from nvidia-smi")
    p.add_argument(
        "--lan",
        type=private_network,
        help="Also serve a trusted private subnet at this interface address/prefix.",
    )
    p.add_argument("--port", type=int, default=17860)
    args = p.parse_args(argv)
    if not 1024 <= args.port <= 65535:
        p.error("Use an unprivileged port in the range 1024..65535.")
    if not re.fullmatch(r"[0-9]+|GPU-[a-fA-F0-9-]{36}", args.gpu):
        p.error("Use the numeric GPU index or its full GPU UUID.")
    if not ENGINE.is_file() or not (HERE / "verifier/target/release/clear-view-verify").is_file():
        p.error("Build both Rust release binaries first. See README.md.")
    sources, outputs = (
        [r.expanduser().resolve() for r in roots] for roots in (args.source_root, args.output_root)
    )
    if any(not r.is_dir() or r.parent == r for r in sources + outputs):
        p.error("Provide existing directories. The filesystem root is not allowed.")
    state = args.state.expanduser().resolve()
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    if (
        state.stat().st_uid != os.getuid()
        or state.stat().st_mode & 0o077
        or any(state.is_relative_to(r) or r.is_relative_to(state) for r in sources + outputs)
    ):
        p.error("State must be private (mode 0700) and separate from media folders.")
    with httpd.LocalServer(("127.0.0.1", args.port), httpd.Dashboard) as service:
        queue = Queue(state, sources, outputs, args.profile, args.gpu, legacy)
        if code is None:
            code = state / "control-code.txt"
            if not code.exists():
                with code.open("x") as f:
                    print(secrets.token_urlsafe(24), file=f)
        httpd.access = auth.Access(queue, code)
        print(f"Clear View at http://127.0.0.1:{args.port}/ ({args.profile})", flush=True)
        if args.lan:
            print(f"Private control code file {code}", flush=True)
            threading.Thread(
                target=httpd.serve_lan, args=(args.port, args.lan), daemon=True
            ).start()
        threading.Thread(target=queue.worker, daemon=True).start()
        try:
            service.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
