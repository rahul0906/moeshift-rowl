#!/usr/bin/env python3
"""Start MoEShift with a transient config containing locally available GGUFs."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile


def config_path(explicit):
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_file():
            raise ValueError(f"Configuration file does not exist: {path}")
        return path.absolute(), True
    local = Path.cwd() / "moeshift.json"
    if local.is_file():
        return local.absolute(), False
    xdg = os.environ.get("XDG_CONFIG_HOME")
    home = Path.home()
    path = Path(xdg).expanduser() / "moeshift/config.json" if xdg else home / ".config/moeshift/config.json"
    return (path.absolute(), False) if path.is_file() else (None, False)


def model_roots(models_dirs, defaults=True):
    roots = []
    if defaults:
        roots.extend([Path.home() / ".moeshift/models", Path(__file__).resolve().parents[1] / "models"])
        hf_cache = os.environ.get("HF_HUB_CACHE")
        if not hf_cache:
            hf_home = os.environ.get("HF_HOME")
            hf_cache = str(Path(hf_home).expanduser() / "hub") if hf_home else str(
                Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")).expanduser() / "huggingface/hub")
        roots.append(Path(hf_cache).expanduser())
    roots.extend(Path(p).expanduser() for p in models_dirs)
    return roots


def is_nonfirst_shard(path):
    match = re.search(r"-(\d+)-of-(\d+)\.gguf$", path.name, re.IGNORECASE)
    return bool(match and int(match.group(1)) != 1)


def obvious_sidecar(path):
    name = path.stem.lower()
    return name.startswith("ggml-vocab-") or any(
        term in name for term in ("mmproj", "projection", "draft", "drafter", "mtp"))


def gguf_path(value, base):
    path = Path(value).expanduser()
    return path if path.is_absolute() else base / path


def alias_for(path, used):
    raw = re.sub(r"[^a-zA-Z0-9]+", "-", path.stem).strip("-").lower() or "model"
    alias = raw
    number = 2
    while alias in used:
        alias = f"{raw}-{number}"
        number += 1
    used.add(alias)
    return alias


def discover(roots):
    found, seen = [], set()
    for root in roots:
        if not root.is_dir():
            continue
        try:
            candidates = root.rglob("*.[gG][gG][uU][fF]")
            for path in candidates:
                if is_nonfirst_shard(path) or obvious_sidecar(path) or not path.is_file():
                    continue
                identity = str(path.resolve())
                if identity in seen:
                    continue
                seen.add(identity)
                # Keep the symlink spelling: split GGUF readers derive sibling shard paths from it.
                found.append(path.absolute())
        except OSError as exc:
            print(f"moeshift-launch: cannot scan {root}: {exc}", file=sys.stderr)
    return sorted(found, key=lambda p: (p.name.lower(), str(p).lower()))


def parse_args():
    parser = argparse.ArgumentParser(prog="start_moeshift.sh",
        description="Start MoEShift with local GGUF models. Models remain on disk; nothing is downloaded.")
    parser.add_argument("--config", help="Use this MoEShift JSON configuration")
    parser.add_argument("--binary", help="MoEShift executable (defaults to repo build or PATH install)")
    parser.add_argument("--model", action="append", default=[], metavar="GGUF",
                        help="Add a local GGUF; repeat to add more models")
    parser.add_argument("--models-dir", action="append", default=[], metavar="DIR",
                        help="Scan a local directory for GGUFs; repeat to scan more directories")
    parser.add_argument("--port", type=int, help="Override the server port")
    parser.add_argument("--ctx-size", type=int, help="Override context size for every model")
    parser.add_argument("--list-models", action="store_true", help="List local models and exit")
    return parser.parse_args()


def find_binary(value):
    if value:
        binary = Path(value).expanduser().absolute()
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise ValueError(f"MoEShift executable is missing or not executable: {binary}")
        return binary
    repo_binary = Path(__file__).resolve().parents[1] / "build/bin/moeshift"
    if repo_binary.is_file() and os.access(repo_binary, os.X_OK):
        return repo_binary
    found = shutil.which("moeshift")
    if found:
        return Path(found).absolute()
    raise ValueError("Cannot find MoEShift. Build it at build/bin/moeshift, install it on PATH, or pass --binary.")


def load_config(path):
    if path is None:
        return {"host": "127.0.0.1", "port": 8080, "models": {}}, Path.cwd()
    try:
        config = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read configuration {path}: {exc}") from exc
    if not isinstance(config, dict) or not isinstance(config.get("models", {}), dict):
        raise ValueError(f"Configuration must contain a models object: {path}")
    config.setdefault("host", "127.0.0.1")
    config.setdefault("port", 8080)
    config.setdefault("models", {})
    return config, path.parent


def prepare_config(config, base, explicit, args):
    models = config["models"]
    kept = {}
    identities = {}
    for name, profile in models.items():
        try:
            model_args = profile["args"]
            model_file = gguf_path(model_args["model"], base)
            experts = model_args.get("moe-experts")
            missing = not model_file.is_file()
            if experts:
                expert_path = gguf_path(experts, base)
                manifest = expert_path / "manifest.json" if expert_path.is_dir() else expert_path
                missing = missing or not manifest.is_file()
            if missing and not explicit:
                print(f"moeshift-launch: skipping incomplete configured profile {name}", file=sys.stderr)
                continue
            if missing:
                raise ValueError(f"Configured profile {name} has a missing GGUF or expert manifest: {model_file}")
            model_args["model"] = str(model_file.absolute())
            if experts:
                model_args["moe-experts"] = str(expert_path.absolute())
            alias = model_args.get("alias", name)
            if alias != name:
                raise ValueError(f"Configured profile alias must match its model key: {name}")
            identity = str(model_file.resolve())
            identities[identity] = name
            kept[name] = profile
        except (KeyError, TypeError) as exc:
            if explicit:
                raise ValueError(f"Invalid configured profile {name}: missing args.model") from exc
            print(f"moeshift-launch: skipping invalid configured profile {name}", file=sys.stderr)
    config["models"] = kept

    selected = []
    for value in args.model:
        path = Path(value).expanduser()
        if not path.is_file():
            raise ValueError(f"GGUF file does not exist: {path}")
        if path.suffix.lower() != ".gguf":
            raise ValueError(f"Expected a .gguf model file: {path}")
        if is_nonfirst_shard(path):
            raise ValueError(f"Use the first shard of this split model (the filename containing 00001-of-): {path}")
        if obvious_sidecar(path):
            raise ValueError(f"This appears to be a projection or draft sidecar, not a standalone model: {path}")
        selected.append(path.absolute())
    has_explicit_sources = bool(args.model or args.models_dir)
    discovered = discover(model_roots(args.models_dir, defaults=not has_explicit_sources))
    candidates = selected + discovered
    used_aliases = set(config["models"])
    for path in candidates:
        identity = str(path.resolve())
        if identity in identities:
            continue
        name = alias_for(path, used_aliases)
        config["models"][name] = {"args": {"model": str(path.absolute()), "alias": name}}
        identities[identity] = name
    if args.port is not None:
        if args.port < 1 or args.port > 65535:
            raise ValueError("--port must be in 1..65535")
        config["port"] = args.port
    if args.ctx_size is not None:
        if args.ctx_size < 1:
            raise ValueError("--ctx-size must be positive")
        if args.ctx_size > 2147483647:
            raise ValueError("--ctx-size exceeds the supported integer range")
        for profile in config["models"].values():
            profile.setdefault("args", {})["ctx-size"] = args.ctx_size
    return config


def main():
    args = parse_args()
    try:
        binary = find_binary(args.binary) if not args.list_models else None
        selected_config, explicit = config_path(args.config)
        config, base = load_config(selected_config)
        if "binary" in config:
            configured_binary = gguf_path(config["binary"], base)
            config["binary"] = str(configured_binary.absolute())
        config = prepare_config(config, base, explicit, args)
        if args.list_models:
            for name, profile in config["models"].items():
                print(f"{name}\t{profile['args']['model']}")
            return 0
        if not config["models"]:
            raise ValueError("No local GGUF models found. Use --model FILE or --models-dir DIR.")
        with tempfile.TemporaryDirectory(prefix="moeshift-launch-") as temp:
            temp_config = Path(temp) / "config.json"
            temp_config.write_text(json.dumps(config, indent=2) + "\n")
            process = subprocess.Popen([str(binary), "--config", str(temp_config)])
            previous = {}

            def forward_signal(signum, _frame):
                if process.poll() is None:
                    process.send_signal(signum)

            for signum in (signal.SIGINT, signal.SIGTERM):
                previous[signum] = signal.signal(signum, forward_signal)
            try:
                status = process.wait()
                return 128 + -status if status < 0 else status
            finally:
                for signum, handler in previous.items():
                    signal.signal(signum, handler)
    except (OSError, ValueError) as exc:
        print(f"moeshift-launch: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
