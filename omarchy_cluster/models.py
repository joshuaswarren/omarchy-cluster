"""Local Hugging Face model inventory and download.

Harbor-parity gap (issue 45): the cluster could only read an already
populated HF cache. This module lists what is loadable and pulls a repo
into the same cache layout planner.find_model_path already resolves, so
`models pull` feeds straight into `serve --model <repo>`.
"""
from __future__ import annotations

import json
import os
import re

# Hugging Face's rule for a repo id: "org/name", each part starting and ending with a word character,
# dots and single dashes inside, at most 96 characters, no ".." and no ".git" ending.
_PART = r"\w(?:[\w.-]*\w)?"
_REPO_ID = re.compile(_PART + "/" + _PART)


def valid_repo(repo):
    return (isinstance(repo, str) and len(repo) <= 96 and _REPO_ID.fullmatch(repo) is not None
            and "--" not in repo and ".." not in repo and not repo.endswith(".git"))


class ModelsError(RuntimeError):
    """A models operation failed for a reason the caller can say in words (library code never exits the process)."""


def cache_dir() -> str:
    """The Hugging Face hub cache, where huggingface_hub itself puts it: HF_HUB_CACHE, else $HF_HOME/hub, else the default."""
    explicit = os.environ.get("HF_HUB_CACHE")
    home = os.environ.get("HF_HOME") or "~/.cache/huggingface"
    return os.path.expanduser(explicit or os.path.join(home, "hub"))


def pick_snapshot(repo_dir):
    """The snapshot serve should load for one cached repo directory: what refs/main names (and nothing else when
    that ref exists, so an updated repo never falls back to old weights), else the newest complete snapshot by
    modification time. None when there is none."""
    snaps = os.path.join(repo_dir, "snapshots")
    main_ref = os.path.join(repo_dir, "refs", "main")
    if os.path.isfile(main_ref):
        with open(main_ref) as f:
            snap = os.path.join(snaps, f.read().strip())
        return snap if snapshot_complete(snap) else None
    try:
        names = os.listdir(snaps)
    except (FileNotFoundError, NotADirectoryError):
        return None
    complete = [os.path.join(snaps, n) for n in names if snapshot_complete(os.path.join(snaps, n))]
    return max(complete, key=lambda p: (os.path.getmtime(p), p)) if complete else None


def _repo_from_dir(name):
    if not name.startswith("models--"):
        return None
    org, sep, repo = name[len("models--"):].partition("--")
    return "{}/{}".format(org, repo) if sep and valid_repo("{}/{}".format(org, repo)) else None


def _snapshot_info(snap):
    """Largest-file summary of one snapshot: what serve would actually load."""
    total = 0
    weight_files = 0
    for root, _, files in os.walk(snap):
        for f in files:
            p = os.path.join(root, f)
            try:
                total += os.path.getsize(p)
            except OSError:
                pass
            if f.endswith(WEIGHT_SUFFIXES):
                weight_files += 1
    return total, weight_files


WEIGHT_SUFFIXES = (".safetensors", ".gguf", ".npz", ".bin")


_SHARD = re.compile(r"^(?P<stem>.+)-(?P<i>\d{5})-of-(?P<n>\d{5})(?P<ext>\.[A-Za-z0-9]+)$")


def _unindexed_weights_complete(snap):
    """No index file: at least one weight file, and every file that names itself `-0000i-of-0000n` has all n
    of its set (the name already says how many shards the checkpoint has)."""
    present = {f for f in os.listdir(snap) if f.endswith(WEIGHT_SUFFIXES) and os.path.isfile(os.path.join(snap, f))}
    for f in present:
        m = _SHARD.match(f)
        if m and any("%s-%05d-of-%s%s" % (m["stem"], i, m["n"], m["ext"]) not in present
                     for i in range(1, int(m["n"]) + 1)):
            return False
    return bool(present)


def snapshot_complete(snap):
    """True when serve could load this snapshot: config.json plus weights. With a safetensors index, every
    shard it names must be a weight file and be there; without one, see _unindexed_weights_complete. An
    interrupted pull can leave the config, the index, or some shards. Malformed index data counts as not
    complete."""
    if not os.path.isfile(os.path.join(snap, "config.json")):
        return False
    index = os.path.join(snap, "model.safetensors.index.json")
    if not os.path.isfile(index):
        return _unindexed_weights_complete(snap)
    try:
        with open(index) as f:
            weight_map = json.load(f)["weight_map"]
    except (OSError, ValueError, KeyError, TypeError):
        return False
    if not isinstance(weight_map, dict) or not weight_map:
        return False
    shards = list(weight_map.values())
    if not all(isinstance(shard, str) and shard.endswith(WEIGHT_SUFFIXES) and os.path.basename(shard) == shard
               for shard in shards):
        return False
    return all(os.path.isfile(os.path.join(snap, shard)) for shard in shards)


def list_local():
    """Every cached repo with a complete snapshot (see snapshot_complete): [{repo, path, bytes, weights}]."""
    out = []
    base = cache_dir()
    try:
        entries = sorted(os.listdir(base))
    except (FileNotFoundError, NotADirectoryError):
        return out
    for name in entries:
        repo = _repo_from_dir(name)
        if repo is None:
            continue
        snap = pick_snapshot(os.path.join(base, name))
        if snap is None:
            continue
        total, weights = _snapshot_info(snap)
        out.append({"repo": repo, "path": snap, "bytes": total, "weights": weights})
    return out


def cache_key(ref):
    """What a node's cache inventory calls this model reference: the repo id as is, `repo@revision` for a path into
    a cache snapshot (.../models--org--name/snapshots/<rev>; read from the text, so a path that exists only on another
    machine still resolves), and any other string, such as a plain model directory, as is."""
    parts = str(ref).split("/")
    for i, part in enumerate(parts):
        repo = _repo_from_dir(part)
        if repo and len(parts) > i + 2 and parts[i + 1] == "snapshots" and parts[i + 2]:
            return "%s@%s" % (repo, parts[i + 2])
    return ref


def _weight_bytes(snap):
    return sum(os.path.getsize(os.path.join(snap, f)) for f in os.listdir(snap) if f.endswith(".safetensors"))


def cached_weight_bytes():
    """{key: bytes of .safetensors files} of what this node holds complete, so the planner need not charge it as a
    download: `repo` for the snapshot serve loads (pick_snapshot) and `repo@revision` for every complete snapshot."""
    out = {}
    base = cache_dir()
    try:
        entries = sorted(os.listdir(base))
    except (FileNotFoundError, NotADirectoryError):
        return out
    for name in entries:
        repo = _repo_from_dir(name)
        if repo is None:
            continue
        served = pick_snapshot(os.path.join(base, name))
        if served:
            out[repo] = _weight_bytes(served)
        snaps = os.path.join(base, name, "snapshots")
        for rev in sorted(os.listdir(snaps)) if os.path.isdir(snaps) else ():
            if snapshot_complete(os.path.join(snaps, rev)):
                out["%s@%s" % (repo, rev)] = _weight_bytes(os.path.join(snaps, rev))
    return out


def _downloader():
    import huggingface_hub
    return huggingface_hub.snapshot_download


def pull(repo, progress=None):
    """Download a HF repo into the cache; returns the snapshot path.

    huggingface_hub is imported lazily: nodes that only serve (never
    download) do not pay the dependency, and the error names the fix.
    """
    try:
        download = _downloader()
    except ImportError as e:
        raise ModelsError("models pull needs huggingface_hub (pip install huggingface_hub): {}".format(e))
    path = download(repo_id=repo)
    if progress is not None:
        total, weights = _snapshot_info(path)
        progress({"repo": repo, "path": path, "bytes": total, "weights": weights})
    return path


def snapshot_path(repo, revision=None):
    """The snapshot directory serve should load for this repo (refs/main, or the named
    revision), complete per snapshot_complete; None when absent or incomplete."""
    dirname = _dir_from_repo(repo)
    if dirname is None:
        return None
    repo_dir = os.path.join(cache_dir(), dirname)
    if revision is not None:
        snap = os.path.join(repo_dir, "snapshots", revision)
        return snap if snapshot_complete(snap) else None
    return pick_snapshot(repo_dir)


def delete(repo, revision=None):
    """Remove one cached repo (or one revision of it) from the local HF cache. Refuses with
    ModelsError when the repo is not in the cache or the revision does not exist; refuses a
    repo id that does not map to a cache directory name. Returns the removed snapshot path."""
    import shutil

    dirname = _dir_from_repo(repo)
    if dirname is None:
        raise ModelsError("models delete: %r is not a cacheable repo id" % repo)
    repo_dir = os.path.join(cache_dir(), dirname)
    if not os.path.isdir(repo_dir):
        raise ModelsError("models delete: %s is not in the cache" % repo)
    snaps = os.path.join(repo_dir, "snapshots")
    if revision is not None:
        target = None
        ref_file = None
        if re.fullmatch(r"[0-9a-f]{40}", revision):
            hex_dir = os.path.join(snaps, revision)
            if not os.path.isdir(hex_dir):
                raise ModelsError("models delete: revision %s of %s is not in the cache" % (revision, repo))
            target = hex_dir
        elif revision not in (".", "..") and "/" not in revision and chr(92) not in revision:
            ref_file = os.path.join(repo_dir, "refs", revision)
            if os.path.isfile(ref_file):
                with open(ref_file) as f:
                    sha = f.read().strip()
                if re.fullmatch(r"[0-9a-f]{40}", sha):
                    target = os.path.join(snaps, sha)
        if target is None:
            raise ModelsError("models delete: revision %s of %s is not in the cache" % (revision, repo))
        if not os.path.realpath(target).startswith(os.path.realpath(snaps) + os.sep):
            raise ModelsError("models delete: revision %r escapes the snapshots directory" % revision)
        shutil.rmtree(target)
        if ref_file is not None and os.path.isfile(ref_file):
            os.remove(ref_file)   # a ref-name deletion cleans its ref, not just the snapshot
        _prune_empty(repo_dir)
        return target
    shutil.rmtree(repo_dir)
    return repo_dir


def _dir_from_repo(repo):
    """The cache directory name huggingface_hub writes for this repo id: models--ORG--NAME
    (the exact inverse of _repo_from_dir's parse). None when the id is not org/name."""
    parts = repo.split("/")
    if len(parts) != 2 or not all(parts):
        return None
    return "models--%s--%s" % (parts[0], parts[1])


def _prune_empty(repo_dir):
    """Remove snapshots/, refs/, blobs/ and the repo dir itself when nothing is left, so a
    fully-deleted repo does not linger as an empty shell in list_local's scan."""
    for sub in ("snapshots", "refs", "blobs"):
        path = os.path.join(repo_dir, sub)
        if os.path.isdir(path) and not os.listdir(path):
            os.rmdir(path)
    if os.path.isdir(repo_dir) and not os.listdir(repo_dir):
        os.rmdir(repo_dir)
