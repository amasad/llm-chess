"""
artifact_gc -- reclaiming the disk a finished campaign leaves behind
====================================================================

Every fixed-budget A/B campaign builds its own data: a terse pool, a CoT
slice, one full per-arm training corpus per arm, sometimes shards of each --
all under ``chess-trainer/artifacts/``. A three-arm 160k-row campaign is a
couple of hundred MB; the closed campaigns behind us add up to the better part
of a gigabyte, sitting on the same disk the live training caches need.

None of it is evidence. A campaign's evidence is its results JSON, its verdict
markdown, its run-status docs and the checkpoints it registered -- all small,
all git-tracked. The corpora are pure derivations: rebuilt from the same
registered slices with the same seeds, and (for the ones a campaign mirrored)
re-pulled from object storage with no rebuild at all.

THE RULE
--------
**A campaign may delete its reproducible intermediates once its verdict is
persisted.**

*Verdict persisted* means a ``<ns>_results.json`` or ``<NS>_VERDICT.md`` exists
under ``chess-trainer/docs/research/`` (or ``chess-trainer/artifacts/``). That
is also how this module discovers campaigns -- nothing here is hardcoded -- so
a campaign enters the sweep the moment it writes its verdict, and never before.

*Reproducible intermediates* of a campaign namespace ``<ns>`` are the files
under ``artifacts/`` and ``artifacts/cache/`` whose name starts with ``<ns>_``
and which are one of:

* ``*.jsonl``                            -- corpora, pools, sources, slices
* ``*.jsonl.shard<N>`` / ``*.shard<N>``  -- corpus shards
* ``*.meta.json``                        -- row-count sidecar of one of those
* ``*.tokcache*.pkl`` / ``*.tokenize.lock`` -- tokenizer cache beside a corpus
* ``cache/<ns>_*/``                      -- per-campaign scratch chunk dirs

Everything else is out of reach by construction: this is a *safelist*, so
``<ns>_results.json``, ``<ns>_campaign.json``, ``<ns>_corpus_report.json``,
``<ns>_shards.json``, ``<ns>_*_sft_status.json``, any ``.md``, and the whole of
``artifacts/runs/``, ``artifacts/syzygy/``, ``artifacts/provider_parity*/`` and
``artifacts/fireworks_exports/`` are never even considered.

Three further guards keep a file that *matches* the safelist:

1. **A ``datasets.json`` pointer names it.** If the filename stem is a dataset
   registry key, that file is the local cache another run adopts by name --
   it is left alone regardless of any verdict. (Per-arm corpora are keyed
   ``<stem>_s<rows>``, not ``<stem>``, so they are *not* caught by this: they
   are collected, and re-pulled by key if a re-run ever wants them back.)
2. **The campaign is still live.** An armed launcher (``artifacts/.arm-<ns>``),
   a campaign doc that still says ``in_progress``, or a run-status doc under
   ``artifacts/runs/`` that is neither ``done`` nor ``failed`` protects every
   file of that namespace. A re-run of an already-verdicted campaign is exactly
   the case where its corpora are live again.
3. **It was touched recently.** ``--min-age-hours`` (default 24) skips anything
   younger, so a sweep can never race a build that has just started.

Never deletes anything from object storage: the mirrored copy is what makes
this safe, so removing it would defeat the point.

Use
---
::

    # what would be reclaimed, grouped by campaign (dry run)
    PYTHONPATH=chess-trainer python -m chess_trainer.artifact_gc

    # actually delete
    PYTHONPATH=chess-trainer python -m chess_trainer.artifact_gc --apply

    # one campaign, no age guard (what a campaign runs on itself)
    PYTHONPATH=chess-trainer python -m chess_trainer.artifact_gc \
        --campaign commrep --min-age-hours 0 --apply

A campaign whose corpora do not start with its verdict name needs one line in
``ALIASES`` below (or a ``--prefix``), or the sweep cannot see its files.

A campaign that has just persisted its verdict cleans up after itself in one
line, right after it writes its results JSON::

    from chess_trainer import artifact_gc
    artifact_gc.release_campaign("commrep", protect=[CORPUS_STILL_IN_USE])
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import time
from dataclasses import dataclass, field

from chess_trainer import dataset_registry
from chess_trainer.config import CONFIG
from chess_trainer.pointer_file import read_json_lenient

# Where campaigns write their intermediates, and where their verdicts land.
ART = CONFIG.data_dir
RESEARCH = os.environ.get("RESEARCH_DIR", os.path.join("chess-trainer", "docs", "research"))

# Sub-directories of ``artifacts/`` we never walk. ``cache/`` is walked (it
# holds per-campaign scratch chunk dirs); everything here is evidence, weights,
# or a tablebase that no campaign owns.
PROTECTED_DIRS = ("runs", "syzygy", "provider_parity", "provider_parity_bench",
                  "fireworks_exports")

# A run-status doc in any other state means the campaign may still touch its
# corpora (a rebooted campaign resumes from exactly such a doc).
_FINISHED_STATES = ("done", "failed")

# Most campaigns name their files after their verdict (``commrep_results.json``
# <-> ``commrep_*_dataset.jsonl``), which is all this module needs. A few chose
# a different prefix for their corpora, arms or lanes -- list those here, or
# their intermediates are invisible to the sweep AND their live run docs will
# not protect them. One line per campaign; the key is the verdict namespace.
ALIASES: dict[str, tuple[str, ...]] = {
    "blunder_curriculum": ("blunder_sft",),
    "mistake_scale":      ("mscale",),
    "perception":         ("percctl", "percprc"),   # lane/checkpoint prefixes
    "phase_router":       ("phasespec",),
}

# Filename shapes that are reproducible intermediates. Order matters: the
# sidecar patterns must be tried before the bare-corpus pattern.
_TOKCACHE_RE = re.compile(r"^(?P<body>.+?)\.tokcache(?:-[0-9a-f]+)?\.pkl(?:\.tmp)?$")
_TOKLOCK_RE = re.compile(r"^(?P<body>.+?)\.tokenize\.lock$")
_META_RE = re.compile(r"^(?P<stem>.+?)\.meta\.json$")
_CORPUS_RE = re.compile(r"^(?P<stem>.+?)\.jsonl(?:\.shard\d+)?$")
_SHARD_RE = re.compile(r"^(?P<stem>.+?)\.shard\d+$")


# --------------------------------------------------------------------------- #
# Discovery: which campaigns have a persisted verdict, and what is theirs
# --------------------------------------------------------------------------- #
def verdicted_campaigns(research_dir: str | None = None,
                        art_dir: str | None = None) -> dict[str, list[str]]:
    """Map campaign namespace -> the verdict artifacts that persist it.

    A namespace is derived from the evidence filename itself (``commrep`` from
    ``commrep_results.json`` / ``COMMREP_VERDICT.md``), so no campaign has to
    register anything here to be swept.
    """
    found: dict[str, list[str]] = {}
    for d in (research_dir or RESEARCH, art_dir or ART):
        try:
            names = os.listdir(d)
        except OSError:
            continue
        for name in sorted(names):
            ns = None
            if name.endswith("_results.json"):
                ns = name[: -len("_results.json")]
            elif name.upper().endswith("_VERDICT.MD"):
                ns = name[: -len("_VERDICT.md")]
            if not ns:
                continue
            ns = ns.lower()
            if ns:
                found.setdefault(ns, []).append(os.path.join(d, name))
    return found


def _prefix_owners(art_dir: str, verdicted: dict[str, list[str]],
                   extra: dict[str, tuple[str, ...]] | None = None) -> dict[str, str]:
    """Map every campaign prefix we can see to the campaign that owns it.

    Prefixes come from three places: the verdict filenames themselves, the
    ``ALIASES`` table, and campaign-level docs of campaigns that have NOT
    reported yet. That last group matters because attribution picks the LONGEST
    prefix -- knowing ``mix_frontier2`` exists is what stops its corpus being
    attributed to a closed ``mix_frontier``. Per-arm status docs
    (``<ns>_<arm>_sft_status.json``) are deliberately not a source: their prefix
    is an arm, not a campaign, and treating it as one would hide every per-arm
    corpus from the sweep.
    """
    owners = {ns: ns for ns in verdicted}
    for ns, prefixes in (extra if extra is not None else ALIASES).items():
        for prefix in prefixes:
            owners.setdefault(prefix.lower(), ns.lower())
    try:
        names = os.listdir(art_dir)
    except OSError:
        return owners
    for name in names:
        for suffix in ("_campaign.json", "_corpus_report.json", "_shards.json"):
            if name.endswith(suffix):
                prefix = name[: -len(suffix)].lower()
                owners.setdefault(prefix, prefix)
    return owners


def _namespace_of(stem: str, known) -> str | None:
    """The longest known prefix that owns ``stem`` (``<ns>`` or ``<ns>_*``)."""
    best = None
    for ns in known:
        if stem == ns or stem.startswith(ns + "_"):
            if best is None or len(ns) > len(best):
                best = ns
    return best


def _classify(name: str) -> tuple[str, str] | None:
    """``(stem, kind)`` for a reproducible intermediate, else ``None``.

    ``stem`` is the dataset identity (no ``.jsonl``/``.shardN``/sidecar
    suffix) -- the same string a dataset registry key would use.
    """
    for regex, kind in ((_TOKCACHE_RE, "tokens"), (_TOKLOCK_RE, "lock")):
        m = regex.match(name)
        if m:
            inner = _classify(m.group("body"))
            return (inner[0], kind) if inner else None
    m = _META_RE.match(name)
    if m:
        stem = m.group("stem")
        return (stem[: -len(".jsonl")] if stem.endswith(".jsonl") else stem), "meta"
    m = _CORPUS_RE.match(name)
    if m:
        return m.group("stem"), ("shard" if ".shard" in name else "corpus")
    m = _SHARD_RE.match(name)
    if m:
        return m.group("stem"), "shard"
    return None


# --------------------------------------------------------------------------- #
# Liveness: a verdict is not a promise that nobody is using the files
# --------------------------------------------------------------------------- #
def live_namespaces(art_dir: str | None = None) -> dict[str, str]:
    """Namespaces whose files must not be touched, mapped to the reason why."""
    art = art_dir or ART
    live: dict[str, str] = {}

    def _mark(ns: str, why: str) -> None:
        live.setdefault(ns.lower(), why)

    try:
        names = os.listdir(art)
    except OSError:
        names = []
    for name in names:
        # An armed launcher means a run is queued or resuming. Arm files spell
        # the namespace with dashes (`.arm-mix-deep` <- `mix_deep`).
        if name.startswith(".arm-"):
            _mark(name[len(".arm-"):].replace("-", "_"), f"armed launcher {name}")
        elif name.endswith("_campaign.json"):
            doc = _read_json(os.path.join(art, name))
            if str(doc.get("state", "")).lower() == "in_progress":
                _mark(name[: -len("_campaign.json")], f"{name} says in_progress")

    runs = os.path.join(art, "runs")
    try:
        run_docs = os.listdir(runs)
    except OSError:
        run_docs = []
    for name in run_docs:
        if not name.endswith(".json") or name.endswith(".bench.json"):
            continue
        doc = _read_json(os.path.join(runs, name))
        state = str(doc.get("state", "")).lower()
        if state and state not in _FINISHED_STATES:
            _mark(name[: -len(".json")].replace("-", "_"),
                  f"run {doc.get('run', name)} is {state}")
    return live


def _live_reason(prefixes, live: dict[str, str]) -> str | None:
    """Why a campaign counts as live, if any liveness signal is related to it.

    Matching is by namespace segment in BOTH directions, against every prefix
    the campaign owns: a run doc is named after a lane (``cotdose_cot08_sft``
    belongs to ``cotdose``) while an arm file may name the campaign more
    loosely than its corpora do. Over-matching only ever spares files, which is
    the right way to be wrong here.
    """
    for tag, why in sorted(live.items()):
        for ns in prefixes:
            if tag == ns or tag.startswith(ns + "_") or ns.startswith(tag + "_"):
                return why
    return None


def _read_json(path: str) -> dict:
    try:
        doc = read_json_lenient(path)
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


# --------------------------------------------------------------------------- #
# The plan
# --------------------------------------------------------------------------- #
@dataclass
class Item:
    """One intermediate the sweep looked at."""

    path: str
    campaign: str
    stem: str
    kind: str          # corpus | shard | meta | tokens | lock | scratch-dir
    bytes: int
    mirrored: bool     # object storage holds a copy keyed off this stem
    keep: str | None = None   # reason it was spared, or None to collect

    @property
    def collectable(self) -> bool:
        return self.keep is None


@dataclass
class Plan:
    """What a sweep found, and (after ``apply``) what it removed."""

    items: list[Item] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    applied: bool = False

    @property
    def collect(self) -> list[Item]:
        return [i for i in self.items if i.collectable]

    @property
    def kept(self) -> list[Item]:
        return [i for i in self.items if not i.collectable]

    @property
    def reclaimable_bytes(self) -> int:
        return sum(i.bytes for i in self.collect)

    @property
    def reclaimed_bytes(self) -> int:
        by_path = {i.path: i.bytes for i in self.items}
        return sum(by_path.get(p, 0) for p in self.removed)

    def campaigns(self) -> list[str]:
        return sorted({i.campaign for i in self.items})


def plan(campaigns: list[str] | None = None, *, min_age_hours: float = 24.0,
         protect: list[str] | None = None, prefixes: list[str] | None = None,
         art_dir: str | None = None, research_dir: str | None = None,
         now: float | None = None) -> Plan:
    """Work out what a sweep would collect, without touching anything."""
    art = art_dir or ART
    now = time.time() if now is None else now
    cutoff = now - max(0.0, min_age_hours) * 3600.0
    protected_paths = {os.path.abspath(p) for p in (protect or [])}

    verdicts = verdicted_campaigns(research_dir, art)
    wanted = {c.lower() for c in campaigns} if campaigns else None
    if wanted:
        missing = sorted(wanted - set(verdicts))
        if missing:
            raise SystemExit(
                "No persisted verdict for: " + ", ".join(missing) + ". A campaign "
                "keeps its intermediates until its results JSON / verdict doc exists.")

    extra = dict(ALIASES)
    if prefixes:
        if not wanted or len(wanted) != 1:
            raise SystemExit("--prefix/prefixes only makes sense for one campaign.")
        only = next(iter(wanted))
        extra[only] = tuple(extra.get(only, ())) + tuple(p.lower() for p in prefixes)
    owners = _prefix_owners(art, verdicts, extra)
    owned: dict[str, list[str]] = {}
    for prefix, ns in owners.items():
        owned.setdefault(ns, []).append(prefix)
    live = live_namespaces(art)
    keys, mirrored_keys = _registry_keys()

    out = Plan()
    for path, name, is_dir in _walk(art):
        entry = _classify_scratch_dir(name, owners) if is_dir else _classify(name)
        if not entry:
            continue
        stem, kind = entry
        prefix = _namespace_of(stem, owners)
        if prefix is None:
            continue
        ns = owners[prefix]
        if ns not in verdicts or (wanted and ns not in wanted):
            continue

        item = Item(path=path, campaign=ns, stem=stem, kind=kind,
                    bytes=_size_of(path), mirrored=_is_mirrored(stem, mirrored_keys))
        if os.path.abspath(path) in protected_paths:
            item.keep = "explicitly protected by the caller"
        elif stem in keys:
            item.keep = "named by a datasets.json pointer (local cache other runs adopt)"
        elif (why := _live_reason(owned.get(ns, [ns]), live)) is not None:
            item.keep = f"campaign still live ({why})"
        elif _mtime(path) > cutoff:
            item.keep = f"modified {(now - _mtime(path)) / 3600:.1f}h ago (< min-age)"
        out.items.append(item)

    out.items.sort(key=lambda i: (i.campaign, -i.bytes, i.path))
    return out


def sweep(campaigns: list[str] | None = None, *, apply: bool = False,
          min_age_hours: float = 24.0, protect: list[str] | None = None,
          prefixes: list[str] | None = None, art_dir: str | None = None,
          research_dir: str | None = None, now: float | None = None) -> Plan:
    """Plan the cleanup and, with ``apply=True``, carry it out."""
    result = plan(campaigns, min_age_hours=min_age_hours, protect=protect,
                  prefixes=prefixes, art_dir=art_dir, research_dir=research_dir,
                  now=now)
    if not apply:
        return result
    result.applied = True
    for item in result.collect:
        try:
            if os.path.isdir(item.path):
                shutil.rmtree(item.path)
            else:
                os.remove(item.path)
        except OSError as e:
            result.errors.append(f"{item.path}: {type(e).__name__}: {e}")
            continue
        result.removed.append(item.path)
    return result


def release_campaign(namespace: str, *, apply: bool = True,
                     protect: list[str] | None = None,
                     prefixes: list[str] | None = None,
                     art_dir: str | None = None,
                     research_dir: str | None = None) -> Plan:
    """Free one campaign's intermediates, for the campaign itself to call.

    Run this straight after the verdict is persisted -- no age guard, because
    the campaign knows it is finished with its own corpora. Pass ``protect``
    for anything it is still reading (a shared pool a sibling lane wants, say),
    and ``prefixes`` for file prefixes of its own that are not its namespace
    (the durable equivalent is a line in ``ALIASES``). The liveness and
    ``datasets.json`` guards still apply.
    """
    result = sweep([namespace], apply=apply, min_age_hours=0.0, protect=protect,
                   prefixes=prefixes, art_dir=art_dir, research_dir=research_dir)
    if result.removed:
        print(f"[artifact_gc] {namespace}: reclaimed {human(result.reclaimed_bytes)} "
              f"across {len(result.removed)} files "
              f"(verdict persisted; corpora are rebuildable)")
    for err in result.errors:
        print(f"[artifact_gc] WARNING: {err}")
    return result


# --------------------------------------------------------------------------- #
# Filesystem / registry helpers
# --------------------------------------------------------------------------- #
def _walk(art: str):
    """Yield ``(path, basename, is_dir)`` for everything the sweep may consider."""
    for base, dirs, files in os.walk(art):
        rel = os.path.relpath(base, art)
        if rel == ".":
            dirs[:] = [d for d in dirs if d not in PROTECTED_DIRS]
            for f in files:
                yield os.path.join(base, f), f, False
            continue
        # Only ``cache/`` goes deeper: its per-campaign scratch dirs are
        # collected whole, so we do not descend into them.
        parts = rel.split(os.sep)
        if parts[0] != "cache":
            dirs[:] = []
            continue
        if len(parts) == 1:
            for d in list(dirs):
                yield os.path.join(base, d), d, True
            for f in files:
                yield os.path.join(base, f), f, False
        dirs[:] = []


def _classify_scratch_dir(name: str, owners) -> tuple[str, str] | None:
    """A ``cache/<ns>_*`` directory is a campaign's scratch, collected whole."""
    return (name, "scratch-dir") if _namespace_of(name, owners) else None


def _registry_keys() -> tuple[set[str], set[str]]:
    """``(all keys, keys with an object-storage copy)`` from ``datasets.json``."""
    try:
        entries = dataset_registry.list_datasets()
    except (OSError, ValueError):
        return set(), set()
    keys = {str(e.get("key")) for e in entries if e.get("key")}
    mirrored = {str(e.get("key")) for e in entries
                if e.get("key") and e.get("object_key")}
    return keys, mirrored


def _is_mirrored(stem: str, mirrored_keys: set[str]) -> bool:
    """Does object storage hold this corpus? Campaigns key it ``<stem>_s<rows>``."""
    if stem in mirrored_keys:
        return True
    prefix = stem + "_s"
    return any(k.startswith(prefix) and k[len(prefix):].isdigit() for k in mirrored_keys)


def _size_of(path: str) -> int:
    if os.path.isdir(path):
        total = 0
        for base, _dirs, files in os.walk(path):
            for f in files:
                try:
                    total += os.path.getsize(os.path.join(base, f))
                except OSError:
                    pass
        return total
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def _mtime(path: str) -> float:
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


def human(n: int) -> str:
    step = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if step < 1024 or unit == "TB":
            return f"{step:,.1f} {unit}" if unit != "B" else f"{int(step)} B"
        step /= 1024
    return f"{step:,.1f} TB"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def render(result: Plan, *, min_age_hours: float, show_kept: bool) -> str:
    lines: list[str] = []
    verb = "Reclaimed" if result.applied else "Reclaimable"
    lines.append("Campaign intermediates under " + ART +
                 " (collected once a verdict is persisted)")
    lines.append("")
    if not result.items:
        lines.append("Nothing to collect: no verdicted campaign has intermediates "
                     "left on this disk.")
        return "\n".join(lines)

    for ns in result.campaigns():
        mine = [i for i in result.items if i.campaign == ns]
        take = [i for i in mine if i.collectable]
        head = f"{ns}  --  {len(take)} file(s), {human(sum(i.bytes for i in take))}"
        lines.append(head)
        for item in mine:
            if not item.collectable:
                continue
            tag = item.kind + (", mirrored" if item.mirrored else "")
            lines.append(f"    collect  {human(item.bytes):>10}  "
                         f"{os.path.relpath(item.path, ART)}  ({tag})")
        if show_kept:
            for item in mine:
                if item.collectable:
                    continue
                lines.append(f"    keep     {human(item.bytes):>10}  "
                             f"{os.path.relpath(item.path, ART)}  -- {item.keep}")
        lines.append("")

    kept = len(result.kept)
    lines.append(f"{verb}: {human(result.reclaimed_bytes if result.applied else result.reclaimable_bytes)}"
                 f" across {len(result.removed) if result.applied else len(result.collect)}"
                 f" file(s) in {len({i.campaign for i in result.collect})} campaign(s)."
                 + (f" {kept} file(s) spared by a guard"
                    + (" (see the keep lines)." if show_kept else
                       " -- drop --quiet-kept to see them.") if kept else ""))
    if not result.applied:
        lines.append(f"Dry run -- pass --apply to delete. Age guard: "
                     f"{min_age_hours:g}h.")
    for err in result.errors:
        lines.append(f"ERROR {err}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m chess_trainer.artifact_gc",
        description="Delete the corpora and scratch datasets of campaigns whose "
                    "verdict is already persisted. Results JSONs, verdict docs, "
                    "run docs, checkpoints and object storage are never touched.")
    p.add_argument("--apply", action="store_true",
                   help="actually delete (default: report only)")
    p.add_argument("--campaign", action="append", default=None, metavar="NS",
                   help="limit to this campaign namespace (repeatable)")
    p.add_argument("--min-age-hours", type=float, default=24.0,
                   help="skip intermediates modified more recently (default: 24)")
    p.add_argument("--prefix", action="append", default=None, metavar="P",
                   help="extra file prefix the campaign owns (needs one --campaign)")
    p.add_argument("--quiet-kept", action="store_true",
                   help="do not list the files the guards spared")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    args = p.parse_args(argv)

    result = sweep(args.campaign, apply=args.apply, prefixes=args.prefix,
                   min_age_hours=args.min_age_hours)
    if args.json:
        print(json.dumps({
            "applied": result.applied,
            "reclaimable_bytes": result.reclaimable_bytes,
            "reclaimed_bytes": result.reclaimed_bytes,
            "removed": result.removed,
            "errors": result.errors,
            "items": [{"path": i.path, "campaign": i.campaign, "kind": i.kind,
                       "bytes": i.bytes, "mirrored": i.mirrored, "keep": i.keep}
                      for i in result.items],
        }, indent=2))
    else:
        print(render(result, min_age_hours=args.min_age_hours,
                     show_kept=not args.quiet_kept))
    return 1 if result.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
