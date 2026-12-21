"""
rank_probe.py -- what adapter ranks can we actually buy, and what do they cost?
===============================================================================

Task #438, step 1. Before spending a training budget on a LoRA-rank A/B we have
to know three things, and none of them were written down anywhere:

1. **Capability** -- which LoRA ranks the provider will accept for our base
   model (and for every other model in the catalog, because the "buy a bigger
   base" pilot needs to know whether a bigger base even *allows* the rank the
   current lineage trains at).
2. **Throughput** -- how much slower a bigger adapter trains, measured on real
   corpus batches rather than assumed.
3. **Price** -- what an arm costs at each rank, so the A/B can be sized before
   it is launched instead of after.

The capability sweep is the cheap part and the interesting part: Tinker reports
the ceiling in the 400 it returns for an over-large rank
(``lora_config.rank N exceeds max LoRA rank M for model X``), so one rejected
request per model yields the whole table for free. The throughput probe does
cost tokens, but only a few steps per rank (~$0.05 total at the defaults).

Run::

    PYTHONPATH=chess-trainer python -m chess_trainer.rank_probe

Env (all defaulted):
  RANK_PROBE_RANKS       32,64,128   ranks to time on MODEL_NAME
  RANK_PROBE_STEPS       8           timed steps per rank per round
  RANK_PROBE_ROUNDS      3           sweeps of every rank (best-of, see below)
  RANK_PROBE_DEPTH       3           batches in flight (matches SFT_PIPELINE_DEPTH)
  RANK_PROBE_BATCH       128         examples per step (the campaign batch)
  RANK_PROBE_ROWS        2000000     row budget to forecast a full arm against
  RANK_PROBE_DATASET     chess-trainer/artifacts/rank_ab_dataset.jsonl
                                     real rows to time on; falls back to any
                                     readable corpus, then to synthetic text
  RANK_PROBE_PRICE       (see _PRICES) $ per 1M training tokens for MODEL_NAME
  RANK_PROBE_SKIP_CAPS   0           set 1 to skip the catalog sweep
  RANK_PROBE_SKIP_THRU   0           set 1 to skip the timed steps (caps only)
  MODEL_NAME             Qwen/Qwen3-8B

Writes ``chess-trainer/docs/research/rank_probe.json`` (and prints the same
table as markdown for the verdict doc).
"""

from __future__ import annotations

import json
import os
import re
import time

# Published Tinker training prices, $ per 1M training tokens. There is no
# pricing endpoint on the SDK's REST client (checked: it exposes checkpoints,
# sessions, runs and telemetry only), so this table is the documented list
# price and is stamped into the report with its source so a stale number is
# always visible rather than silently assumed.
_PRICES: dict[str, float] = {
    "Qwen/Qwen3-8B": 0.44,
    "thinkingmachines/Inkling-Small": 1.73,
}
_PRICE_SOURCE = "Tinker published training price list (USD per 1M training tokens)"

_DEFAULTS = {
    "RANK_PROBE_RANKS":   "32,64,128",
    "RANK_PROBE_STEPS":   "6",
    "RANK_PROBE_ROUNDS":  "3",
    "RANK_PROBE_DEPTH":   "3",
    "RANK_PROBE_BATCH":   "128",
    "RANK_PROBE_ROWS":    "2000000",
    "RANK_PROBE_DATASET": ("chess-trainer/artifacts/"
                           "rank_ab_egmix_dataset_s2000000.jsonl"),
    "RANK_PROBE_SKIP_CAPS": "0",
    "RANK_PROBE_SKIP_THRU": "0",
}
for _k, _v in _DEFAULTS.items():
    os.environ.setdefault(_k, _v)

REPORT_PATH = "chess-trainer/docs/research/rank_probe.json"
# The same report, rendered. Written next to the JSON on every probe run so the
# capability + price check is readable (and reviewable) on its own, before the
# campaign it funds has finished -- the bigger-base pilot needs the rank-ceiling
# finding to price its own arms, and it should not have to wait ~a day for the
# campaign verdict to quote it.
REPORT_MD_PATH = "chess-trainer/docs/research/rank_probe.md"

# An intentionally impossible rank: the rejection message carries the ceiling.
_ABSURD_RANK = 100_000
_MAX_RANK_RE = re.compile(r"max LoRA rank (\d+)")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _read_json(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _write_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def max_rank_for(service_client, model_name: str) -> int | None:
    """The provider's LoRA-rank ceiling for ``model_name``.

    Asks for an impossible rank and reads the ceiling out of the 400. Returns
    None if the service answered something we don't recognise (which is
    reported verbatim rather than guessed at).
    """
    try:
        service_client.create_lora_training_client(
            base_model=model_name, rank=_ABSURD_RANK
        )
    except Exception as e:  # noqa: BLE001 -- the error IS the answer
        m = _MAX_RANK_RE.search(str(e))
        if m:
            return int(m.group(1))
        return None
    # No error at all: the service accepted an absurd rank, so there is no cap
    # we can detect this way. Report it as unknown rather than inventing one.
    return None


def probe_catalog(service_client) -> dict:
    """max LoRA rank for every model the service advertises."""
    caps = service_client.get_server_capabilities()
    out: dict[str, dict] = {}
    for m in caps.supported_models:
        name = m.model_name
        rank = max_rank_for(service_client, name)
        out[name] = {
            "max_lora_rank": rank,
            "max_context_length": getattr(m, "max_context_length", None),
        }
        print(f"  {str(rank):>6}  {name}")
    return out


# --------------------------------------------------------------------------- #
# throughput
# --------------------------------------------------------------------------- #
def _probe_rows(n: int) -> list[tuple[str, str]]:
    """(prompt, completion) pairs to time on -- real corpus rows if we have
    any, otherwise chess-shaped synthetic text of a similar length."""
    path = os.environ["RANK_PROBE_DATASET"]
    candidates = [path]
    art = "chess-trainer/artifacts"
    if os.path.isdir(art):
        candidates += sorted(
            os.path.join(art, f) for f in os.listdir(art)
            if f.endswith("_dataset.jsonl")
        )
    for cand in candidates:
        if not os.path.exists(cand):
            continue
        rows: list[tuple[str, str]] = []
        try:
            with open(cand) as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if "prompt" in r and "completion" in r:
                        rows.append((r["prompt"], r["completion"]))
                    if len(rows) >= n:
                        break
        except (OSError, json.JSONDecodeError):
            continue
        if len(rows) >= n:
            print(f"  timing on {n} real rows from {cand}")
            return rows
    print("  no corpus available; timing on synthetic rows "
          "(token counts will not match the real corpus)")
    fen = ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    return [(f"FEN: {fen}\nHistory: e2e4 e7e5 g1f3\nBest move:", " b8c6")] * n


def probe_throughput(service_client, ranks: list[int], model_name: str,
                     on_progress=None) -> dict:
    """Time real training steps at each rank on the same batch.

    Two details decide whether this number means anything:

    * **Pipelining.** The production SFT loop keeps ``sft_pipeline_depth``
      batches in flight, so its throughput is bounded by service *compute*,
      not by the per-call round trip. A probe that submits one step and waits
      measures latency instead, and latency is dominated by queueing -- the
      first version of this probe reported rank 64 as slower than rank 128,
      which is contention noise, and forecast ~7x the wall clock a real run
      of the same size actually took.
    * **Best-of-N rounds.** Tinker is a shared service; a single timing block
      can land behind someone else's job. We sweep every rank once per round,
      several rounds, and report the *fastest* round per rank alongside the
      median. Contention can only ever make a round slower, so the minimum is
      the closest thing to the uncontended rate.
    """
    from chess_trainer.tinker_io import (await_future, build_sft_datum_from_ids,
                                         encode, get_tokenizer)

    steps = int(os.environ["RANK_PROBE_STEPS"])
    rounds = int(os.environ["RANK_PROBE_ROUNDS"])
    batch = int(os.environ["RANK_PROBE_BATCH"])
    depth = int(os.environ["RANK_PROBE_DEPTH"])
    pairs = _probe_rows(batch)

    import tinker

    adam = tinker.types.AdamParams(learning_rate=1e-6, beta1=0.9,
                                   beta2=0.95, eps=1e-8)
    clients: dict[int, object] = {}
    errors: dict[int, str] = {}
    datums = None
    n_tokens = 0

    for rank in ranks:
        try:
            tc = service_client.create_lora_training_client(
                base_model=model_name, rank=rank
            )
        except Exception as e:  # noqa: BLE001
            errors[rank] = str(e)[:200]
            print(f"  rank {rank}: UNAVAILABLE -- {str(e)[:160]}")
            continue
        clients[rank] = tc
        if datums is None:
            tok = get_tokenizer(tc)
            tokenized = [(encode(tok, p), encode(tok, c)) for p, c in pairs]
            datums = [build_sft_datum_from_ids(p, c) for p, c in tokenized]
            n_tokens = sum(len(p) + len(c) for p, c in tokenized)
        # Warm-up: first-call weight upload is not the steady-state cost.
        await_future(tc.forward_backward(datums, loss_fn="cross_entropy"),
                     "forward_backward(warm-up)")
        await_future(tc.optim_step(adam), "optim_step(warm-up)")

    def _summarise() -> dict:
        out: dict[str, dict] = {}
        for r, err in errors.items():
            out[str(r)] = {"error": err}
        for r, xs in samples.items():
            if not xs:
                continue
            best = min(xs)
            ordered = sorted(xs)
            out[str(r)] = {
                "steps_timed": steps,
                "rounds_completed": len(xs),
                "batch": batch,
                "pipeline_depth": depth,
                "tokens_per_batch": n_tokens,
                "tokens_per_row": round(n_tokens / batch, 1),
                "seconds_per_step_samples": [round(x, 3) for x in xs],
                "seconds_per_step_median": round(ordered[len(ordered) // 2], 3),
                "seconds_per_step": round(best, 3),  # best-of-N: least contended
                "examples_per_hour": round(batch / best * 3600),
                "tokens_per_hour": round(n_tokens / best * 3600),
            }
        return out

    samples: dict[int, list[float]] = {r: [] for r in clients}
    for rnd in range(rounds):
        for rank, tc in clients.items():
            pending: list = []
            t0 = time.time()
            for _ in range(steps):
                fb = tc.forward_backward(datums, loss_fn="cross_entropy")
                op = tc.optim_step(adam)
                pending.append((fb, op))
                if len(pending) >= depth:
                    f, o = pending.pop(0)
                    await_future(f, "forward_backward")
                    await_future(o, "optim_step")
            for f, o in pending:
                await_future(f, "forward_backward")
                await_future(o, "optim_step")
            per_step = (time.time() - t0) / steps
            samples[rank].append(per_step)
            print(f"  round {rnd + 1}/{rounds} rank {rank:>3}: "
                  f"{per_step:.2f}s/step  {round(batch / per_step * 3600):,} ex/h",
                  flush=True)
            # Persist after every timing block: this probe runs under a
            # launcher that can be reaped, and a partial table is worth far
            # more than an empty one.
            if on_progress is not None:
                on_progress(_summarise())

    return _summarise()


def forecast(throughput: dict, model_name: str, rows: int) -> dict:
    """Per-arm hours and dollars at each rank, from the measured throughput."""
    price = os.environ.get("RANK_PROBE_PRICE")
    price_f = float(price) if price else _PRICES.get(model_name)
    out: dict[str, dict] = {}
    for rank, t in throughput.items():
        if "examples_per_hour" not in t:
            continue
        hours = rows / t["examples_per_hour"]
        tokens = rows * t["tokens_per_row"]
        out[rank] = {
            "rows": rows,
            "train_hours": round(hours, 2),
            "train_tokens": round(tokens),
            "usd": round(tokens / 1e6 * price_f, 2) if price_f else None,
        }
    return {
        "per_rank": out,
        "price_usd_per_mtok": price_f,
        "price_source": (_PRICE_SOURCE if not price
                         else "RANK_PROBE_PRICE override"),
    }


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def write_markdown(report: dict, path: str = REPORT_MD_PATH) -> str:
    """Render the probe as a standalone doc (see REPORT_MD_PATH)."""
    incumbent = report.get("max_lora_rank")
    body = [
        "# Adapter-rank capability and price check\n",
        f"*Task #438, step 1 -- generated {report.get('generated', '?')}. "
        "Recorded before any budget was committed.*\n",
        "## The two findings that matter\n",
        f"**1. `{report['model_name']}` caps LoRA rank at "
        f"{incumbent}, and this project already trains there.** The "
        "`lora_rank` default in `config.py` is 32, but no production campaign "
        "has ever used it -- every one of them sets 128 explicitly (rank 32 "
        "survives only in River-provider lanes, where the *provider* caps at "
        "32). So there is no higher rank left to buy on this base, and the "
        "rank experiment has to run *downward* from the ceiling: if 32, 64 and "
        "128 land together at matched data, adapter capacity is not what the "
        "added data has been running into.\n",
        "**2. The rank ceiling falls as the base model grows.** Every large "
        "base in the catalog caps *below* the 8B: 64 for the Inkling family, "
        "Nemotron Super/Nano, the Qwen3 MoEs and DeepSeek-V3.1; 32 for "
        "Kimi-K2.6, gpt-oss and Nemotron-Ultra-550B. A bigger-base arm is "
        "therefore forced onto a **smaller adapter** than the 8B lineage "
        "already uses, so 'bigger base' and 'half the rank' move together. "
        "A flat or negative bigger-base result cannot be attributed without a "
        "matched rank-64 point on the current base to subtract the rank "
        "penalty out.\n",
        "**Implication for the bigger-base pilot (task #425):** either "
        "re-scope it onto a base that still allows rank 128 -- the catalog "
        "offers `Qwen/Qwen3.5-9B`, `Qwen/Qwen3.5-9B-Base` and "
        "`Qwen/Qwen3.6-27B` -- or read its result against this campaign's "
        "rank-64 arm rather than against the rank-128 lineage leader.\n",
        "## Price\n",
        "Tinker bills per **training token**, and token count does not depend "
        "on adapter rank, so arms at different ranks cost the *same money* and "
        "differ only in wall clock. There is no pricing endpoint on the SDK, "
        "so the list price below is hardcoded with its source and can be "
        "overridden with `RANK_PROBE_PRICE`.\n",
        markdown(report),
        "\n### Method\n",
        "Ceilings are read out of the provider's own rejection: a training "
        "client is requested at an absurd rank and the 400 states that model's "
        "maximum. Throughput is timed on real corpus rows at the campaign's "
        "batch size and at the **trainer's own pipeline depth** -- an "
        "unpipelined probe measures round-trip latency instead of throughput, "
        "which inflates the forecast several-fold and can even invert the rank "
        "ordering. Each rank is swept several times and the **best** round is "
        "reported, because this service's throughput swings with account "
        "contention and the fastest observation is the closest thing to an "
        "uncontended measurement.\n",
        "These forecasts still ran ahead of reality: the live campaign settled "
        "well below the probe's best-of-N figures. Budget with the observed "
        "per-arm throughput recorded in `RANK_AB_VERDICT.md`, not with this "
        "table.\n",
    ]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(body))
    return path


def markdown(report: dict) -> str:
    model = report["model_name"]
    caps = report.get("catalog") or {}
    thru = report.get("throughput") or {}
    fc = (report.get("forecast") or {}).get("per_rank") or {}
    price = (report.get("forecast") or {}).get("price_usd_per_mtok")

    lines: list[str] = []
    if thru:
        lines.append(f"### Throughput and price per rank ({model})\n")
        lines.append("| rank | s/step | examples/h | tokens/h | "
                     f"h per {report['forecast_rows']//1000}k-row arm | $ per arm |")
        lines.append("|---:|---:|---:|---:|---:|---:|")
        for rank in sorted(thru, key=int):
            t = thru[rank]
            if "examples_per_hour" not in t:
                lines.append(f"| {rank} | unavailable | | | | |")
                continue
            f = fc.get(rank, {})
            usd = f.get("usd")
            lines.append(
                f"| {rank} | {t['seconds_per_step']:.2f} | "
                f"{t['examples_per_hour']:,} | {t['tokens_per_hour']:,} | "
                f"{f.get('train_hours', '?')} | "
                f"{('$%.0f' % usd) if usd is not None else '?'} |")
        if price:
            lines.append(f"\nPrice basis: ${price:.2f} per 1M training tokens "
                         f"({report['forecast']['price_source']}).")
        lines.append("")
    if caps:
        lines.append("### Provider LoRA-rank ceiling, whole catalog\n")
        lines.append("| max LoRA rank | model |")
        lines.append("|---:|:---|")
        for name in sorted(caps, key=lambda n: (-(caps[n]["max_lora_rank"] or 0), n)):
            lines.append(f"| {caps[name]['max_lora_rank']} | `{name}` |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    import tinker

    model_name = os.environ.get("MODEL_NAME", "Qwen/Qwen3-8B")
    ranks = [int(x) for x in os.environ["RANK_PROBE_RANKS"].split(",") if x.strip()]
    rows = int(os.environ["RANK_PROBE_ROWS"])
    sc = tinker.ServiceClient()

    report: dict = {
        "generated": _now(),
        "model_name": model_name,
        "forecast_rows": rows,
    }

    prior = _read_json(REPORT_PATH) or {}

    if os.environ["RANK_PROBE_SKIP_CAPS"] != "1":
        print("Catalog LoRA-rank ceilings:")
        report["catalog"] = probe_catalog(sc)
        report["max_lora_rank"] = (report["catalog"].get(model_name) or {}
                                   ).get("max_lora_rank")
        _write_json(REPORT_PATH, report)  # survive a reaped launcher
    elif prior.get("catalog"):
        report["catalog"] = prior["catalog"]
        report["max_lora_rank"] = prior.get("max_lora_rank")

    if os.environ["RANK_PROBE_SKIP_THRU"] != "1":
        print(f"\nThroughput probe on {model_name} "
              f"({os.environ['RANK_PROBE_STEPS']} timed steps per rank, "
              f"{os.environ['RANK_PROBE_ROUNDS']} rounds):")

        def _progress(thru: dict) -> None:
            report["throughput"] = thru
            report["forecast"] = forecast(thru, model_name, rows)
            _write_json(REPORT_PATH, report)

        report["throughput"] = probe_throughput(sc, ranks, model_name,
                                                on_progress=_progress)
        report["forecast"] = forecast(report["throughput"], model_name, rows)
    elif prior.get("throughput"):
        # Reuse the measured timings but always re-derive the forecast, so the
        # report can be re-costed for a new row budget without re-timing.
        report["throughput"] = prior["throughput"]
        report["forecast"] = forecast(prior["throughput"], model_name, rows)

    _write_json(REPORT_PATH, report)
    write_markdown(report)
    print(f"\nWrote {REPORT_PATH} and {REPORT_MD_PATH}\n")
    print(markdown(report))


if __name__ == "__main__":
    main()
