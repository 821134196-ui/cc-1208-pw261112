"""Run the split-inference simulation across policies and scenarios.

Scenarios
---------
baseline : no ACK loss, no capacity reduction (isolates scheduling/memory)
stress   : ACK loss + short degraded window on S, arrivals covering the window

Outputs (in results/):
  metrics_<scenario>.csv   one row per policy
  details_<scenario>.json  per-request timeline + memory peaks
  console summary
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engine import (ACT_BYTES, INPUT_BYTES, Simulator)
from model import TinyModel, make_inputs, choose_heads

POLICIES = ("retain", "offload", "recompute", "overwrite")


def poisson_arrivals(n: int, rate: float, seed: int = 11):
    rng = __import__("random").Random(seed)
    out, t = [], 0.0
    for _ in range(n):
        t += -math.log(rng.random()) / rate
        out.append(round(t, 6))
    return out


def percentile(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    k = min(len(xs) - 1, max(0, math.ceil(q * len(xs)) - 1))
    return xs[k]


def run_scenario(name: str, *, n: int, rate: float, ack_loss_prob: float,
                 degrade: tuple | None, force_lost_ack: int | None,
                 model: TinyModel, inputs: list, head_ids: list,
                 goldens: list, verbose_policy: str | None = None):
    arrivals = poisson_arrivals(n, rate=rate, seed=2026)
    d_start, d_end = degrade if degrade else (1e18, 1e18 + 1.0)
    rows = []
    details = {}

    for policy in POLICIES:
        sim = Simulator(
            policy, model, arrivals, head_ids, inputs, goldens,
            ack_loss_prob=ack_loss_prob,
            force_lost_ack=force_lost_ack,
            degrade_start=d_start, degrade_end=d_end,
            verbose=(policy == verbose_policy),
        )
        res = sim.run()
        lats = [r.latency for r in res.requests]
        s_peak = res.memories["stem_device"].peak
        h0_peak = res.memories["head0_device"].peak
        h1_peak = res.memories["head1_device"].peak
        host_peak = res.memories["host_memory"].peak
        n_bad = len(res.corrupted_ids)
        row = {
            "scenario": name,
            "policy": policy,
            "requests": n,
            "arrival_rate": rate,
            "correct_requests": n - n_bad,
            "incorrect_requests": n_bad,
            "mean_latency": round(sum(lats) / len(lats), 3),
            "p50_latency": round(percentile(lats, 0.50), 3),
            "p95_latency": round(percentile(lats, 0.95), 3),
            "p99_latency": round(percentile(lats, 0.99), 3),
            "max_latency": round(max(lats), 3),
            "stem_peak_act_bytes": s_peak - res.memories["stem_device"].static_bytes,
            "head_peak_act_bytes": max(h0_peak, h1_peak) -
                                   res.memories["head0_device"].static_bytes,
            "host_peak_bytes": host_peak,
            "global_peak_bytes": res.global_peak,
            "touched_peak_bytes": res.touched_peak,
            "bus_busy_ticks": round(res.bus_busy_time, 2),
            "retransmissions": res.total_retx,
            "mailbox_overwrites": res.total_overwrites,
            "backpressure_events": res.backpressure_events,
            "recomputed_stem_ticks": round(res.re_stem_time, 2),
            "horizon_ticks": round(res.horizon, 2),
            "memory_leak_bytes": res.leaks,
        }
        rows.append(row)
        details[policy] = {
            "corrupted_ids": res.corrupted_ids,
            "per_request": [
                {
                    "rid": r.rid, "arrival": round(r.arrival, 3),
                    "head": r.head_id,
                    "stem_start": round(r.stem_start, 3) if r.stem_start is not None else None,
                    "stem_end": round(r.stem_end, 3) if r.stem_end is not None else None,
                    "head_start": round(r.head_start, 3) if r.head_start is not None else None,
                    "complete": round(r.complete, 3),
                    "latency": round(r.latency, 3),
                    "retx": r.retx, "overwrites": r.overwrites,
                    "max_abs_err": r.max_abs_err,
                    "corrupted": r.corrupted,
                } for r in res.requests
            ],
            "mem_timeline_sample": res.mem_timeline[::max(1, len(res.mem_timeline) // 400)],
            "events": res.events_log[:400],
            "loc_peaks": {k: v.peak for k, v in res.memories.items()},
        }
    return rows, details


def main():
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    n = 80
    # Total arrival 0.42/tick; each head gets ~0.21 vs service 0.25 (util 0.84)
    # -> sustained FIFO queueing.  Recompute heads serve at 1/(1+2)=0.333
    # (util ~0.63) but carry the extra stem-weight footprint.
    rate = 0.42
    model = TinyModel()
    inputs = make_inputs(n)
    head_ids = choose_heads(n)
    goldens = [model.full_forward(x, h) for x, h in zip(inputs, head_ids)]

    scenarios = {
        "baseline": dict(ack_loss_prob=0.0, degrade=None, force_lost_ack=None),
        "stress": dict(ack_loss_prob=0.15, degrade=(40.0, 70.0),
                       force_lost_ack=18),
    }

    all_rows = []
    all_details = {}
    for name, kw in scenarios.items():
        rows, details = run_scenario(name, n=n, rate=rate, model=model,
                                     inputs=inputs, head_ids=head_ids,
                                     goldens=goldens,
                                     verbose_policy="overwrite", **kw)
        all_rows.extend(rows)
        all_details[name] = details

    # --------------------------------------------- load sweep (stress only)
    sweep_rows = []
    for sweep_rate in (0.15, 0.30, 0.42, 0.48):
        rows, _ = run_scenario(
            f"sweep_r{sweep_rate}", n=n, rate=sweep_rate, model=model,
            inputs=inputs, head_ids=head_ids, goldens=goldens,
            ack_loss_prob=0.15, degrade=(40.0, 70.0), force_lost_ack=18)
        sweep_rows.extend(rows)

    csv_path = os.path.join(out_dir, "metrics.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    sweep_path = os.path.join(out_dir, "load_sweep.csv")
    with open(sweep_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
        w.writeheader()
        w.writerows(sweep_rows)

    with open(os.path.join(out_dir, "details.json"), "w") as f:
        json.dump(all_details, f, indent=1)

    # ------------------------------------------------------------- console
    hdr = ("scenario   policy     correct  p50    p95    p99    max   "
           "S_peak  H_peak  host   touched  retx ovrw  bpress  recompute  leak")
    print(hdr)
    print("-" * len(hdr) + "-" * 12)
    for r in all_rows:
        print(f"{r['scenario']:<10} {r['policy']:<10} "
              f"{r['correct_requests']:>3}/{r['requests']:<3} "
              f"{r['p50_latency']:>6} {r['p95_latency']:>6} {r['p99_latency']:>6} "
              f"{r['max_latency']:>6} "
              f"{r['stem_peak_act_bytes']:>6} {r['head_peak_act_bytes']:>6} "
              f"{r['host_peak_bytes']:>6} {r['touched_peak_bytes']:>8} "
              f"{r['retransmissions']:>4} {r['mailbox_overwrites']:>4} "
              f"{r['backpressure_events']:>6} "
              f"{r['recomputed_stem_ticks']:>9} {r['memory_leak_bytes']:>5}")
    print(f"\nWrote {csv_path}, {sweep_path} and "
          f"{os.path.join(out_dir, 'details.json')}")

    # explicit correctness verdict
    print("\nCorrectness check vs tiny-model golden outputs:")
    for name, details in all_details.items():
        for policy, d in details.items():
            tag = "PASS" if not d["corrupted_ids"] else \
                  f"FAIL rids={d['corrupted_ids'][:8]}"
            print(f"  {name:<9} {policy:<10} {tag}")


if __name__ == "__main__":
    main()
