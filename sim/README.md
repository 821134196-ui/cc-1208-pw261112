# Split-inference activation placement: discrete-event simulation

A model-inference graph is split into a **shared stem** (front segment) and
**two output heads**, each request selecting one head (50/50). The stem runs
on simulated device **S**, the heads on devices **H0/H1**, with a host memory
and one shared serial bus. The experiment compares what happens to the stem
output while its head is busy, under three correct policies and one
deliberately broken control.

## Policies

| policy | where the activation waits | memory cost | compute cost |
|---|---|---|---|
| `retain` | stays pinned on S, copied S→H when the head is free | activation slot held on S until ACK | none extra |
| `offload` | copied S→host immediately, host→H at dispatch | host staging + S pinned until the S→host ACK arrives | none extra |
| `recompute` | discarded; only the small input is staged on host | a full stem-weight copy resident on **each** head | stem re-executed on the head (extra 1.0 tick/request) |
| `overwrite` *(negative control)* | like offload, but one shared mailbox slot reused by every batch | — | in-flight versions get clobbered; expected to fail correctness |

In-flight buffers are immutable in the three correct policies: a transfer's
source slot is freed only after its ACK, so a lost ACK pins the buffer through
the RTO retransmission instead of letting the next batch overwrite it.

## Perturbations made to collide

1. **Head queueing** — Poisson arrivals at 0.42 req/tick vs ~0.5 head
   capacity, strict FIFO (head-of-line blocking).
2. **S short-term capacity reduction** — t∈[40,70): stem compute 2.2× slower
   and activation capacity cut from 6 slots to 40% (≈2 slots), with explicit
   backpressure on the stem queue when the region is full of pinned buffers.
3. **Lost transfer receipts** — 15% of ACKs lost (independent per
   transmission attempt); senders retransmit after RTO=2.5 ticks. Request 18
   has its first ACK forced lost so the collision is reproducible.

## Correctness reference

`model.py` is a small deterministic MLP (16→32→32 stem, two 32→8 heads).
Every request has a golden full-forward output; each simulated request's head
output is compared element-wise (`max_abs_err`, tolerance 1e-9). The same
seeded weights/inputs are used for every policy.

## Layout

```
sim/
  model.py           tiny reference MLP + deterministic inputs
  engine.py          discrete-event simulator (devices, bus, ACK/RTO, memory)
  run_experiment.py  scenarios + load sweep -> results/*.csv, details.json
  make_plots.py      matplotlib PNG figures -> results/figs/
  make_report.py     self-contained interactive HTML report (results/report.html)
  test_sim.py        unittest suite (correctness, memory rules, backpressure)
results/             all generated artefacts
```

## Run

```bash
python3 -m venv .venv && .venv/bin/pip install numpy matplotlib   # matplotlib only needed for PNGs
.venv/bin/python -I sim/test_sim.py
.venv/bin/python -I sim/run_experiment.py
.venv/bin/python -I sim/make_plots.py
.venv/bin/python -I sim/make_report.py
```

`-I` keeps the interpreter isolated from the working directory. The simulator
and tests use the standard library only.

## Headline results (stress scenario, 80 requests)

| policy | p99 (ticks) | touched-peak memory | retransmissions | backpressure episodes | correctness |
|---|---|---|---|---|---|
| retain | 15.8 | 9,920 B (smallest) | 12 | 4 | 80/80 |
| offload | 18.8 (worst) | 10,688 B | 22 | 8 | 80/80 |
| recompute | 7.1 (flat across load) | 16,128 B (largest: duplicated stem weights) | 12 | 0 | 80/80 |
| overwrite | 18.8 | 10,688 B | 22 | 8 | **9/80 — caught** |

Interpretation: retain wins on memory but is exposed to S degradation;
offload frees S early but double bus hops plus ACK-loss pinning give the worst
tail; recompute sidesteps the whole S/bus failure domain (flat p99 in the load
sweep) at the price of duplicated weights and re-execution.
