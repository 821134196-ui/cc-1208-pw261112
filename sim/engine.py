"""Discrete-event simulator for a split inference graph.

Topology
--------
    device S  : shared stem (front segment), one accelerator
    device H0 : output head 0
    device H1 : output head 1
    host      : main memory
    bus       : one serial link shared by every device<->host/S<->H transfer

Each request arrives on a Poisson stream, picks head 0 or head 1 (50/50),
runs the stem, then its selected head.  Three correct activation-placement
policies are compared, plus one deliberately broken control policy:

    retain    stem activation stays on S until its head is free, then is
              transferred S -> H directly.
    offload   on stem completion the activation is copied S -> host; the S
              slot is freed only after the transfer ACK arrives.  At dispatch
              it is copied host -> H.
    recompute no activation is retained.  The small input is staged on host;
              the head device re-runs the stem there before computing its head.
    overwrite NEGATIVE CONTROL: like offload, but S owns ONE shared mailbox
              slot reused by every outbound batch, so an in-flight version can
              be overwritten by the next request and a lost ACK makes the RTO
              retransmission (and the delivered copy) carry the wrong bytes.
              The correctness checker must flag this.

Perturbations deliberately made to collide in time:
  * head queueing (offered load near capacity, strict FIFO -> HoL blocking),
  * a short capacity-reduction window on S (slower compute + less memory),
  * lost transfer receipts (ACK loss) with RTO-based retransmission.

All timings are abstract ticks; bytes are modelled for memory accounting.
"""
from __future__ import annotations

import heapq
import random
from dataclasses import dataclass, field

from model import TinyModel

# ----------------------------------------------------------------- constants
FLOAT_BYTES = 4
ACT_BYTES = 32 * FLOAT_BYTES          # one hidden activation vector
INPUT_BYTES = 16 * FLOAT_BYTES        # one request input vector
STEM_W_BYTES = (16 * 32 + 32 * 32 + 2 * 32) * FLOAT_BYTES
HEAD_W_BYTES = (32 * 8 + 8) * FLOAT_BYTES

LOC_S = "stem_device"
LOC_H0 = "head0_device"
LOC_H1 = "head1_device"
LOC_HOST = "host_memory"
HEAD_LOC = {0: LOC_H0, 1: LOC_H1}

T_STEM = 1.0          # stem compute on a healthy device
T_HEAD = 2.0          # head compute
BW = ACT_BYTES / 0.8  # bus bandwidth -> one activation transfer takes 0.8 tick
RTO = 2.5             # retransmission timeout after a lost ACK
MAX_RETX = 4
DEGRADE_SLOWDOWN = 2.2


def tx_time(num_bytes: float) -> float:
    return num_bytes / BW


# --------------------------------------------------------- memory accounting
class Memory:
    """Piecewise-constant memory bookkeeping for one location."""

    def __init__(self, name: str, static_bytes: int, cap_bytes: int):
        self.name = name
        self.static_bytes = static_bytes      # resident weights
        self.cap_bytes = cap_bytes            # activation-region hard limit
        self.current = static_bytes
        self.peak = static_bytes

    def fits(self, extra: int) -> bool:
        return self.current + extra <= self.static_bytes + self.cap_bytes


# ------------------------------------------------------------------ records
@dataclass
class Request:
    rid: int
    arrival: float
    head_id: int
    x: list
    golden: list
    policy: str = ""
    stem_start: float | None = None
    stem_end: float | None = None
    head_start: float | None = None
    complete: float | None = None
    retx: int = 0
    overwrites: int = 0
    corrupted: bool = False
    max_abs_err: float = 0.0
    queue_wait: float = 0.0

    @property
    def latency(self) -> float:
        return self.complete - self.arrival


@dataclass
class SimResult:
    policy: str
    requests: list
    memories: dict
    global_peak: int
    touched_peak: int
    bus_busy_time: float
    horizon: float
    total_retx: int
    total_overwrites: int
    backpressure_events: int
    corrupted_ids: list
    re_stem_time: float
    mem_timeline: list
    events_log: list
    leaks: int


# ----------------------------------------------------------------- simulator
class Simulator:
    def __init__(self, policy: str, model: TinyModel, arrivals: list,
                 head_ids: list, inputs: list, goldens: list, *,
                 ack_seed: int = 1000, ack_loss_prob: float = 0.15,
                 force_lost_ack: int | None = None,
                 degrade_start: float = 40.0, degrade_end: float = 70.0,
                 degrade_mem_fraction: float = 0.4,
                 s_cap_bytes: int = 6 * ACT_BYTES,
                 h_cap_bytes: int = 8 * ACT_BYTES,
                 host_cap_bytes: int = 64 * ACT_BYTES,
                 verbose: bool = False):
        assert policy in ("retain", "offload", "recompute", "overwrite")
        self.policy = policy
        self.model = model
        self.verbose = verbose

        self.ack_loss_prob = ack_loss_prob
        self.force_lost_ack = force_lost_ack
        self.ack_seed = ack_seed
        self.degrade_start = degrade_start
        self.degrade_end = degrade_end
        self.degrade_mem_fraction = degrade_mem_fraction
        self.s_cap_full = s_cap_bytes

        self._heap = []
        self._seq = 0
        self.now = 0.0

        self.requests = [
            Request(i, t, hid, x, g, policy=policy)
            for i, (t, hid, x, g) in enumerate(zip(arrivals, head_ids, inputs, goldens))
        ]

        # Recompute requires a resident copy of the stem weights on each head
        # device, which is part of its real memory cost.
        h_static = HEAD_W_BYTES + (STEM_W_BYTES if policy == "recompute" else 0)
        self.mem = {
            LOC_S: Memory(LOC_S, STEM_W_BYTES, s_cap_bytes),
            LOC_H0: Memory(LOC_H0, h_static, h_cap_bytes),
            LOC_H1: Memory(LOC_H1, h_static, h_cap_bytes),
            LOC_HOST: Memory(LOC_HOST, 0, host_cap_bytes),
        }
        self.global_peak = 0
        self.mem_timeline = []
        self.events_log = []

        # device state
        self.s_busy_until = 0.0
        self.stem_queue = []
        self.h_busy_until = {0: 0.0, 1: 0.0}
        self.head_queues = {0: [], 1: []}

        # request / activation state
        self.ready = {r.rid: False for r in self.requests}
        self.act_loc = {}            # rid -> "S" | "host" | "H0" | "H1"
        self.act_content = {}        # rid -> activation list
        self.pinned_on_s = set()     # rids whose S buffer is held until ACK
        self.host_inputs = set()     # recompute: rids with input staged on host
        self.assigned = set()        # rids already dispatched to a head

        # bus
        self.bus_busy_until = 0.0
        self.bus_queue = []          # list of transfer dicts
        self.bus_busy_time = 0.0

        # overwrite mailbox
        self.mailbox_holder = None
        self.mailbox_content = None

        self.total_retx = 0
        self.total_overwrites = 0
        self.re_stem_time = 0.0
        self.backpressure_events = 0
        self._bp_logged = False

    # ------------------------------------------------------------ utilities
    def schedule(self, delay: float, etype: str, **data):
        heapq.heappush(self._heap, (self.now + delay, self._seq, etype, data))
        self._seq += 1

    def log(self, msg: str):
        if self.verbose:
            self.events_log.append((round(self.now, 3), msg))

    def snapshot(self):
        totals = {loc: m.current for loc, m in self.mem.items()}
        self.mem_timeline.append((self.now, dict(totals)))
        s = sum(totals.values())
        if s > self.global_peak:
            self.global_peak = s

    def alloc(self, loc: str, extra: int):
        self.mem[loc].current += extra
        if self.mem[loc].current > self.mem[loc].peak:
            self.mem[loc].peak = self.mem[loc].current
        self.snapshot()

    def free(self, loc: str, extra: int):
        self.mem[loc].current -= extra
        assert self.mem[loc].current >= self.mem[loc].static_bytes - 1e-9, loc
        self.snapshot()

    def ack_lost(self, rid: int, hop: int, attempt: int) -> bool:
        """Independent coin flip per transmission *attempt* of a (request, hop),
        so an RTO retransmission does not inherit the earlier loss outcome."""
        rng = random.Random(self.ack_seed + rid * 131 + hop * 977
                            + attempt * 100003)
        lost = rng.random() < self.ack_loss_prob
        if (self.force_lost_ack is not None and rid == self.force_lost_ack
                and hop == 0 and attempt == 1):
            return True
        return lost

    def degraded(self) -> bool:
        return self.degrade_start <= self.now < self.degrade_end

    def stem_duration(self) -> float:
        return T_STEM * (DEGRADE_SLOWDOWN if self.degraded() else 1.0)

    def s_activation_cap(self) -> int:
        if self.degraded():
            return int(self.s_cap_full * self.degrade_mem_fraction)
        return self.s_cap_full

    def s_fits(self, extra: int) -> bool:
        m = self.mem[LOC_S]
        return m.current + extra <= m.static_bytes + self.s_activation_cap()

    # ------------------------------------------------------------------ bus
    def enqueue_tx(self, rid: int, hop: int, label: str, src: str, dst: str,
                   content, num_bytes: int, head_priority: bool = False):
        tx = dict(rid=rid, hop=hop, label=label, src=src, dst=dst,
                  content=content, nbytes=num_bytes, attempts=0,
                  dst_held=False, src_released=False)
        if head_priority:
            self.bus_queue.append(tx)
        else:
            self.bus_queue.append(tx)
        self.log(f"enqueue {label} rid={rid}")
        self.try_bus()

    def try_bus(self):
        if self.now < self.bus_busy_until or not self.bus_queue:
            return
        tx = self.bus_queue.pop(0)
        tx["attempts"] += 1
        dur = tx_time(tx["nbytes"])
        self.bus_busy_until = self.now + dur
        self.bus_busy_time += dur
        # destination staging buffer held across the whole ACK lifecycle
        if not tx["dst_held"]:
            self.alloc(tx["dst"], tx["nbytes"])
            tx["dst_held"] = True
        self.log(f"bus start {tx['label']} rid={tx['rid']} "
                 f"attempt={tx['attempts']}")
        self.schedule(dur, "TX_COMPLETE", tx=tx)

    def on_tx_complete(self, tx: dict):
        rid = tx["rid"]
        r = self.requests[rid]

        # resolve delivered payload (mailbox dereference detects overwrite)
        if self.policy == "overwrite" and tx["src"] == LOC_S:
            if self.mailbox_holder != rid:
                r.corrupted = True
                self.log(f"MAILBOX: rid={rid} payload already clobbered by "
                         f"rid={self.mailbox_holder}")
            content = self.mailbox_content
        else:
            content = tx["content"]

        if tx["dst"] == LOC_HOST:
            self.act_loc[rid] = "host"
            self.act_content[rid] = content
            self.ready[rid] = True
        else:  # head device
            self.act_loc[rid] = tx["dst"]
            self.act_content[rid] = content

        self.log(f"delivered {tx['label']} rid={rid}")

        if self.ack_lost(rid, tx["hop"], tx["attempts"]):
            self.log(f"ACK lost {tx['label']} rid={rid}; RTO armed")
            self.schedule(RTO, "RTO", tx=tx)
        else:
            self._ack_ok(tx)

        if tx["dst"] == LOC_HOST:
            self.try_heads()

    def _ack_ok(self, tx: dict):
        if not tx["src_released"]:
            self.free(tx["src"], tx["nbytes"])
            tx["src_released"] = True
            if tx["src"] == LOC_S:
                self.pinned_on_s.discard(tx["rid"])
                if self.policy == "overwrite" and self.mailbox_holder == tx["rid"]:
                    self.mailbox_holder = None
                    self.mailbox_content = None
            if tx["src"] == LOC_HOST:
                self.host_inputs.discard(tx["rid"])
        self.log(f"ACK ok {tx['label']} rid={tx['rid']}")
        self.try_stem()
        self.try_heads()

    def on_rto(self, tx: dict):
        r = self.requests[tx["rid"]]
        r.retx += 1
        self.total_retx += 1
        if r.retx > MAX_RETX:
            self.log(f"RTO give-up rid={r.rid} {tx['label']}")
            self._ack_ok(tx)
            return
        self.log(f"RTO fire rid={r.rid} {tx['label']} -> retransmit")
        # retransmission reuses the already-held destination buffer
        self.bus_queue.insert(0, tx)
        self.try_bus()

    # ----------------------------------------------------------------- stem
    def try_stem(self):
        if self.policy == "recompute" or not self.stem_queue:
            return
        if self.now < self.s_busy_until:
            return  # device-busy wait; retried on every STEM_COMPLETE
        rid = self.stem_queue[0]
        if not self.s_fits(ACT_BYTES):
            # Memory-full wait: the head of the stem queue is blocked until an
            # ACK frees a pinned slot.  Logged once per blocking episode.
            self.backpressure_events += 1
            if not self._bp_logged:
                self.log(f"stem backpressure: S activation region full "
                         f"(cap={self.s_activation_cap() // ACT_BYTES} slots), "
                         f"rid={rid} waits")
                self._bp_logged = True
            return
        self._bp_logged = False
        self.stem_queue.pop(0)
        r = self.requests[rid]
        r.stem_start = self.now
        dur = self.stem_duration()
        self.s_busy_until = self.now + dur
        self.alloc(LOC_S, ACT_BYTES)
        self.pinned_on_s.add(rid)
        if self.policy == "overwrite":
            if self.mailbox_holder is not None:
                self.total_overwrites += 1
                self.requests[self.mailbox_holder].overwrites += 1
                self.log(f"MAILBOX overwrite: rid={self.mailbox_holder} "
                         f"clobbered by rid={rid}")
            self.mailbox_holder = rid
        self.schedule(dur, "STEM_COMPLETE", rid=rid)

    def on_stem_complete(self, rid: int):
        r = self.requests[rid]
        r.stem_end = self.now
        activation = self.model.stem(r.x)
        self.act_content[rid] = activation

        if self.policy == "retain":
            self.act_loc[rid] = "S"
            self.ready[rid] = True
            self.try_heads()
        elif self.policy == "offload":
            self.enqueue_tx(rid, 0, "S->host", LOC_S, LOC_HOST,
                            activation, ACT_BYTES)
        else:  # overwrite
            self.mailbox_content = activation
            self.enqueue_tx(rid, 0, "S->host(mailbox)", LOC_S, LOC_HOST,
                            "MAILBOX", ACT_BYTES)

    # ----------------------------------------------------------------- heads
    def try_heads(self):
        for hid in (0, 1):
            if self.now < self.h_busy_until[hid]:
                continue
            q = self.head_queues[hid]
            if not q:
                continue
            rid = q[0]
            if rid in self.assigned:
                q.pop(0)
                continue
            r = self.requests[rid]

            if self.policy == "recompute":
                if rid not in self.host_inputs:
                    continue
                q.pop(0)
                self.assigned.add(rid)
                r.queue_wait = self.now - r.arrival
                self.enqueue_tx(rid, 1, f"host->H{hid}", LOC_HOST,
                                HEAD_LOC[hid], r.x, INPUT_BYTES)
                self.schedule(0.0, "HEAD_INPUT_READY", rid=rid, hid=hid,
                               recompute=True)
            elif self.policy == "retain":
                if self.act_loc.get(rid) != "S":
                    continue
                q.pop(0)
                self.assigned.add(rid)
                r.queue_wait = self.now - r.arrival
                self.enqueue_tx(rid, 1, f"S->H{hid}", LOC_S, HEAD_LOC[hid],
                                self.act_content[rid], ACT_BYTES)
                self.schedule(0.0, "HEAD_INPUT_READY", rid=rid, hid=hid,
                               recompute=False)
            else:  # offload / overwrite
                if self.act_loc.get(rid) != "host":
                    continue
                q.pop(0)
                self.assigned.add(rid)
                r.queue_wait = self.now - r.arrival
                self.enqueue_tx(rid, 1, f"host->H{hid}", LOC_HOST,
                                HEAD_LOC[hid], self.act_content[rid], ACT_BYTES)
                self.schedule(0.0, "HEAD_INPUT_READY", rid=rid, hid=hid,
                               recompute=False)

    def on_head_input_ready(self, rid: int, hid: int, recompute: bool):
        # wait until the activation/input actually lands on the head
        if self.act_loc.get(rid) != HEAD_LOC[hid]:
            self.schedule(0.1, "HEAD_INPUT_READY", rid=rid, hid=hid,
                          recompute=recompute)
            return
        r = self.requests[rid]
        hloc = HEAD_LOC[hid]
        r.head_start = self.now

        if recompute:
            # input staging buffer -> activation workspace on the same device
            self.free(hloc, INPUT_BYTES)
            self.alloc(hloc, ACT_BYTES)
            self.h_busy_until[hid] = self.now + T_STEM + T_HEAD
            self.re_stem_time += T_STEM
            activation = self.model.stem(r.x)
            out = self.model.head(activation, hid)
            self.schedule(T_STEM + T_HEAD, "HEAD_COMPLETE", rid=rid, hid=hid,
                          out=out, workspace=ACT_BYTES)
        else:
            self.h_busy_until[hid] = self.now + T_HEAD
            act = self.act_content[rid]
            if self.policy == "overwrite" and r.corrupted:
                # deliver the genuinely-wrong activation that was copied
                pass
            out = self.model.head(act, hid)
            self.schedule(T_HEAD, "HEAD_COMPLETE", rid=rid, hid=hid, out=out,
                          workspace=ACT_BYTES)

    def on_head_complete(self, rid: int, hid: int, out: list, workspace: int):
        r = self.requests[rid]
        r.complete = self.now
        hloc = HEAD_LOC[hid]
        self.free(hloc, workspace)
        r.max_abs_err = max(abs(a - b) for a, b in zip(out, r.golden))
        if r.max_abs_err > 1e-9:
            r.corrupted = True
        self.log(f"head{hid} done rid={rid} lat={r.latency:.2f} "
                 f"err={r.max_abs_err:.2e}")
        self.try_heads()

    # -------------------------------------------------------------- run loop
    def run(self) -> SimResult:
        for r in self.requests:
            self.schedule(r.arrival, "ARRIVE", rid=r.rid)
        self.schedule(self.degrade_start, "DEGRADE_ON")
        self.schedule(self.degrade_end, "DEGRADE_OFF")

        pending = {r.rid for r in self.requests}
        while self._heap:
            t, _, etype, data = heapq.heappop(self._heap)
            self.now = t

            if etype == "ARRIVE":
                rid = data["rid"]
                r = self.requests[rid]
                self.head_queues[r.head_id].append(rid)
                if self.policy == "recompute":
                    self.alloc(LOC_HOST, INPUT_BYTES)
                    self.host_inputs.add(rid)
                    self.ready[rid] = True
                    self.try_heads()
                else:
                    self.stem_queue.append(rid)
                    self.try_stem()

            elif etype in ("DEGRADE_ON", "DEGRADE_OFF"):
                self.log(f"S degraded={self.degraded()}")
                self.try_stem()

            elif etype == "STEM_COMPLETE":
                self.on_stem_complete(data["rid"])
                self.try_stem()

            elif etype == "TX_COMPLETE":
                self.on_tx_complete(data["tx"])
                self.try_bus()

            elif etype == "RTO":
                self.on_rto(data["tx"])
                self.try_bus()

            elif etype == "HEAD_INPUT_READY":
                self.on_head_input_ready(data["rid"], data["hid"],
                                         data["recompute"])
                self.try_heads()

            elif etype == "HEAD_COMPLETE":
                self.on_head_complete(data["rid"], data["hid"], data["out"],
                                      data["workspace"])
                pending.discard(data["rid"])

        leaks = sum(m.current - m.static_bytes for m in self.mem.values())
        corrupted = [r.rid for r in self.requests if r.corrupted]

        # Two accounting views:
        #  global_peak = every device that physically exists (incl. idle S
        #                under recompute)
        #  touched_peak = only locations the policy actually moves data
        #                 through; recompute never touches S, so its idle
        #                 stem weights are not charged to that decision.
        touched_locs = {LOC_H0, LOC_H1, LOC_HOST}
        if self.policy != "recompute":
            touched_locs.add(LOC_S)
        touched_peak = sum(self.mem[loc].peak for loc in touched_locs)
        return SimResult(
            policy=self.policy, requests=self.requests, memories=self.mem,
            global_peak=self.global_peak, touched_peak=touched_peak,
            bus_busy_time=self.bus_busy_time,
            horizon=self.now, total_retx=self.total_retx,
            total_overwrites=self.total_overwrites,
            backpressure_events=self.backpressure_events,
            corrupted_ids=corrupted,
            re_stem_time=self.re_stem_time, mem_timeline=self.mem_timeline,
            events_log=self.events_log, leaks=leaks)
