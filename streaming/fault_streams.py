"""Log streams built from message templates, with fault episodes injected at known positions.

Each host emits one stream. A host's stream is cut into slots; a slot may contain one fault
episode whose messages are labelled, which gives exact ground truth. `fault_hosts` receive most
episodes, which creates a host-identity shortcut on purpose (the same kind of shortcut the
early-NIDS paper probes with header fields).
"""
import numpy as np

NORMAL = [  # (template, weight)
    ("INFO GET /api/v1/items/{id} 200 {ms}ms", 30),
    ("INFO POST /api/v1/orders 201 {ms}ms", 12),
    ("INFO db query ok rows={n} {ms}ms", 20),
    ("INFO cache hit key={hex}", 14),
    ("INFO health check ok", 8),
    ("INFO worker {n} heartbeat", 8),
    ("WARN retrying request {id} attempt 1", 2),
    ("ERROR transient upstream timeout, retry succeeded", 2),   # benign, but contains keywords
    ("WARN slow response from cache {ms}ms", 1),
]
FAULTS = {
    "conn_storm": ["ERROR connection refused to db-{n}:5432", "ERROR connection pool exhausted",
                   "WARN retrying request {id} attempt {n}"],
    "oom_loop": ["WARN memory usage {pct}% of limit", "ERROR container killed: out of memory",
                 "INFO starting service pid {id}"],
    "auth_attack": ["WARN failed login user=u{n} from 10.{n}.{n}.{n}",
                    "WARN invalid token from 10.{n}.{n}.{n}"],
    "silent_stall": ["INFO worker {n} waiting on lock {hex}", "INFO queue depth {id} growing",
                     "INFO worker {n} heartbeat"],          # no error keywords at all
    "slow_degradation": None,                                # normal messages, rising latency
}
BURSTY = {"conn_storm", "auth_attack"}


def _fill(template, rng, ms_scale=1.0):
    """Fill the {...} fields of a message template with random values.

    Fields: {id} (random id), {ms} (log-normal latency multiplied by `ms_scale`), {hex}
    (8-digit hex), {pct} (90 to 99) and {n} (1 to 249).

    Args:
        template: message template text.
        rng: numpy RandomState.
        ms_scale: factor applied to the latency (rises during a slow-degradation fault).

    Returns:
        The filled-in message.
    """
    return (template.replace("{id}", str(rng.randint(1000, 99999)))
            .replace("{ms}", str(max(1, int(rng.lognormal(3.4, 0.4) * ms_scale))))
            .replace("{hex}", "%08x" % rng.randint(0, 2**31))
            .replace("{pct}", str(rng.randint(90, 100)))
            .replace("{n}", str(rng.randint(1, 250))))


def make_streams(seed, n_hosts=30, slots=10, slot_len=400, fault_hosts=(0, 1, 2, 3),
             p_fault_host=0.9, p_other=0.2):
    """Build per-host log streams from message templates, with fault episodes injected at known positions.

    Each host emits one stream cut into slots; a slot may contain one fault episode (connection
    storm, out-of-memory loop, authentication attack, silent stall or slow degradation). Hosts in
    `fault_hosts` get most episodes, which plants a host-identity shortcut on purpose.

    Args:
        seed: random seed.
        n_hosts: number of hosts.
        slots: slots per host.
        slot_len: messages per slot.
        fault_hosts: ids of hosts that receive most episodes.
        p_fault_host: chance of an episode in a slot for those hosts.
        p_other: chance of an episode in a slot for the other hosts.

    Returns:
        List with one dict per host (host id, times, message text, fault flags, episode ids,
        fault kinds, slot size and count).
    """
    rng = np.random.RandomState(seed)
    names, weights = zip(*NORMAL)
    weights = np.array(weights, float) / sum(weights)
    kinds = list(FAULTS)
    hosts, ep_counter = [], 0
    for h in range(n_hosts):
        p = p_fault_host if h in fault_hosts else p_other
        texts, ts, fault, episode, kind_of = [], [], [], [], []
        t = 0.0
        for _ in range(slots):
            onset, length, kind = None, 0, None
            if rng.rand() < p:
                onset, length = rng.randint(50, 250), rng.randint(40, 90)
                kind = kinds[rng.randint(len(kinds))]
            for i in range(slot_len):
                in_ep = onset is not None and onset <= i < onset + length
                gap = rng.exponential(1.0)
                text, scale = None, 1.0
                if in_ep:
                    pos = i - onset
                    if kind in BURSTY:
                        gap *= 0.2
                    if kind == "slow_degradation":
                        scale = 1 + min(1.0, pos / (length / 3)) * 30
                    elif rng.rand() < 0.7:
                        text = _fill(FAULTS[kind][rng.randint(len(FAULTS[kind]))], rng)
                if text is None:
                    text = _fill(names[rng.choice(len(names), p=weights)], rng, scale)
                t += gap
                texts.append(text); ts.append(t); fault.append(in_ep)
                episode.append(ep_counter if in_ep else -1)
                kind_of.append(kind if in_ep else "")
            if onset is not None:
                ep_counter += 1
        hosts.append(dict(host=h, ts=np.array(ts), text=texts, fault=np.array(fault),
                          episode=np.array(episode), kind=kind_of, slot_len=slot_len, slots=slots))
    return hosts
