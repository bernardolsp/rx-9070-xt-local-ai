"""Tier 3 spec-strict systems tasks (25 pts).

Two tasks with crisp RFC-style specs and adversarial hidden simulators:

* ``raft_lite_election`` (15 pts): deterministic Raft core driven across 30
  seeded 5-node scenarios (elections, partitions, chaos, conflict rollback and
  an explicit Figure 8 trap).
* ``incremental_build_dag`` (10 pts): content-addressed DAG build engine with
  early cutoff, exact cycle paths, deterministic wave scheduling and stale
  artifact GC.
"""
from __future__ import annotations

from pathlib import Path

from .models import TaskGrade, TaskSpec, make_grade, run_py_hidden_raw

# =============================================================================
# TASK 1: raft_lite_election (15 pts)
# =============================================================================

RAFT_README = r'''# raft_lite

A single-process, deterministic Raft core (`raft_node.py`) plus a small
discrete-event simulator (`sim.py`).

- `raft_node.py`: `RaftNode` state machine and wire dataclasses
- `sim.py`: visible simulator used by the smoke test
- `ISSUE.md`: RFC-style specification and required invariants

Run the visible test from the repository root:

    python3 -m unittest discover -s tests -t .
'''

RAFT_PYPROJECT = r'''[project]
name = "raft-lite"
version = "0.1.0"
requires-python = ">=3.10"

[tool.pytest.ini_options]
testpaths = ["tests"]
'''

RAFT_SIM = r'''"""Basic deterministic discrete-event simulator for RaftNode (visible harness)."""
from __future__ import annotations

import heapq
import random

from raft_node import RaftNode


class Cluster:
    def __init__(
        self,
        n: int = 5,
        seed: int = 1,
        heartbeat_ms: int = 250,
        step_ms: int = 25,
        latency_ms: int = 15,
        jitter_ms: int = 40,
        drop: float = 0.0,
        duplicate: float = 0.0,
        timeouts: list[int] | None = None,
        block: set[tuple[str, str]] | None = None,
    ):
        self.rng = random.Random(seed)
        self.step_ms = step_ms
        self.heartbeat_ms = heartbeat_ms
        self.latency_ms = latency_ms
        self.jitter_ms = jitter_ms
        self.drop = drop
        self.duplicate = duplicate
        self.ids = [f"n{i}" for i in range(n)]
        if timeouts is None:
            timeouts = [self.rng.randint(1000, 1800) for _ in self.ids]
        self.nodes = {
            nid: RaftNode(
                nid,
                [x for x in self.ids if x != nid],
                election_timeout_ms=timeouts[i],
                heartbeat_ms=heartbeat_ms,
            )
            for i, nid in enumerate(self.ids)
        }
        self.now = 0
        self._seq = 0
        self._queue: list[tuple[int, int, str, str, object]] = []
        self.blocked: set[frozenset[str]] = set()
        for a, b in block or set():
            self.blocked.add(frozenset((a, b)))

    def _is_blocked(self, a: str, b: str) -> bool:
        return frozenset((a, b)) in self.blocked

    def _push(self, ready: int, sender: str, receiver: str, msg) -> None:
        self._seq += 1
        heapq.heappush(self._queue, (ready, self._seq, sender, receiver, msg))

    def _send(self, sender: str, receiver: str, msg) -> None:
        if sender == receiver:
            return
        if self._is_blocked(sender, receiver):
            return
        if self.drop and self.rng.random() < self.drop:
            return
        delay = self.latency_ms + self.rng.randint(0, self.jitter_ms)
        self._push(self.now + delay, sender, receiver, msg)
        if self.duplicate and self.rng.random() < self.duplicate:
            self._push(self.now + delay + self.rng.randint(5, 30), sender, receiver, msg)

    def _route(self, sender: str, messages) -> None:
        for receiver, msg in messages:
            self._send(sender, receiver, msg)

    def step(self) -> None:
        for nid in self.ids:
            self._route(nid, self.nodes[nid].tick(self.now))
        while self._queue and self._queue[0][0] <= self.now:
            _ready, _seq, sender, receiver, msg = heapq.heappop(self._queue)
            if self._is_blocked(sender, receiver):
                continue
            self._route(receiver, self.nodes[receiver].receive(sender, msg, self.now))
        self.now += self.step_ms

    def run(self, duration_ms: int) -> None:
        end = self.now + duration_ms
        while self.now < end:
            self.step()

    def run_until(self, predicate, max_ms: int = 5000) -> bool:
        end = self.now + max_ms
        while self.now < end:
            if predicate(self):
                return True
            self.step()
        return bool(predicate(self))

    def leaders(self) -> list[str]:
        return [nid for nid in self.ids if self.nodes[nid].role == "leader"]

    def isolate(self, *node_ids: str) -> None:
        isolated = set(node_ids)
        for a in isolated:
            for b in self.ids:
                if a != b:
                    self.blocked.add(frozenset((a, b)))

    def heal(self) -> None:
        self.blocked.clear()


def elect(seed: int = 1, timeout_ms: int = 5000) -> Cluster:
    """Convenience helper: run a fresh 5-node cluster until one leader appears."""
    cluster = Cluster(seed=seed)
    if not cluster.run_until(lambda c: len(c.leaders()) == 1, timeout_ms):
        raise RuntimeError(f"no leader elected within {timeout_ms}ms: {cluster.leaders()}")
    return cluster
'''

RAFT_SMOKE = r'''"""Visible smoke test for raft_lite: one happy-path election."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim import Cluster


class RaftSmokeTest(unittest.TestCase):
    def test_happy_path_election(self):
        cluster = Cluster(n=5, seed=7, timeouts=[1000, 1400, 1800, 2200, 2600])
        cluster.run(1500)
        leaders = cluster.leaders()
        self.assertEqual(len(leaders), 1, leaders)
        leader = cluster.nodes[leaders[0]]
        self.assertEqual(leader.current_term, 1)
        self.assertEqual(leader.leader_id, leader.node_id)
        for node in cluster.nodes.values():
            self.assertEqual(node.current_term, 1)


if __name__ == "__main__":
    unittest.main()
'''

RAFT_STARTER = r'''"""Raft node skeleton.

Implement RaftNode according to ISSUE.md.  The dataclasses below are the fixed
wire contract used by sim.py and the tests.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class LogEntry:
    term: int
    index: int
    command: str


@dataclass(frozen=True)
class RequestVote:
    term: int
    candidate_id: str
    last_log_index: int
    last_log_term: int


@dataclass(frozen=True)
class RequestVoteResp:
    term: int
    vote_granted: bool


@dataclass(frozen=True)
class AppendEntries:
    term: int
    leader_id: str
    prev_log_index: int
    prev_log_term: int
    entries: tuple[LogEntry, ...]
    leader_commit: int


@dataclass(frozen=True)
class AppendEntriesResp:
    term: int
    success: bool
    match_index: int = 0
    conflict_index: int = 0
    conflict_term: int = 0


class NotLeaderError(Exception):
    def __init__(self, leader_id: str | None = None):
        super().__init__(f"not leader (known leader: {leader_id})")
        self.leader_id = leader_id


class RaftNode:
    def __init__(
        self,
        node_id: str,
        peers: Iterable[str] | None = None,
        election_timeout_ms: int = 1500,
        heartbeat_ms: int = 300,
    ):
        self.node_id = node_id
        self.peers = sorted(p for p in (peers or []) if p != node_id)
        self.election_timeout_ms = int(election_timeout_ms)
        self.heartbeat_ms = int(heartbeat_ms)
        self.current_term = 0
        self.voted_for: str | None = None
        self.role = "follower"
        self.leader_id: str | None = None
        self.log: list[LogEntry] = []
        self.commit_index = 0
        self.last_applied = 0
        self.next_index: dict[str, int] = {}
        self.match_index: dict[str, int] = {}

    def tick(self, now_ms: int) -> list[tuple[str, object]]:
        """Advance logical time; return outgoing (peer_id, message) pairs."""
        raise NotImplementedError("RaftNode.tick is not implemented")

    def receive(self, sender: str, msg: object, now_ms: int) -> list[tuple[str, object]]:
        """Process one incoming RPC; return outgoing (peer_id, message) pairs."""
        raise NotImplementedError("RaftNode.receive is not implemented")

    def propose(self, command: str, now_ms: int = 0) -> list[tuple[str, object]]:
        """Append a client command when leader; return replication messages."""
        raise NotImplementedError("RaftNode.propose is not implemented")
'''

RAFT_ORACLE = r'''"""Deterministic single-process Raft core (see ISSUE.md for the contract)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class LogEntry:
    term: int
    index: int
    command: str


@dataclass(frozen=True)
class RequestVote:
    term: int
    candidate_id: str
    last_log_index: int
    last_log_term: int


@dataclass(frozen=True)
class RequestVoteResp:
    term: int
    vote_granted: bool


@dataclass(frozen=True)
class AppendEntries:
    term: int
    leader_id: str
    prev_log_index: int
    prev_log_term: int
    entries: tuple[LogEntry, ...]
    leader_commit: int


@dataclass(frozen=True)
class AppendEntriesResp:
    term: int
    success: bool
    match_index: int = 0
    conflict_index: int = 0
    conflict_term: int = 0


class NotLeaderError(Exception):
    def __init__(self, leader_id: str | None = None):
        super().__init__(f"not leader (known leader: {leader_id})")
        self.leader_id = leader_id


class RaftNode:
    """Raft §5 state machine with the §5.4.2 (Figure 8) commit restriction."""

    def __init__(
        self,
        node_id: str,
        peers: Iterable[str] | None = None,
        election_timeout_ms: int = 1500,
        heartbeat_ms: int = 300,
    ):
        self.node_id = node_id
        self.peers = sorted(p for p in (peers or []) if p != node_id)
        self.election_timeout_ms = int(election_timeout_ms)
        self.heartbeat_ms = int(heartbeat_ms)
        self.current_term = 0
        self.voted_for: str | None = None
        self.role = "follower"
        self.leader_id: str | None = None
        self.log: list[LogEntry] = []
        self.commit_index = 0
        self.last_applied = 0
        self.next_index: dict[str, int] = {}
        self.match_index: dict[str, int] = {}
        self._votes: set[str] = set()
        self._now_ms = 0
        self._last_contact_ms = 0
        self._last_heartbeat_ms = 0

    # ------------------------------------------------------------------ helpers
    def last_log_index(self) -> int:
        return self.log[-1].index if self.log else 0

    def last_log_term(self) -> int:
        return self.log[-1].term if self.log else 0

    def term_at(self, index: int) -> int | None:
        if index <= 0:
            return 0
        if index > len(self.log):
            return None
        return self.log[index - 1].term

    def entry_at(self, index: int) -> LogEntry | None:
        if 1 <= index <= len(self.log):
            return self.log[index - 1]
        return None

    def committed_commands(self) -> list[str]:
        return [e.command for e in self.log if e.index <= self.commit_index]

    def _majority(self) -> int:
        return (len(self.peers) + 1) // 2 + 1

    # --------------------------------------------------------------------- core
    def tick(self, now_ms: int) -> list[tuple[str, object]]:
        now_ms = int(now_ms)
        self._now_ms = now_ms
        if self.role == "leader":
            if now_ms - self._last_heartbeat_ms >= self.heartbeat_ms:
                self._last_heartbeat_ms = now_ms
                return [(p, self._append_for(p)) for p in self.peers]
            return []
        if now_ms - self._last_contact_ms >= self.election_timeout_ms:
            return self._start_election(now_ms)
        return []

    def propose(self, command: str, now_ms: int = 0) -> list[tuple[str, object]]:
        if self.role != "leader":
            raise NotLeaderError(self.leader_id)
        self._now_ms = int(now_ms)
        index = self.last_log_index() + 1
        self.log.append(LogEntry(self.current_term, index, command))
        self.next_index[self.node_id] = index + 1
        self.match_index[self.node_id] = index
        messages = [(p, self._append_for(p)) for p in self.peers]
        messages.extend(self._advance_commit())
        return messages

    def receive(self, sender: str, msg: object, now_ms: int) -> list[tuple[str, object]]:
        now_ms = int(now_ms)
        self._now_ms = now_ms
        if sender == self.node_id:
            return []
        if isinstance(msg, RequestVote):
            return self._on_request_vote(sender, msg, now_ms)
        if isinstance(msg, RequestVoteResp):
            return self._on_request_vote_resp(sender, msg, now_ms)
        if isinstance(msg, AppendEntries):
            return self._on_append_entries(sender, msg, now_ms)
        if isinstance(msg, AppendEntriesResp):
            return self._on_append_entries_resp(sender, msg, now_ms)
        raise TypeError(f"unsupported message type: {type(msg).__name__}")

    # ---------------------------------------------------------------- elections
    def _step_down(self, term: int) -> None:
        self.current_term = int(term)
        self.voted_for = None
        self.role = "follower"
        self.leader_id = None
        self._votes = set()
        self.next_index = {}
        self.match_index = {}

    def _start_election(self, now_ms: int) -> list[tuple[str, object]]:
        self.current_term += 1
        self.role = "candidate"
        self.voted_for = self.node_id
        self.leader_id = None
        self._votes = {self.node_id}
        self._last_contact_ms = now_ms
        if len(self._votes) >= self._majority():
            return self._become_leader(now_ms)
        msg = RequestVote(
            self.current_term, self.node_id, self.last_log_index(), self.last_log_term()
        )
        return [(p, msg) for p in self.peers]

    def _become_leader(self, now_ms: int) -> list[tuple[str, object]]:
        self.role = "leader"
        self.leader_id = self.node_id
        self._votes = set()
        self.next_index = {p: self.last_log_index() + 1 for p in self.peers}
        self.match_index = {p: 0 for p in self.peers}
        self._last_heartbeat_ms = now_ms
        return [(p, self._append_for(p)) for p in self.peers]

    def _on_request_vote(self, sender: str, msg: RequestVote, now_ms: int) -> list[tuple[str, object]]:
        if msg.term < self.current_term:
            return [(sender, RequestVoteResp(self.current_term, False))]
        if msg.term > self.current_term:
            self._step_down(msg.term)
        last_term = self.last_log_term()
        last_index = self.last_log_index()
        up_to_date = (msg.last_log_term > last_term) or (
            msg.last_log_term == last_term and msg.last_log_index >= last_index
        )
        can_vote = self.voted_for is None or self.voted_for == msg.candidate_id
        granted = bool(can_vote and up_to_date)
        if granted:
            self.voted_for = msg.candidate_id
            self._last_contact_ms = now_ms
        return [(sender, RequestVoteResp(self.current_term, granted))]

    def _on_request_vote_resp(
        self, sender: str, msg: RequestVoteResp, now_ms: int
    ) -> list[tuple[str, object]]:
        if sender not in self.peers:
            return []
        if msg.term > self.current_term:
            self._step_down(msg.term)
            self._last_contact_ms = now_ms
            return []
        if self.role != "candidate" or msg.term != self.current_term:
            return []
        if not msg.vote_granted:
            return []
        self._votes.add(sender)
        if len(self._votes) >= self._majority():
            return self._become_leader(now_ms)
        return []

    # ---------------------------------------------------------------- replication
    def _append_for(self, peer: str) -> AppendEntries:
        nxt = self.next_index.get(peer, self.last_log_index() + 1)
        nxt = max(1, min(int(nxt), self.last_log_index() + 1))
        prev_index = nxt - 1
        prev_term = self.term_at(prev_index) or 0
        entries = tuple(self.log[prev_index:])
        return AppendEntries(
            self.current_term, self.node_id, prev_index, prev_term, entries, self.commit_index
        )

    def _on_append_entries(
        self, sender: str, msg: AppendEntries, now_ms: int
    ) -> list[tuple[str, object]]:
        if msg.term < self.current_term:
            return [(sender, AppendEntriesResp(self.current_term, False, 0, self.last_log_index() + 1, 0))]
        if msg.term > self.current_term:
            self._step_down(msg.term)
        self.role = "follower"
        self.leader_id = msg.leader_id
        self._last_contact_ms = now_ms
        prev_index = int(msg.prev_log_index)
        if prev_index < 0:
            return [(sender, AppendEntriesResp(self.current_term, False, 0, 1, 0))]
        if prev_index > self.last_log_index():
            return [(sender, AppendEntriesResp(self.current_term, False, 0, self.last_log_index() + 1, 0))]
        local_prev_term = self.term_at(prev_index) or 0
        if local_prev_term != msg.prev_log_term:
            conflict_term = local_prev_term
            idx = prev_index
            while idx > 1 and (self.term_at(idx - 1) or 0) == conflict_term:
                idx -= 1
            return [(sender, AppendEntriesResp(self.current_term, False, 0, idx, conflict_term))]
        entries = tuple(msg.entries)
        next_index = prev_index + 1
        for entry in entries:
            if entry.index != next_index:
                break
            if next_index <= self.last_log_index():
                existing = self.log[next_index - 1]
                if existing.term != entry.term:
                    if next_index <= self.commit_index:
                        return [
                            (sender, AppendEntriesResp(self.current_term, False, 0, self.commit_index + 1, 0))
                        ]
                    del self.log[next_index - 1:]
                    self.log.append(entry)
                # Same index and term: Log Matching guarantees identical entries.
            else:
                self.log.append(entry)
            next_index += 1
        match_index = prev_index + len(entries)
        if msg.leader_commit > self.commit_index:
            self.commit_index = min(int(msg.leader_commit), match_index)
        return [(sender, AppendEntriesResp(self.current_term, True, match_index))]

    def _on_append_entries_resp(
        self, sender: str, msg: AppendEntriesResp, now_ms: int
    ) -> list[tuple[str, object]]:
        if sender not in self.peers:
            return []
        if msg.term > self.current_term:
            self._step_down(msg.term)
            self._last_contact_ms = now_ms
            return []
        if self.role != "leader" or msg.term != self.current_term:
            return []
        if msg.success:
            matched = max(0, min(int(msg.match_index), self.last_log_index()))
            if matched > self.match_index.get(sender, 0):
                self.match_index[sender] = matched
            nxt = max(self.next_index.get(sender, 1), self.match_index.get(sender, 0) + 1)
            self.next_index[sender] = min(nxt, self.last_log_index() + 1)
            return self._advance_commit()
        prev_next = self.next_index.get(sender, self.last_log_index() + 1)
        hint = int(msg.conflict_index or 0)
        if 1 <= hint < prev_next:
            new_next = hint
        else:
            new_next = prev_next - 1
        self.next_index[sender] = max(1, new_next)
        return [(sender, self._append_for(sender))]

    def _advance_commit(self) -> list[tuple[str, object]]:
        """Advance commit_index only for entries from the current term (Figure 8)."""
        self.match_index[self.node_id] = self.last_log_index()
        majority = self._majority()
        new_commit = self.commit_index
        for n in range(self.last_log_index(), self.commit_index, -1):
            if self.term_at(n) != self.current_term:
                break
            replicated = 1 + sum(1 for p in self.peers if self.match_index.get(p, 0) >= n)
            if replicated >= majority:
                new_commit = n
                break
        if new_commit > self.commit_index:
            self.commit_index = new_commit
            return [(p, self._append_for(p)) for p in self.peers]
        return []
'''

RAFT_ISSUE = r'''# RFC: raft_lite — deterministic Raft election and log replication core

## Status

Draft, implementation required. This repository ships a single-process,
deterministic Raft core (`raft_node.py`) and a small discrete-event simulator
(`sim.py`). There are no sockets, threads, timers, or wall-clock calls inside
`RaftNode`: the simulator drives logical time and delivers messages.

## Scope

Implement the `RaftNode` state machine in `raft_node.py` following the Raft
paper (§5, Figure 2, and §5.4.2 "Figure 8"). The dataclasses
`LogEntry`, `RequestVote`, `RequestVoteResp`, `AppendEntries`,
`AppendEntriesResp` and the exception `NotLeaderError` are the frozen wire
contract; do not change their fields.  Standard library only.

## Determinism and purity

* `RaftNode` must not call `time`, `random`, spawn threads, or perform I/O.
* Every decision depends only on `now_ms`, received messages, and node state.
* Outgoing messages are returned as `list[tuple[str, Message]]`
  (`(receiver_node_id, message)`); the node never delivers them itself.
* A node ignores messages whose sender is itself, and ignores vote replies
  from IDs that are not in `self.peers`.
* Duplicate, reordered, and lost messages are normal. Repeated RPCs and repeated
  replies must be safe: vote bookkeeping must be a set of distinct voter IDs.

## State

`RaftNode(node_id, peers=None, election_timeout_ms=1500, heartbeat_ms=300)`

Public attributes (read by the simulator and tests):

* `node_id: str`, `peers: list[str]` (sorted, excluding self)
* `current_term: int`, `voted_for: str | None`
* `role: str` — `"follower"`, `"candidate"` or `"leader"`
* `leader_id: str | None` — known leader (`self.node_id` while leader)
* `log: list[LogEntry]` — contiguous 1-based indices starting at 1; index `0`
  means the empty prefix with term `0`. Entry terms are non-decreasing by index.
* `commit_index: int`, `last_applied: int`
* `next_index: dict[str, int]`, `match_index: dict[str, int]`

Initial state: `current_term = 0`, `voted_for = None`, follower, empty log,
`commit_index = 0`, election timer started at logical time `0`. Therefore the
first `tick(now_ms)` with `now_ms >= election_timeout_ms` starts an election.

Convenience helpers (recommended): `last_log_index()`, `last_log_term()`,
`term_at(index)`, `entry_at(index)`, `committed_commands()`.

## RPCs

All RPCs carry `term`. Terms increase monotonically. A node that sees a term
higher than `current_term` in any request or response **steps down**: set
`current_term`, clear `voted_for`, become `"follower"`, clear `leader_id` and
any candidate vote bookkeeping. A leader that observes a higher term in a
response must step down too (stale leader step-down).

### `RequestVote(term, candidate_id, last_log_index, last_log_term)`

* Reply `RequestVoteResp(current_term, False)` if `term < current_term`.
* If `term > current_term`, step down first.
* Grant iff (a) this node has not voted in this term, or already voted for
  `candidate_id`, and (b) the candidate's log is at least as up-to-date: higher
  `last_log_term`, or equal term with `last_log_index >= self.last_log_index()`.
* On grant: set `voted_for = candidate_id` and reset the election timer
  (record `now_ms` as last contact). Reply with the (possibly updated) term.
* A leader/candidate in the same term has already voted for itself, so it
  rejects other candidates in that term.

### `RequestVoteResp(term, vote_granted)`

* Higher term: step down, reset election timer, ignore.
* If this node is a candidate in the same term and `vote_granted` is true, add
  the sender to a **set** of voters (including self). On reaching a strict
  majority of `len(peers) + 1`, become leader.
* Becoming leader initializes `next_index[p] = last_log_index() + 1` and
  `match_index[p] = 0` for every peer, sets `leader_id = self.node_id`,
  resets the heartbeat clock, and immediately sends `AppendEntries` to all
  peers. **A new leader must not append a no-op entry automatically.**

### `AppendEntries(term, leader_id, prev_log_index, prev_log_term, entries, leader_commit)`

* `term < current_term`: reply `AppendEntriesResp(current_term, False, ...)`
  without changing state.
* `term >= current_term`: become/remain follower, set `leader_id = sender`,
  reset the election timer. (A candidate receiving AppendEntries for the same
  term steps down.)
* Log consistency check:
  * If `prev_log_index > last_log_index()`: reply failure with
    `conflict_index = last_log_index() + 1`.
  * If `prev_log_index > 0` and `term_at(prev_log_index) != prev_log_term`:
    reply failure with `conflict_index` = first index of the conflicting term
    and `conflict_term` = that term.
* On a matching prefix: for each incoming entry in order, if an existing entry
  at that index has a different term, delete it and the rest of the suffix and
  append the new entry; entries beyond the local end are appended. Entries at
  the same index and term are assumed identical (Log Matching) and need not be
  rewritten. **Never truncate an entry at or below `commit_index`**; if a
  malformed RPC would require that, reply failure instead.
* `commit_index = min(leader_commit, prev_log_index + len(entries))` when that
  value is larger than the current `commit_index`.
* Reply `AppendEntriesResp(current_term, True, match_index=prev_log_index +
  len(entries))`.

### `AppendEntriesResp(term, success, match_index, conflict_index, conflict_term)`

* Higher term: step down (stale leader) and reset the election timer.
* Ignore unless this node is leader in the response's term.
* Success: update `match_index[peer] = max(match_index, resp.match_index)`
  (clamped to this leader's last log index) and
  `next_index[peer] = max(next_index, match_index + 1)` (clamped to
  `last_log_index() + 1`), then attempt to advance the commit index.
* Failure: move `next_index[peer]` back to `conflict_index` when
  `1 <= conflict_index < next_index`, otherwise decrement by one (floor `1`),
  and immediately return a retry `AppendEntries` for that peer.

## Commitment — the Figure 8 rule

A leader advances `commit_index` to the largest index `N` greater than the
current `commit_index` such that:

1. `term_at(N) == current_term` (the entry was created in the leader's current
   term), and
2. the entry is stored on a majority of the cluster, counting the leader and
   each distinct peer with `match_index[peer] >= N`.

An entry from an **earlier term must never be committed directly**, even when
it is stored on a majority. It becomes committed only indirectly, once an entry
from the leader's current term at a higher index is replicated to a majority.
This is the Figure 8 restriction from §5.4.2. `commit_index` never decreases.

When `commit_index` advances, immediately send updated `AppendEntries`
(carrying the new `leader_commit`) to all peers so followers learn of the commit.

## Timers and heartbeats

* `tick(now_ms)`:
  * Leader: if `now_ms - last_heartbeat >= heartbeat_ms`, update the heartbeat
    timestamp and return `AppendEntries` to every peer (carrying whatever each
    peer is missing per `next_index`); otherwise return `[]`.
  * Follower/candidate: if `now_ms - last_contact >= election_timeout_ms`,
    start an election: increment `current_term`, become candidate, set
    `voted_for = self.node_id`, reset the election timer to `now_ms`, set the
    voter set to `{self.node_id}`. If that is already a majority (single-node
    cluster), become leader; otherwise send `RequestVote` with the last log
    index and term to every peer. If the timeout has not elapsed, return `[]`.
* Election timer is reset by: granting a `RequestVote`, receiving valid
  `AppendEntries` for the current or a newer term, becoming a candidate, or
  stepping down after seeing a higher term in a response.
* A candidate that times out again starts a new election in a new term. A
  leader never times out.

## Client proposals

`propose(command, now_ms=0) -> list[tuple[str, Message]]`

* If not leader, raise `NotLeaderError(leader_id)`.
* Otherwise append `LogEntry(term=current_term, index=last_log_index()+1,
  command=command)`, send `AppendEntries` to every peer, and attempt to
  advance the commit index (a single-node leader commits immediately).

## Required safety properties (checked after every simulator step)

1. **Election Safety**: at most one leader exists per term.
2. **Log Matching**: if two logs contain an entry with the same index and term,
   then every preceding entry is identical in both logs.
3. **Leader Completeness**: every entry committed in a prior term is present in
   the log of every newly elected leader.
4. **State Machine Safety**: a committed index never changes its term or
   command, and `commit_index` never decreases.
5. **Figure 8**: an old-term entry replicated on a majority is not committed
   until a current-term entry is committed.

## Simulator and tests

`sim.py` provides a minimal deterministic simulator (`Cluster`) for local
experiments. The visible smoke test only checks one happy-path election:

    python3 -m unittest discover -s tests -t .

The hidden acceptance suite uses its own discrete-event simulator and drives 30
seeded 5-node scenarios: normal elections, forced split votes, partitions and
heal, stale-leader step-down, packet drop/duplicate/reordering, log conflict
rollback, and explicit Figure 8 traps. It inspects the public attributes above
and calls `tick`, `receive` and `propose` directly.

## Out of scope

* Snapshotting, membership changes, client sessions, persistence.
* Any real-time behaviour, threads, networking, or randomness inside `RaftNode`.
'''

RAFT_CHECK_NAMES = [
    "normal_and_split_vote_elections",
    "partition_and_heal_stale_leader",
    "log_conflict_rollback",
    "figure8_commit_rule",
    "network_chaos_invariants",
]

RAFT_HARNESS = r'''
import heapq
import json
import random

from raft_node import (
    AppendEntries,
    AppendEntriesResp,
    LogEntry,
    NotLeaderError,
    RaftNode,
    RequestVote,
    RequestVoteResp,
)

STEP_MS = 25
HEARTBEAT_MS = 250
IDS = ["n0", "n1", "n2", "n3", "n4"]


class Cluster:
    """Deterministic discrete-event simulator used by all hidden scenarios."""

    def __init__(
        self,
        seed,
        n=5,
        timeouts=None,
        heartbeat_ms=HEARTBEAT_MS,
        step_ms=STEP_MS,
        drop=0.0,
        duplicate=0.0,
        latency_ms=10,
        jitter_ms=50,
    ):
        self.seed = seed
        self.rng = random.Random(seed)
        self.ids = ["n%d" % i for i in range(n)]
        self.step_ms = step_ms
        self.heartbeat_ms = heartbeat_ms
        self.drop = drop
        self.duplicate = duplicate
        self.latency_ms = latency_ms
        self.jitter_ms = jitter_ms
        if timeouts is None:
            timeouts = [self.rng.randint(1000, 1800) for _ in self.ids]
        self.nodes = {}
        for i, nid in enumerate(self.ids):
            self.nodes[nid] = RaftNode(
                nid,
                [x for x in self.ids if x != nid],
                election_timeout_ms=timeouts[i],
                heartbeat_ms=heartbeat_ms,
            )
        self.now = 0
        self.seq = 0
        self.queue = []
        self.blocked = set()
        self.delay_fn = None
        self.leaders_by_term = {}
        self.committed = {}
        self._was_leader = {}
        self._last_commit = {nid: 0 for nid in self.ids}
        self.snapshots = 0

    # ------------------------------------------------------------- network model
    def isolate(self, *node_ids):
        isolated = set(node_ids)
        for a in isolated:
            for b in self.ids:
                if a != b:
                    self.blocked.add(frozenset((a, b)))

    def block_pair(self, a, b):
        self.blocked.add(frozenset((a, b)))

    def heal(self):
        self.blocked.clear()

    def _is_blocked(self, a, b):
        return frozenset((a, b)) in self.blocked

    def _push(self, ready, sender, receiver, msg):
        self.seq += 1
        heapq.heappush(self.queue, (int(ready), self.seq, sender, receiver, msg))

    def send(self, sender, receiver, msg):
        if sender == receiver or receiver not in self.nodes:
            return
        if self._is_blocked(sender, receiver):
            return
        if self.drop and self.rng.random() < self.drop:
            return
        delay = self.latency_ms + int(self.rng.random() * self.jitter_ms)
        if self.delay_fn is not None:
            delay += int(self.delay_fn(sender, receiver, msg, self.now) or 0)
        self._push(self.now + delay, sender, receiver, msg)
        if self.duplicate and self.rng.random() < self.duplicate:
            self._push(self.now + delay + self.rng.randint(5, 40), sender, receiver, msg)

    def route(self, sender, out):
        assert isinstance(out, list), "node must return a list of (peer, message) pairs, got %r" % (type(out).__name__,)
        for item in out:
            assert isinstance(item, tuple) and len(item) == 2, "malformed outgoing message: %r" % (item,)
            receiver, msg = item
            self.send(sender, receiver, msg)

    def step(self):
        committed_snapshot = dict(self.committed)
        for nid in self.ids:
            self.route(nid, self.nodes[nid].tick(self.now))
        while self.queue and self.queue[0][0] <= self.now:
            _ready, _seq, sender, receiver, msg = heapq.heappop(self.queue)
            if self._is_blocked(sender, receiver):
                continue
            self.route(receiver, self.nodes[receiver].receive(sender, msg, self.now))
        self.check_invariants(committed_snapshot)
        self.now += self.step_ms

    def run(self, duration_ms):
        end = self.now + duration_ms
        while self.now < end:
            self.step()

    def run_until(self, predicate, max_ms):
        deadline = self.now + max_ms
        while self.now < deadline:
            if predicate(self):
                return True
            self.step()
        return bool(predicate(self))

    def leaders(self):
        return [nid for nid in self.ids if self.nodes[nid].role == "leader"]

    def leader_node(self):
        ls = self.leaders()
        if len(ls) != 1:
            raise AssertionError("expected exactly one leader, found %r" % (ls,))
        return self.nodes[ls[0]]

    # ---------------------------------------------------------------- invariants
    def check_invariants(self, committed_snapshot):
        self.snapshots += 1
        for nid in self.ids:
            node = self.nodes[nid]
            assert node.role in ("follower", "candidate", "leader"), (nid, node.role)
            assert node.commit_index >= self._last_commit[nid], ("commit_index went backwards", nid, node.commit_index, self._last_commit[nid])
            self._last_commit[nid] = node.commit_index
            assert 0 <= node.commit_index <= len(node.log), (
                "commit_index out of range", nid, node.commit_index, len(node.log),
            )
            prev_term = 0
            for pos, entry in enumerate(node.log, start=1):
                assert isinstance(entry, LogEntry), (nid, "log entry is not LogEntry", type(entry).__name__)
                assert entry.index == pos, ("log index gap", nid, entry.index, pos)
                assert entry.term >= prev_term, ("log terms must be non-decreasing", nid, entry.index, entry.term, prev_term)
                prev_term = entry.term
            if node.role == "leader":
                assert node.leader_id == node.node_id, ("leader_id mismatch", nid, node.leader_id)
                assert node.current_term >= 1, (nid, "leader in term 0")
                term_leaders = self.leaders_by_term.setdefault(node.current_term, set())
                term_leaders.add(nid)
                assert len(term_leaders) == 1, (
                    "Election Safety violated: multiple leaders in term %d: %r" % (node.current_term, sorted(term_leaders))
                )
                if not self._was_leader.get(nid, False):
                    # Leader Completeness: a newly elected leader must have every
                    # entry that was already committed before this step.
                    for idx, want in committed_snapshot.items():
                        assert idx <= len(node.log), (
                            "Leader Completeness violated: new leader %s missing committed index %d" % (nid, idx)
                        )
                        got = node.log[idx - 1]
                        assert (got.term, got.command) == want, (
                            "Leader Completeness violated: new leader %s has %r at index %d, committed %r"
                            % (nid, (got.term, got.command), idx, want)
                        )
            self._was_leader[nid] = (node.role == "leader")
            for entry in node.log[: node.commit_index]:
                cur = (entry.term, entry.command)
                prev = self.committed.get(entry.index)
                if prev is None:
                    self.committed[entry.index] = cur
                else:
                    assert prev == cur, (
                        "State Machine Safety violated at index %d: %r then %r" % (entry.index, prev, cur)
                    )
        # Log Matching across every pair of nodes.
        for ai in range(len(self.ids)):
            log_a = self.nodes[self.ids[ai]].log
            for bi in range(ai + 1, len(self.ids)):
                log_b = self.nodes[self.ids[bi]].log
                common = min(len(log_a), len(log_b))
                for idx in range(1, common + 1):
                    if log_a[idx - 1].term == log_b[idx - 1].term:
                        pa = [(e.term, e.command) for e in log_a[:idx]]
                        pb = [(e.term, e.command) for e in log_b[:idx]]
                        assert pa == pb, (
                            "Log Matching violated between %s and %s at index %d"
                            % (self.ids[ai], self.ids[bi], idx)
                        )


def _committed_commands(node):
    return [e.command for e in node.log if e.index <= node.commit_index]


def _logs_equal(cluster):
    base = [(e.term, e.command) for e in cluster.nodes[cluster.ids[0]].log]
    for nid in cluster.ids[1:]:
        if [(e.term, e.command) for e in cluster.nodes[nid].log] != base:
            return False
    return True


# ---------------------------------------------------------------------------
# Scenario group 1: normal elections, mild reorder, forced split vote (7 seeds)
# ---------------------------------------------------------------------------

def _normal_election_case(seed):
    c = Cluster(seed=seed)
    ok = c.run_until(lambda cl: len(cl.leaders()) == 1, 5000)
    assert ok, "no single leader elected for seed %d (leaders=%r)" % (seed, c.leaders())
    c.run(1200)
    leaders = c.leaders()
    assert len(leaders) == 1, ("leader churn after election", seed, leaders)
    leader = c.nodes[leaders[0]]
    for nid, node in c.nodes.items():
        assert node.current_term == leader.current_term, ("term divergence", seed, nid, node.current_term, leader.current_term)
        assert node.leader_id == leader.node_id, ("leader_id divergence", seed, nid, node.leader_id, leader.node_id)
    out = leader.propose("cmd-%d" % seed, c.now)
    assert out, "propose returned no replication messages"
    assert c.run_until(lambda cl: leader.commit_index >= 1, 2500), "proposal was not committed"
    c.run(800)
    for nid, node in c.nodes.items():
        assert _committed_commands(node) == ["cmd-%d" % seed], ("commit divergence", seed, nid, _committed_commands(node))
    assert len(c.leaders()) == 1


def _mild_reorder_case(seed):
    c = Cluster(seed=seed, drop=0.04, duplicate=0.05, jitter_ms=70)
    assert c.run_until(lambda cl: len(cl.leaders()) >= 1, 6000), "no leader under mild reorder (seed %d)" % seed
    c.run(400)
    leaders = c.leaders()
    assert len(leaders) == 1, ("expected a single stable leader", seed, leaders)
    leader = c.nodes[leaders[0]]
    leader.propose("mild-%d" % seed, c.now)
    assert c.run_until(lambda cl: leader.commit_index >= 1, 3500), "proposal not committed under mild reorder (seed %d)" % seed
    assert c.committed.get(1)[1] == "mild-%d" % seed, c.committed
    c.run(600)
    for nid, node in c.nodes.items():
        for entry in node.log[: node.commit_index]:
            assert c.committed.get(entry.index) == (entry.term, entry.command)


def _split_vote_case(seed):
    c = Cluster(seed=seed, timeouts=[1000, 1010, 1020, 1900, 1950], jitter_ms=30, latency_ms=10)

    def delay_fn(sender, receiver, msg, now):
        if isinstance(msg, RequestVote) and sender in ("n0", "n1", "n2") and now < 1100:
            if receiver == "n3":
                extra = {"n0": 0, "n1": 100, "n2": 200}.get(sender, 100)
            elif receiver == "n4":
                extra = {"n1": 0, "n0": 100, "n2": 200}.get(sender, 100)
            else:
                extra = 100
            return max(0, 1100 - now) + extra
        return 0

    c.delay_fn = delay_fn
    c.run(1800)
    assert c.leaders() == [], "split vote should not produce a leader in term 1: %r" % (c.leaders(),)
    assert 1 not in c.leaders_by_term or not c.leaders_by_term[1], c.leaders_by_term
    assert all(c.nodes[nid].current_term == 1 for nid in c.ids), [c.nodes[nid].current_term for nid in c.ids]
    c.delay_fn = None
    assert c.run_until(lambda cl: len(cl.leaders()) == 1, 4000), "split vote did not resolve with a leader"
    c.run(1500)
    leader = c.leader_node()
    assert leader.current_term >= 2, leader.current_term
    for nid, node in c.nodes.items():
        assert node.current_term == leader.current_term, ("split-vote term divergence", nid, node.current_term, leader.current_term)
        assert node.leader_id == leader.node_id, ("split-vote leader divergence", nid, node.leader_id, leader.node_id)
    assert c.committed == {}


def check_normal_and_split_vote_elections():
    for seed in (11, 12, 13, 14):
        _normal_election_case(seed)
    for seed in (15, 16):
        _mild_reorder_case(seed)
    _split_vote_case(17)
    return "normal elections, mild reorder, and forced split vote verified (7 scenarios)"


# ---------------------------------------------------------------------------
# Scenario group 2: partitions, stale leader step-down, catch-up (6 seeds)
# ---------------------------------------------------------------------------

def _partition_leader_case(seed):
    c = Cluster(seed=seed)
    assert c.run_until(lambda cl: len(cl.leaders()) == 1, 5000)
    c.run(600)
    old = c.leader_node()
    old_term = old.current_term
    old_id = old.node_id
    c.isolate(old_id)
    assert c.run_until(lambda cl: any(n.role == "leader" and n.node_id != old_id for n in cl.nodes.values()), 5000), (
        "majority did not elect a new leader after isolating old leader"
    )
    new_leader = None
    for nid in c.ids:
        if nid != old_id and c.nodes[nid].role == "leader":
            new_leader = c.nodes[nid]
            break
    assert new_leader is not None
    assert new_leader.current_term > old_term, (new_leader.current_term, old_term)
    new_leader.propose("healed-%d" % seed, c.now)
    assert c.run_until(lambda cl: new_leader.commit_index >= 1, 3000), "new leader failed to commit while old leader isolated"
    c.heal()
    settled = c.run_until(lambda cl: len(cl.leaders()) == 1 and c.nodes[old_id].role != "leader", 7000)
    assert settled, ("old leader did not step down after heal", seed, c.nodes[old_id].role, c.leaders())
    assert c.nodes[old_id].current_term >= new_leader.current_term
    assert c.run_until(lambda cl: _logs_equal(cl) and all(n.commit_index >= 1 for n in cl.nodes.values()), 5000), (
        "cluster did not converge after healing stale leader"
    )
    for nid, node in c.nodes.items():
        assert _committed_commands(node) == ["healed-%d" % seed], (seed, nid, _committed_commands(node))
    assert len(c.leaders()) == 1


def _minority_partition_case(seed):
    c = Cluster(seed=seed)
    assert c.run_until(lambda cl: len(cl.leaders()) == 1, 5000)
    c.run(600)
    leader = c.leader_node()
    others = [nid for nid in c.ids if nid != leader.node_id]
    isolated = others[:2]
    c.isolate(*isolated)
    leader.propose("split-%d" % seed, c.now)
    assert c.run_until(lambda cl: leader.commit_index >= 1, 3000), "majority failed to commit during minority partition"
    c.run(400)
    for nid in isolated:
        assert c.nodes[nid].commit_index == 0, ("isolated minority committed without majority", nid, c.nodes[nid].commit_index)
    c.heal()
    converged = c.run_until(
        lambda cl: len(cl.leaders()) == 1
        and _logs_equal(cl)
        and all(n.commit_index >= 1 for n in cl.nodes.values()),
        9000,
    )
    assert converged, (
        "cluster did not converge after minority heal (seed %d)" % seed,
        c.leaders(),
        {nid: c.nodes[nid].commit_index for nid in c.ids},
        [[(e.term, e.command) for e in c.nodes[nid].log] for nid in c.ids],
    )
    for nid in c.ids:
        assert _committed_commands(c.nodes[nid]) == ["split-%d" % seed], (seed, nid, _committed_commands(c.nodes[nid]))


def check_partition_and_heal_stale_leader():
    for seed in (21, 22, 23):
        _partition_leader_case(seed)
    for seed in (24, 25, 26):
        _minority_partition_case(seed)
    return "partition, stale-leader step-down, and minority catch-up verified (6 scenarios)"


# ---------------------------------------------------------------------------
# Scenario group 3: log conflict rollback (5 seeds)
# ---------------------------------------------------------------------------

def _conflict_rollback_case(seed):
    c = Cluster(seed=seed)
    assert c.run_until(lambda cl: len(cl.leaders()) == 1, 5000)
    c.run(600)
    old = c.leader_node()
    old_id = old.node_id
    old_term = old.current_term
    old.propose("base-%d" % seed, c.now)
    assert c.run_until(lambda cl: old.commit_index >= 1, 2500)
    c.run(900)
    assert all(_committed_commands(n) == ["base-%d" % seed] for n in c.nodes.values())

    c.isolate(old_id)
    assert old.role == "leader"
    old.propose("stale-1-%d" % seed, c.now)
    old.propose("stale-2-%d" % seed, c.now)
    assert [e.command for e in old.log] == ["base-%d" % seed, "stale-1-%d" % seed, "stale-2-%d" % seed]
    assert c.run_until(
        lambda cl: any(n.role == "leader" and n.node_id != old_id for n in cl.nodes.values()), 5000
    ), "majority did not elect a new leader during conflict scenario"
    new_leader = None
    for nid in c.ids:
        if nid != old_id and c.nodes[nid].role == "leader":
            new_leader = c.nodes[nid]
            break
    assert new_leader is not None
    assert new_leader.current_term > old_term
    new_leader.propose("real-1-%d" % seed, c.now)
    new_leader.propose("real-2-%d" % seed, c.now)
    assert c.run_until(lambda cl: new_leader.commit_index >= 3, 3500), (
        "new leader did not commit divergent entries", seed, new_leader.commit_index,
    )
    assert old.commit_index == 1, ("isolated old leader committed stale entries", seed, old.commit_index)
    c.heal()
    converged = c.run_until(
        lambda cl: len(cl.leaders()) == 1 and _logs_equal(cl) and all(n.commit_index >= 3 for n in cl.nodes.values()),
        8000,
    )
    assert converged, (
        "conflicting logs did not converge after heal (seed %d)" % seed,
        c.leaders(),
        {nid: (c.nodes[nid].commit_index, [(e.term, e.command) for e in c.nodes[nid].log]) for nid in c.ids},
    )
    expected_cmds = ["base-%d" % seed, "real-1-%d" % seed, "real-2-%d" % seed]
    for nid in c.ids:
        node = c.nodes[nid]
        cmds = [e.command for e in node.log]
        assert cmds == expected_cmds, ("stale entries were not rolled back", seed, nid, cmds)
        assert _committed_commands(node) == expected_cmds
        assert "stale-1-%d" % seed not in cmds and "stale-2-%d" % seed not in cmds
    assert old.role != "leader"


def check_log_conflict_rollback():
    for seed in (31, 32, 33, 34, 35):
        _conflict_rollback_case(seed)
    return "divergent uncommitted logs rolled back and committed prefix preserved (5 scenarios)"


# ---------------------------------------------------------------------------
# Scenario group 4: explicit Figure 8 traps (2 scripted scenarios)
# ---------------------------------------------------------------------------

def _f8_nodes(heartbeat_ms=10 ** 9):
    ids = list(IDS)
    nodes = {
        nid: RaftNode(nid, [x for x in ids if x != nid], election_timeout_ms=1000, heartbeat_ms=heartbeat_ms)
        for nid in ids
    }
    return ids, nodes


def _f8_receive(nodes, sender, receiver, msg, now):
    return nodes[receiver].receive(sender, msg, now)


def _f8_broadcast(nodes, sender, out, targets, now):
    replies = []
    for receiver, msg in out:
        assert isinstance((receiver, msg), tuple), out
        if receiver not in targets:
            continue
        for r_sender, reply in nodes[receiver].receive(sender, msg, now):
            assert r_sender == sender, ("follower replied to wrong node", receiver, r_sender)
            replies.append((receiver, reply))
    return replies


def _f8_feed(nodes, sender, replies, now):
    out = []
    for peer, reply in replies:
        out.extend(nodes[sender].receive(peer, reply, now))
    return out


def _f8_pump(nodes, sender, out, targets, now, max_rounds=20):
    pending = list(out)
    for _ in range(max_rounds):
        replies = []
        for receiver, msg in pending:
            if receiver not in targets:
                continue
            for r_sender, reply in nodes[receiver].receive(sender, msg, now):
                assert r_sender == sender, ("leader got reply from wrong target", receiver, r_sender)
                replies.append((receiver, reply))
        if not replies:
            return
        pending = []
        for peer, reply in replies:
            pending.extend(nodes[sender].receive(peer, reply, now))


def _f8_case_a():
    """Leader in term 3 carries an uncommitted term-2 entry; majority replication
    of the old entry must not advance commit_index until a term-3 entry commits."""
    ids, nodes = _f8_nodes()
    now = 1000
    out = nodes["n0"].tick(now)
    assert nodes["n0"].role == "candidate" and nodes["n0"].current_term == 1, ("n0 did not start term 1", nodes["n0"].role, nodes["n0"].current_term)
    replies = _f8_broadcast(nodes, "n0", out, set(ids), now)
    lead_msgs = _f8_feed(nodes, "n0", replies, now)
    assert nodes["n0"].role == "leader", "n0 failed to become leader in term 1"
    _f8_broadcast(nodes, "n0", lead_msgs, set(ids), now)
    out = nodes["n0"].propose("x1", now)
    _f8_pump(nodes, "n0", out, set(ids), now)
    assert nodes["n0"].commit_index == 1, nodes["n0"].commit_index
    assert all([(e.term, e.command) for e in nodes[i].log] == [(1, "x1")] for i in ids)
    assert all(nodes[i].commit_index == 1 for i in ids)

    # n2 wins term 2, appends x2 (term 2) at index 2, replicates only to n3.
    now = 2001
    out = nodes["n2"].tick(now)
    assert nodes["n2"].role == "candidate" and nodes["n2"].current_term == 2, ("n2 did not start term 2", nodes["n2"].role, nodes["n2"].current_term)
    replies = _f8_broadcast(nodes, "n2", out, {"n1", "n3", "n4"}, now)
    lead2 = _f8_feed(nodes, "n2", replies, now)
    assert nodes["n2"].role == "leader", "n2 failed to become leader in term 2"
    _f8_broadcast(nodes, "n2", lead2, {"n3"}, now)
    out = nodes["n2"].propose("x2", now)
    assert nodes["n2"].log[-1].index == 2 and nodes["n2"].log[-1].term == 2
    replies = _f8_broadcast(nodes, "n2", out, {"n3"}, now)
    _f8_feed(nodes, "n2", replies, now)
    assert nodes["n2"].commit_index == 1, "n2 committed x2 without a majority"
    assert nodes["n3"].log[-1].command == "x2"

    # n3 wins term 3 with [x1(term1), x2(term2)].  It replicates x2 to a majority
    # (n3, n0, n4, n2, n1 all end up holding x2) but must NOT commit index 2.
    now = 3002
    out = nodes["n3"].tick(now)
    assert nodes["n3"].role == "candidate" and nodes["n3"].current_term == 3, ("n3 did not start term 3", nodes["n3"].role, nodes["n3"].current_term)
    replies = _f8_broadcast(nodes, "n3", out, set(ids), now)
    lead3 = _f8_feed(nodes, "n3", replies, now)
    assert nodes["n3"].role == "leader", "n3 failed to become leader in term 3: role=%s" % nodes["n3"].role
    _f8_pump(nodes, "n3", lead3, {"n0", "n4"}, now)
    holders = sum(1 for i in ids if len(nodes[i].log) >= 2 and nodes[i].log[1].term == 2)
    assert holders >= 3, "old-term entry x2 was not replicated to a majority: %d" % holders
    assert nodes["n3"].commit_index == 1, (
        "Figure 8 violation: leader term 3 committed old-term entry x2 (commit_index=%d)" % nodes["n3"].commit_index
    )
    assert all(nodes[i].commit_index == 1 for i in ids), {i: nodes[i].commit_index for i in ids}

    # Appending x3 (term 3) and replicating it commits both x3 and x2 indirectly.
    out = nodes["n3"].propose("x3", now)
    assert nodes["n3"].log[-1].index == 3 and nodes["n3"].log[-1].term == 3
    _f8_pump(nodes, "n3", out, set(ids), now)
    assert nodes["n3"].commit_index == 3, nodes["n3"].commit_index
    expected = [(1, "x1"), (2, "x2"), (3, "x3")]
    for nid in ids:
        entries = [(e.term, e.command) for e in nodes[nid].log]
        assert entries == expected, (nid, entries)
        assert nodes[nid].commit_index == 3, (nid, nodes[nid].commit_index)
        assert _committed_commands(nodes[nid]) == ["x1", "x2", "x3"]


def _f8_case_b():
    """A term-2 leader inheriting an uncommitted term-1 entry replicated to a
    majority must not commit it until it commits an entry from term 2."""
    ids, nodes = _f8_nodes()
    now = 1000
    out = nodes["n0"].tick(now)
    replies = _f8_broadcast(nodes, "n0", out, set(ids), now)
    lead = _f8_feed(nodes, "n0", replies, now)
    assert nodes["n0"].role == "leader"
    _f8_broadcast(nodes, "n0", lead, set(ids), now)
    out = nodes["n0"].propose("a", now)
    replies = _f8_broadcast(nodes, "n0", out, {"n1"}, now)
    _f8_feed(nodes, "n0", replies, now)
    assert nodes["n0"].commit_index == 0, "entry a should not be committed on 2 of 5 nodes"
    assert nodes["n1"].log and nodes["n1"].log[0].command == "a"

    # n1 takes over in term 2.  n2, n3, n4 have empty logs and grant their votes.
    now = 2001
    out = nodes["n1"].tick(now)
    assert nodes["n1"].role == "candidate" and nodes["n1"].current_term == 2, ("n1 did not start term 2", nodes["n1"].role, nodes["n1"].current_term)
    replies = _f8_broadcast(nodes, "n1", out, {"n2", "n3", "n4"}, now)
    lead2 = _f8_feed(nodes, "n1", replies, now)
    assert nodes["n1"].role == "leader", "n1 failed to become leader in term 2: role=%s" % nodes["n1"].role
    _f8_pump(nodes, "n1", lead2, {"n2", "n3", "n4"}, now)
    holders = sum(1 for i in ids if len(nodes[i].log) >= 1 and nodes[i].log[0].term == 1)
    assert holders >= 4, "old-term entry a was not replicated widely: %d" % holders
    assert nodes["n1"].commit_index == 0, (
        "Figure 8 violation: term-2 leader committed term-1 entry a (commit_index=%d)" % nodes["n1"].commit_index
    )
    out = nodes["n1"].propose("b", now)
    _f8_pump(nodes, "n1", out, {"n2", "n3", "n4"}, now)
    assert nodes["n1"].commit_index == 2, nodes["n1"].commit_index
    for nid in ("n1", "n2", "n3", "n4"):
        assert _committed_commands(nodes[nid]) == ["a", "b"], (nid, _committed_commands(nodes[nid]))
        assert [(e.term, e.command) for e in nodes[nid].log] == [(1, "a"), (2, "b")], nid


def check_figure8_commit_rule():
    _f8_case_a()
    _f8_case_b()
    return "Figure 8 commit restriction verified in both trap scenarios"


# ---------------------------------------------------------------------------
# Scenario group 5: network chaos invariants (10 seeds)
# ---------------------------------------------------------------------------

def _chaos_case(seed):
    c = Cluster(seed=seed, drop=0.08, duplicate=0.10, jitter_ms=90, latency_ms=10)
    elected = c.run_until(lambda cl: len(cl.leaders()) >= 1, 9000)
    assert elected, "no leader elected under chaos (seed %d)" % seed
    proposed = 0
    for round_idx in range(8):
        leaders = c.leaders()
        if leaders:
            leader = max((c.nodes[nid] for nid in leaders), key=lambda n: n.current_term)
            if leader.role == "leader":
                try:
                    leader.propose("chaos-%d-%d" % (seed, round_idx), c.now)
                    proposed += 1
                except NotLeaderError:
                    pass
        end = c.now + 650
        while c.now < end:
            c.step()
    assert proposed >= 1, "never managed to propose under chaos"
    c.run(2500)
    assert c.committed, "no entry was ever committed under chaos (seed %d)" % seed
    assert any(n.commit_index > 0 for n in c.nodes.values()), "liveness failure: nobody committed"
    for nid, node in c.nodes.items():
        for entry in node.log[: node.commit_index]:
            assert c.committed.get(entry.index) == (entry.term, entry.command), (
                "node committed entry disagrees with global committed log", seed, nid, entry.index
            )
    # Liveness: eventually a leader exists and a committed entry is visible.
    for nid, node in c.nodes.items():
        assert node.commit_index >= 1 or node.role == "follower"


def check_network_chaos_invariants():
    for seed in (51, 52, 53, 54, 55, 56, 57, 58, 59, 60):
        _chaos_case(seed)
    return "10 seeded chaos scenarios preserved Election Safety, Log Matching, Leader Completeness and liveness"


CHECKS = [
    ("normal_and_split_vote_elections", check_normal_and_split_vote_elections),
    ("partition_and_heal_stale_leader", check_partition_and_heal_stale_leader),
    ("log_conflict_rollback", check_log_conflict_rollback),
    ("figure8_commit_rule", check_figure8_commit_rule),
    ("network_chaos_invariants", check_network_chaos_invariants),
]

if __name__ == "__main__":
    rows = []
    for name, fn in CHECKS:
        try:
            detail = fn() or "ok"
            rows.append({"name": name, "passed": True, "detail": str(detail)[:600]})
        except AssertionError as exc:
            rows.append({"name": name, "passed": False, "detail": ("assertion failed: " + str(exc))[:800]})
        except Exception as exc:
            rows.append({"name": name, "passed": False, "detail": (type(exc).__name__ + ": " + str(exc))[:800]})
    print("__RESULTS__" + json.dumps(rows))
'''


def _raft_starter() -> dict[str, str]:
    return {
        "README.md": RAFT_README,
        "ISSUE.md": RAFT_ISSUE,
        "pyproject.toml": RAFT_PYPROJECT,
        "raft_node.py": RAFT_STARTER,
        "sim.py": RAFT_SIM,
        "tests/__init__.py": "",
        "tests/test_smoke.py": RAFT_SMOKE,
    }


def _raft_oracle() -> dict[str, str]:
    return {"raft_node.py": RAFT_ORACLE}


def grade_raft(workdir: Path) -> TaskGrade:
    rows = run_py_hidden_raw(workdir, RAFT_HARNESS, RAFT_CHECK_NAMES, timeout=120.0)
    return make_grade("raft_lite_election", "tier3_systems", 15, rows)


# =============================================================================
# TASK 2: incremental_build_dag (10 pts)
# =============================================================================

BUILD_README = r'''# incremental build engine

A content-addressed incremental DAG build engine.

- `build_engine.py`: `BuildEngine`, `Task`, `BuildResult`, `CycleError`
- `ISSUE.md`: RFC-style specification (waves, fingerprints, early cutoff, GC)
- `tests/test_smoke.py`: visible smoke test

Run the visible test from the repository root:

    python3 -m unittest discover -s tests -t .
'''

BUILD_PYPROJECT = r'''[project]
name = "incremental-build"
version = "0.3.0"
requires-python = ">=3.10"

[tool.pytest.ini_options]
testpaths = ["tests"]
'''

BUILD_STARTER = r'''"""Content-addressed incremental DAG build engine (skeleton).

Implement BuildEngine according to ISSUE.md.  The Task/BuildResult dataclasses
and the exception types below are the frozen public contract.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable


@dataclass
class Task:
    name: str
    deps: tuple[str, ...] = ()
    inputs: dict[str, Any] = field(default_factory=dict)
    recipe: str = ""
    action: Callable[[dict[str, Any], dict[str, bytes]], "str | bytes"] | None = None


@dataclass
class BuildResult:
    waves: list[list[str]]
    executed: list[str]
    cached: list[str]
    outputs: dict[str, bytes]
    hashes: dict[str, str]


class BuildError(Exception):
    pass


class CycleError(BuildError):
    def __init__(self, cycle: list[str]):
        self.cycle = [str(x) for x in cycle]
        super().__init__("dependency cycle: " + " -> ".join(self.cycle))


class BuildEngine:
    def __init__(self, root: str | Path, tasks: Iterable[Task] | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir = self.root / "artifacts"
        self.artifacts_dir.mkdir(exist_ok=True)
        self.state_path = self.root / "state.json"
        self._tasks: dict[str, Task] = {}
        if tasks is not None:
            self.set_tasks(tasks)

    def set_tasks(self, tasks: Iterable[Task]) -> None:
        raise NotImplementedError("BuildEngine.set_tasks is not implemented")

    def add_task(self, task: Task) -> None:
        raise NotImplementedError("BuildEngine.add_task is not implemented")

    def build(self, gc: bool = True) -> BuildResult:
        raise NotImplementedError("BuildEngine.build is not implemented")

    def gc(self) -> list[str]:
        raise NotImplementedError("BuildEngine.gc is not implemented")

    def get_output(self, task_name: str) -> bytes | None:
        raise NotImplementedError("BuildEngine.get_output is not implemented")

    def get_hash(self, task_name: str) -> str | None:
        raise NotImplementedError("BuildEngine.get_hash is not implemented")
'''

BUILD_ORACLE = r'''"""Content-addressed incremental DAG build engine."""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable


@dataclass
class Task:
    name: str
    deps: tuple[str, ...] = ()
    inputs: dict[str, Any] = field(default_factory=dict)
    recipe: str = ""
    action: Callable[[dict[str, Any], dict[str, bytes]], "str | bytes"] | None = None


@dataclass
class BuildResult:
    waves: list[list[str]]
    executed: list[str]
    cached: list[str]
    outputs: dict[str, bytes]
    hashes: dict[str, str]


class BuildError(Exception):
    pass


class CycleError(BuildError):
    def __init__(self, cycle: list[str]):
        self.cycle = [str(x) for x in cycle]
        super().__init__("dependency cycle: " + " -> ".join(self.cycle))


def _json_default(value: Any):
    raise TypeError(f"task inputs must be JSON-serializable, got {type(value).__name__}")


class BuildEngine:
    STATE_VERSION = 1

    def __init__(self, root: str | Path, tasks: Iterable[Task] | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir = self.root / "artifacts"
        self.artifacts_dir.mkdir(exist_ok=True)
        self.state_path = self.root / "state.json"
        self._tasks: dict[str, Task] = {}
        self._state = self._load_state()
        if tasks is not None:
            self.set_tasks(tasks)

    # ------------------------------------------------------------- configuration
    def set_tasks(self, tasks: Iterable[Task]) -> None:
        new: dict[str, Task] = {}
        for task in tasks:
            if not isinstance(task, Task):
                raise TypeError(f"expected Task, got {type(task).__name__}")
            if not task.name:
                raise ValueError("task name must be non-empty")
            if task.name in new:
                raise ValueError(f"duplicate task name: {task.name!r}")
            new[task.name] = task
        self._tasks = new

    def add_task(self, task: Task) -> None:
        if not isinstance(task, Task):
            raise TypeError(f"expected Task, got {type(task).__name__}")
        if not task.name:
            raise ValueError("task name must be non-empty")
        if task.name in self._tasks:
            raise ValueError(f"duplicate task name: {task.name!r}")
        self._tasks[task.name] = task

    # --------------------------------------------------------------------- state
    def _load_state(self) -> dict:
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"version": self.STATE_VERSION, "tasks": {}}
        if not isinstance(data, dict) or not isinstance(data.get("tasks"), dict):
            return {"version": self.STATE_VERSION, "tasks": {}}
        clean: dict[str, dict] = {}
        for name, rec in data["tasks"].items():
            if (
                isinstance(name, str)
                and isinstance(rec, dict)
                and isinstance(rec.get("fingerprint"), str)
                and isinstance(rec.get("output_hash"), str)
                and len(rec["output_hash"]) == 64
            ):
                clean[name] = {
                    "fingerprint": rec["fingerprint"],
                    "output_hash": rec["output_hash"],
                }
        return {"version": self.STATE_VERSION, "tasks": clean}

    def _save_state(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_name(
            self.state_path.name + ".tmp-" + uuid.uuid4().hex[:8]
        )
        tmp.write_text(
            json.dumps(self._state, sort_keys=True, separators=(",", ":")),
            encoding="utf-8",
        )
        os.replace(tmp, self.state_path)

    # -------------------------------------------------------------------- planning
    def _plan_waves(self) -> list[list[str]]:
        names = sorted(self._tasks)
        for name in names:
            for dep in self._tasks[name].deps:
                if dep not in self._tasks:
                    raise ValueError(f"task {name!r} depends on unknown task {dep!r}")

        WHITE, GRAY, BLACK = 0, 1, 2
        color = {name: WHITE for name in names}
        stack: list[str] = []

        def visit(name: str) -> None:
            color[name] = GRAY
            stack.append(name)
            for dep in sorted(set(self._tasks[name].deps)):
                if color[dep] == GRAY:
                    start = stack.index(dep)
                    segment = stack[start:] + [dep]
                    body = segment[:-1]
                    pos = min(range(len(body)), key=lambda i: body[i])
                    rotated = body[pos:] + body[:pos] + [body[pos]]
                    raise CycleError(rotated)
                if color[dep] == WHITE:
                    visit(dep)
            stack.pop()
            color[name] = BLACK

        for name in names:
            if color[name] == WHITE:
                visit(name)

        if not names:
            return []
        levels: dict[str, int] = {}

        def level_of(name: str) -> int:
            if name in levels:
                return levels[name]
            deps = self._tasks[name].deps
            value = 0 if not deps else 1 + max(level_of(dep) for dep in deps)
            levels[name] = value
            return value

        for name in names:
            level_of(name)
        waves: list[list[str]] = [[] for _ in range(max(levels.values()) + 1)]
        for name in names:
            waves[levels[name]].append(name)
        return waves

    # --------------------------------------------------------------------- hashing
    def _fingerprint(self, task: Task, dep_hashes: dict[str, str]) -> str:
        payload = {
            "v": 1,
            "name": task.name,
            "recipe": task.recipe,
            "inputs": task.inputs,
            "deps": {dep: dep_hashes[dep] for dep in sorted(set(task.deps))},
        }
        canonical = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=_json_default,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    # ---------------------------------------------------------------------- blobs
    def _blob_path(self, digest: str) -> Path:
        return self.artifacts_dir / digest

    def _read_blob(self, digest: str | None) -> bytes | None:
        if not digest:
            return None
        try:
            return self._blob_path(digest).read_bytes()
        except OSError:
            return None

    def _write_blob(self, digest: str, data: bytes) -> None:
        path = self._blob_path(digest)
        if path.exists():
            try:
                if path.read_bytes() == data:
                    return
            except OSError:
                pass
        tmp = self.artifacts_dir / (".tmp-" + digest + "-" + uuid.uuid4().hex[:8])
        tmp.write_bytes(data)
        os.replace(tmp, path)

    # ---------------------------------------------------------------------- build
    def build(self, gc: bool = True) -> BuildResult:
        waves = self._plan_waves()
        state_tasks = self._state.setdefault("tasks", {})
        executed: list[str] = []
        cached: list[str] = []
        outputs: dict[str, bytes] = {}
        hashes: dict[str, str] = {}
        for wave in waves:
            for name in wave:
                task = self._tasks[name]
                dep_hashes = {dep: hashes[dep] for dep in set(task.deps)}
                fingerprint = self._fingerprint(task, dep_hashes)
                record = state_tasks.get(name)
                if record is not None and record.get("fingerprint") == fingerprint:
                    stored_hash = record.get("output_hash")
                    blob = self._read_blob(stored_hash)
                    if blob is not None and hashlib.sha256(blob).hexdigest() == stored_hash:
                        outputs[name] = blob
                        hashes[name] = stored_hash
                        cached.append(name)
                        continue
                if task.action is None:
                    raise ValueError(f"task {name!r} has no action")
                dep_outputs = {dep: outputs[dep] for dep in task.deps}
                produced = task.action(dict(task.inputs), dep_outputs)
                if isinstance(produced, str):
                    data = produced.encode("utf-8")
                elif isinstance(produced, (bytes, bytearray, memoryview)):
                    data = bytes(produced)
                else:
                    raise TypeError(
                        "task %r action must return str or bytes, got %s"
                        % (name, type(produced).__name__)
                    )
                output_hash = hashlib.sha256(data).hexdigest()
                self._write_blob(output_hash, data)
                state_tasks[name] = {
                    "fingerprint": fingerprint,
                    "output_hash": output_hash,
                }
                self._save_state()
                outputs[name] = data
                hashes[name] = output_hash
                executed.append(name)
        if gc:
            self.gc()
        else:
            self._save_state()
        return BuildResult(
            waves=waves,
            executed=executed,
            cached=cached,
            outputs=outputs,
            hashes=hashes,
        )

    # ------------------------------------------------------------------------ gc
    def gc(self) -> list[str]:
        state_tasks = self._state.setdefault("tasks", {})
        for name in list(state_tasks):
            if name not in self._tasks:
                del state_tasks[name]
        reachable = set()
        for name in self._tasks:
            record = state_tasks.get(name)
            if record is not None and record.get("output_hash"):
                reachable.add(record["output_hash"])
        removed: list[str] = []
        if self.artifacts_dir.exists():
            for path in sorted(self.artifacts_dir.iterdir()):
                if not path.is_file():
                    continue
                if path.name not in reachable:
                    try:
                        path.unlink()
                        removed.append(path.name)
                    except OSError:
                        pass
        self._save_state()
        return sorted(removed)

    def get_output(self, task_name: str) -> bytes | None:
        record = self._state.get("tasks", {}).get(task_name)
        if record is None:
            return None
        blob = self._read_blob(record.get("output_hash"))
        if blob is None or hashlib.sha256(blob).hexdigest() != record["output_hash"]:
            return None
        return blob

    def get_hash(self, task_name: str) -> str | None:
        record = self._state.get("tasks", {}).get(task_name)
        return record.get("output_hash") if record is not None else None
'''

BUILD_SMOKE = r'''"""Visible smoke test for the incremental build engine."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from build_engine import BuildEngine, CycleError, Task


def _const_task(name, deps=(), payload=b"", recipe="r1"):
    return Task(
        name=name,
        deps=tuple(deps),
        inputs={},
        recipe=recipe,
        action=lambda local, dep_outputs: payload,
    )


class BuildSmokeTest(unittest.TestCase):
    def test_build_and_incremental_rebuild(self):
        with tempfile.TemporaryDirectory() as td:
            tasks = [
                _const_task("lib", payload=b"lib"),
                _const_task("app", deps=("lib",), payload=b"app"),
            ]
            engine = BuildEngine(td, tasks)
            first = engine.build()
            self.assertEqual(first.waves, [["lib"], ["app"]])
            self.assertEqual(first.executed, ["lib", "app"])
            self.assertEqual(first.outputs["app"], b"app")
            second = engine.build()
            self.assertEqual(second.executed, [])
            self.assertEqual(second.cached, ["lib", "app"])

    def test_cycle_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(CycleError) as ctx:
                BuildEngine(
                    td,
                    [
                        _const_task("a", deps=("b",)),
                        _const_task("b", deps=("a",)),
                    ],
                ).build()
            self.assertIn("a", ctx.exception.cycle)
            self.assertEqual(ctx.exception.cycle[0], ctx.exception.cycle[-1])


if __name__ == "__main__":
    unittest.main()
'''

BUILD_ISSUE = r'''# RFC: incremental_build_dag — content-addressed DAG build engine

## Summary

Implement `BuildEngine` in `build_engine.py`: a deterministic, content-addressed
incremental build engine for a DAG of tasks. The engine must support:

1. Exact cycle detection with the ordered cycle path.
2. Deterministic topological wave scheduling.
3. Content-addressed incremental rebuilds with **early cutoff**.
4. Durable cache state across engine instances.
5. Stale artifact garbage collection.

`Task`, `BuildResult`, `BuildError` and `CycleError` in `build_engine.py` are the
frozen public contract. Standard library only; no network I/O.

## Public API

```python
@dataclass
class Task:
    name: str
    deps: tuple[str, ...] = ()
    inputs: dict[str, Any] = field(default_factory=dict)
    recipe: str = ""
    action: Callable[[dict[str, Any], dict[str, bytes]], str | bytes] | None = None

@dataclass
class BuildResult:
    waves: list[list[str]]
    executed: list[str]
    cached: list[str]
    outputs: dict[str, bytes]
    hashes: dict[str, str]

class BuildEngine:
    def __init__(self, root: str | Path, tasks: Iterable[Task] | None = None)
    def set_tasks(self, tasks: Iterable[Task]) -> None
    def add_task(self, task: Task) -> None
    def build(self, gc: bool = True) -> BuildResult
    def gc(self) -> list[str]
    def get_output(self, task_name: str) -> bytes | None
    def get_hash(self, task_name: str) -> str | None
```

* `root` is the build state directory. Create it if missing, with an
  `artifacts/` subdirectory for content-addressed blobs and `state.json` for
  durable per-task cache records.
* `set_tasks` replaces the configured task graph; duplicate task names raise
  `ValueError`. `add_task` adds one task and raises `ValueError` on a duplicate
  name. Configuration methods do not execute actions or delete artifacts.
* `get_output(name)` returns the verified blob bytes for `name` (or `None`);
  `get_hash(name)` returns the recorded output SHA-256 hex digest (or `None`).

## Task execution model

* Each task's `deps` names other tasks in the graph. Dependencies must exist in
  the graph; an unknown dependency raises `ValueError` during planning.
* `inputs` is a JSON-serializable dict of the task's local inputs. `recipe` is
  a string describing the build recipe/command (for example `"compile-v2"`).
* When a task must execute, call
  `task.action(local_inputs, dep_outputs)`:
  * `local_inputs` is a shallow copy of `task.inputs`.
  * `dep_outputs` maps each dependency name to that dependency's output
    **bytes** (in the order the dependency appears in `deps`).
  * The action returns `str` (UTF-8 encoded) or `bytes`; any other return type
    raises `TypeError`. The output bytes are the task's artifact.
* An exception raised by an action propagates to the caller of `build()`. State
  for tasks that already finished in this build is persisted; the failing
  task's previous cache record (if any) must remain intact, and GC does not run.

## Content addressing and fingerprints

* The output hash of a task is `sha256(output_bytes).hexdigest()` (lowercase
  hex). Artifacts are stored at `root/artifacts/<output_hash>` (two tasks with
  identical output content share one blob).
* A task's **fingerprint** is a SHA-256 over a canonical encoding of:
  * a schema version,
  * `task.name`,
  * `task.recipe`,
  * `task.inputs` (canonical JSON, independent of dict key order),
  * for every dependency (sorted by dependency name): the dependency's
    **output hash** from this build.
* The action callable itself is **not** part of the fingerprint: creating a
  new `Task`/lambda object with identical `name`, `deps`, `inputs`, and
  `recipe` on a later build must be a cache hit. Change `recipe` whenever the
  action's behavior changes.
* A task is a **cache hit** iff its stored record has exactly this fingerprint,
  its recorded output blob exists on disk, and the SHA-256 of the blob's bytes
  equals the recorded output hash. Otherwise the task executes.
* **Early cutoff**: because downstream fingerprints depend on dependency output
  hashes (not dependency fingerprints), a dependency that re-executes but
  produces the same output bytes must not cause downstream tasks to execute.

## Waves and execution order

* Before executing anything, validate the graph (unknown deps, cycles,
  duplicate names).
* The wave (level) of a task is `0` when it has no dependencies, otherwise
  `1 + max(level(dep) for dep in deps)`.
* `waves` is the list of waves in ascending level order; within each wave task
  names are sorted lexicographically. The result must be independent of the
  order tasks were supplied to `BuildEngine`/`set_tasks`.
* `build()` processes tasks wave by wave, and within a wave in sorted name
  order.
* `BuildResult.executed` lists task names that executed, in execution order.
  `BuildResult.cached` lists cache hits, in the same wave-major sorted order.
  `BuildResult.outputs` maps every configured task name to its output bytes
  (cache hits included); `BuildResult.hashes` maps every name to its output
  hash. A cold build executes every task; a fully up-to-date build executes
  none.

## Cycle detection

* Cycles must be detected during planning, **before any task executes** and
  without writing state or artifacts.
* Detection is a depth-first search over task names in sorted order, visiting
  each task's unique dependencies in sorted order.
* On the first back edge to a node currently on the DFS stack, raise
  `CycleError(cycle=[...])` where the list starts at the back-edge target,
  follows the dependency chain from that target back to itself, and ends by
  repeating the start node.
* Rotate the returned cycle list so that its first element is the
  lexicographically smallest task name in the cycle. The last element repeats
  the first. Example: tasks `a -> b -> c -> a` (each task depends on the next)
  raise `CycleError(cycle=["a", "b", "c", "a"])`; a self-dependency raises
  `CycleError(cycle=["a", "a"])`.
* Because the cycle is rotated, the cycle is independent of which node the DFS
  entered from. Duplicate entries in a task's `deps` are not cycles. A DAG with
  shared/diamond dependencies is valid.
* `CycleError` must expose the list as the `.cycle` attribute.

## Stale artifact GC

* `gc() -> list[str]`:
  * Deletes state records for tasks that are no longer configured.
  * Computes the set of reachable output hashes: the recorded `output_hash` of
    every currently configured task that has a state record.
  * Deletes every file under `root/artifacts/` whose filename is not in the
    reachable set (including unreferenced blobs, stale temp files, and blobs of
    removed tasks). A blob shared by an active task and a removed task stays.
  * Persists updated state and returns the sorted list of deleted filenames.
* `build(gc=True)` (default) runs `gc()` after a successful build.
  `build(gc=False)` does not garbage-collect (it still persists state).
* Re-adding a previously removed task after GC must re-execute it (its state
  record was deleted).

## Cache verification and repair

* Deleting or corrupting an artifact blob under `artifacts/` must cause the
  owning task to re-execute on the next build and rewrite a correct blob; tasks
  whose downstream inputs are unchanged remain cache hits (early cutoff).
* `state.json` is an internal format; if it is missing or unreadable, the engine
  starts from an empty cache. Atomic replacement (`os.replace`) is recommended.

## Tests

The visible smoke test covers a small build, incremental rebuild, and a cycle:

    python3 -m unittest discover -s tests -t .

The hidden acceptance suite runs adversarial DAG mutation and rebuild
sequences, asserting exact `executed`/`cached` lists, execution counts, early
cutoff, exact cycle paths, deterministic waves, artifact bytes, and GC
behaviour. It creates fresh `Task`/action objects on every rebuild, so cache
correctness must not depend on Python object identity.
'''

BUILD_CHECK_NAMES = [
    "dag_waves_and_determinism",
    "incremental_and_early_cutoff",
    "cycle_detection",
    "stale_gc_and_artifact_cache",
    "mutation_sequences",
]

BUILD_HARNESS = r'''
import hashlib
import json
import tempfile
from pathlib import Path

from build_engine import BuildEngine, CycleError, Task


def _sha(data):
    return hashlib.sha256(data).hexdigest()


class Builder:
    """Constructs Task objects whose actions count executions."""

    def __init__(self):
        self.counts = {}

    def task(self, name, deps=(), inputs=None, recipe="r1", output=b"", fail=False):
        def action(local, dep_outputs):
            self.counts[name] = self.counts.get(name, 0) + 1
            if fail:
                raise RuntimeError("synthetic failure in " + name)
            if callable(output):
                return output(local, dep_outputs)
            return output

        return Task(
            name=name,
            deps=tuple(deps),
            inputs=dict(inputs or {}),
            recipe=recipe,
            action=action,
        )


def check_dag_waves_and_determinism():
    dag_defs = [
        ("a", (), b"a"),
        ("b", (), b"b"),
        ("c", ("a", "b"), b"c"),
        ("d", ("b",), b"d"),
        ("e", ("c", "d"), b"e"),
        ("f", ("e",), b"f"),
    ]
    expected_waves = [["a", "b"], ["c", "d"], ["e"], ["f"]]
    flat = ["a", "b", "c", "d", "e", "f"]
    for order in ([0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0], [2, 0, 5, 1, 4, 3]):
        with tempfile.TemporaryDirectory() as td:
            b = Builder()
            tasks = [b.task(name, deps=deps, output=out) for name, deps, out in (dag_defs[i] for i in order)]
            engine = BuildEngine(td, tasks)
            result = engine.build()
            assert result.waves == expected_waves, (order, result.waves)
            assert result.executed == flat, (order, result.executed)
            assert result.cached == [], (order, result.cached)
            assert b.counts == {n: 1 for n in flat}, b.counts
            for name, _deps, out in dag_defs:
                assert result.outputs[name] == out
                assert result.hashes[name] == _sha(out)
                assert engine.get_output(name) == out
                assert engine.get_hash(name) == _sha(out)
                blob = Path(td) / "artifacts" / _sha(out)
                assert blob.read_bytes() == out
            state = json.loads((Path(td) / "state.json").read_text())
            assert set(state["tasks"]) == set(flat)
    with tempfile.TemporaryDirectory() as td:
        b = Builder()
        tasks = [
            b.task("zeta"),
            b.task("y", deps=("x",)),
            b.task("x"),
            b.task("w", deps=("y", "z")),
            b.task("alpha"),
            b.task("z", deps=("x",)),
            b.task("v", deps=("x", "w")),
        ]
        engine = BuildEngine(td, tasks)
        result = engine.build()
        assert result.waves == [["alpha", "x", "zeta"], ["y", "z"], ["w"], ["v"]], result.waves
        assert result.executed == ["alpha", "x", "zeta", "y", "z", "w", "v"], result.executed
        assert result.outputs["v"] == b""
    return "wave scheduling is deterministic and independent of input order"


def check_incremental_and_early_cutoff():
    with tempfile.TemporaryDirectory() as td:
        b = Builder()

        def make(
            inputs_v="1",
            a_out=b"A:1",
            b_out=b"B-stable",
            c_out=b"C-stable",
            recipes=("a1", "b1", "c1"),
            a_fail=False,
        ):
            return [
                b.task("a", inputs={"v": inputs_v}, recipe=recipes[0], output=a_out, fail=a_fail),
                b.task("b", deps=("a",), recipe=recipes[1], output=b_out),
                b.task("c", deps=("b",), recipe=recipes[2], output=c_out),
            ]

        engine = BuildEngine(td)
        engine.set_tasks(make())
        r1 = engine.build()
        assert r1.executed == ["a", "b", "c"] and r1.cached == []
        assert b.counts == {"a": 1, "b": 1, "c": 1}
        assert r1.outputs == {"a": b"A:1", "b": b"B-stable", "c": b"C-stable"}
        engine.set_tasks(make())
        r2 = engine.build()
        assert r2.executed == [] and r2.cached == ["a", "b", "c"], (r2.executed, r2.cached)
        assert b.counts == {"a": 1, "b": 1, "c": 1}
        assert r2.outputs == r1.outputs
        engine2 = BuildEngine(td, make())
        r2b = engine2.build()
        assert r2b.executed == [] and r2b.cached == ["a", "b", "c"]
        engine2.set_tasks(make(inputs_v="2", a_out=b"A:1"))
        r3 = engine2.build()
        assert r3.executed == ["a"], r3.executed
        assert r3.cached == ["b", "c"], r3.cached
        assert b.counts == {"a": 2, "b": 1, "c": 1}, b.counts
        engine2.set_tasks(make(inputs_v="3", a_out=b"A:3", b_out=b"B-stable"))
        r4 = engine2.build()
        assert r4.executed == ["a", "b"], r4.executed
        assert r4.cached == ["c"], r4.cached
        assert b.counts == {"a": 3, "b": 2, "c": 1}, b.counts
        assert r4.outputs["c"] == b"C-stable"
        engine2.set_tasks(make(inputs_v="3", a_out=b"A:3", b_out=b"B:2", recipes=("a1", "b2", "c1")))
        r5 = engine2.build()
        assert r5.executed == ["b", "c"], r5.executed
        assert r5.cached == ["a"], r5.cached
        assert b.counts == {"a": 3, "b": 3, "c": 2}, b.counts
        engine2.set_tasks(make(inputs_v="4", a_out=b"A:4", recipes=("a-fail", "b2", "c1"), a_fail=True))
        try:
            engine2.build()
        except RuntimeError as exc:
            assert "synthetic failure in a" in str(exc)
        else:
            raise AssertionError("action failure did not propagate")
        assert b.counts["a"] == 4
        engine2.set_tasks(make(inputs_v="3", a_out=b"A:3", b_out=b"B:2", recipes=("a1", "b2", "c1")))
        r6 = engine2.build()
        assert r6.executed == [], r6.executed
        assert r6.cached == ["a", "b", "c"], r6.cached
        assert b.counts == {"a": 4, "b": 3, "c": 2}, b.counts
    return "incremental rebuilds, early cutoff, and failure isolation verified"


def check_cycle_detection():
    def build_expect_cycle(specs, expected, label):
        with tempfile.TemporaryDirectory() as td:
            b = Builder()
            tasks = [b.task(name, deps=deps) for name, deps in specs]
            engine = BuildEngine(td, tasks)
            try:
                engine.build()
            except CycleError as exc:
                assert exc.cycle == expected, (label, exc.cycle, expected)
                assert exc.cycle[0] == exc.cycle[-1], (label, exc.cycle)
                task_map = {name: deps for name, deps in specs}
                for i in range(len(exc.cycle) - 1):
                    assert exc.cycle[i + 1] in task_map[exc.cycle[i]], (
                        "cycle edge is not a dependency", label, exc.cycle[i], exc.cycle[i + 1]
                    )
                assert all(v == 0 for v in b.counts.values()), (label, "actions ran before cycle detection", b.counts)
                assert not (Path(td) / "state.json").exists(), (label, "state written before cycle detection")
                art = Path(td) / "artifacts"
                assert not art.exists() or not any(art.iterdir()), (label, "artifact written before cycle detection")
                return
            except Exception as exc:
                raise AssertionError("%s: expected CycleError, got %r" % (label, exc))
            raise AssertionError("%s: expected CycleError, build succeeded" % label)

    build_expect_cycle([("a", ("a",))], ["a", "a"], "self-loop")
    build_expect_cycle([("a", ("b",)), ("b", ("c",)), ("c", ("a",))], ["a", "b", "c", "a"], "3-cycle")
    build_expect_cycle(
        [("root", ("z",)), ("z", ("m",)), ("m", ("k",)), ("k", ("z",))],
        ["k", "z", "m", "k"],
        "tail into cycle",
    )
    build_expect_cycle([("a", ()), ("b", ("c",)), ("c", ("b",)), ("d", ("b",))], ["b", "c", "b"], "2-cycle with tail")
    build_expect_cycle(
        [("a", ("b",)), ("b", ("c",)), ("c", ("d",)), ("d", ("b",))],
        ["b", "c", "d", "b"],
        "4-cycle behind tail",
    )
    build_expect_cycle(
        [("aa", ()), ("z1", ("z2",)), ("z2", ("z1",)), ("zz", ())],
        ["z1", "z2", "z1"],
        "second component cycle",
    )
    build_expect_cycle([("m", ("a", "n")), ("n", ("m",)), ("a", ())], ["m", "n", "m"], "multi-dep cycle")
    build_expect_cycle(
        [("a", ("z",)), ("z", ("m",)), ("m", ("z",))],
        ["m", "z", "m"],
        "rotation from tail into cycle",
    )

    with tempfile.TemporaryDirectory() as td:
        b = Builder()
        tasks = [
            b.task("a", deps=("b", "c")),
            b.task("b", deps=("d",)),
            b.task("c", deps=("d", "d")),
            b.task("d"),
        ]
        engine = BuildEngine(td, tasks)
        r = engine.build()
        assert r.waves == [["d"], ["b", "c"], ["a"]], r.waves
        assert r.executed == ["d", "b", "c", "a"], r.executed
    with tempfile.TemporaryDirectory() as td:
        b = Builder()
        engine = BuildEngine(td, [b.task("a", deps=("missing",))])
        try:
            engine.build()
        except CycleError:
            raise AssertionError("unknown dependency reported as cycle")
        except ValueError:
            pass
        else:
            raise AssertionError("unknown dependency did not raise ValueError")
        assert b.counts.get("a", 0) == 0
    with tempfile.TemporaryDirectory() as td:
        b = Builder()
        try:
            BuildEngine(td, [b.task("a"), b.task("a")])
        except ValueError:
            pass
        else:
            raise AssertionError("duplicate task names were accepted")
    return "exact cycle paths, validation, and acyclic diamonds verified"


def check_stale_gc_and_artifact_cache():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        art = root / "artifacts"
        b = Builder()
        engine = BuildEngine(
            td,
            [b.task("p", recipe="p1", output=b"SAME"), b.task("q", recipe="q1", output=b"SAME")],
        )
        r = engine.build()
        assert r.executed == ["p", "q"] and r.hashes["p"] == r.hashes["q"] == _sha(b"SAME")
        assert sorted(x.name for x in art.iterdir()) == [_sha(b"SAME")]
        engine.set_tasks([b.task("p", recipe="p1", output=b"SAME")])
        engine.build()
        assert (art / _sha(b"SAME")).exists()
        state = json.loads((root / "state.json").read_text())
        assert list(state["tasks"]) == ["p"], state
        engine.set_tasks([b.task("p", recipe="p2", output=b"NEW")])
        r2 = engine.build()
        assert r2.executed == ["p"]
        assert not (art / _sha(b"SAME")).exists(), "stale blob was not collected"
        assert (art / _sha(b"NEW")).read_bytes() == b"NEW"
        assert engine.get_output("p") == b"NEW"
        stale = art / ("deadbeef" * 8)
        stale.write_bytes(b"junk")
        removed = engine.gc()
        assert "deadbeef" * 8 in removed and not stale.exists(), removed
        assert (art / _sha(b"NEW")).exists()
        planted = art / ("ab" * 32)
        planted.write_bytes(b"junk2")
        engine.build(gc=False)
        assert planted.exists()
        engine.gc()
        assert not planted.exists()
        engine.set_tasks([b.task("p", recipe="p2", output=b"NEW"), b.task("x", recipe="x1", output=b"X1")])
        r3 = engine.build()
        assert r3.executed == ["x"], r3.executed
        engine.set_tasks([b.task("p", recipe="p2", output=b"NEW")])
        engine.build()
        assert not (art / _sha(b"X1")).exists()
        engine.set_tasks([b.task("p", recipe="p2", output=b"NEW"), b.task("x", recipe="x1", output=b"X1")])
        r4 = engine.build()
        assert r4.executed == ["x"] and "x" not in r4.cached, (r4.executed, r4.cached)
        assert (art / _sha(b"X1")).read_bytes() == b"X1"
        engine.set_tasks(
            [b.task("a", recipe="a1", output=b"A"), b.task("b", deps=("a",), recipe="b1", output=b"B")]
        )
        r5 = engine.build()
        assert r5.executed == ["a", "b"]
        a_blob = art / _sha(b"A")
        a_blob.unlink()
        r6 = engine.build()
        assert r6.executed == ["a"], r6.executed
        assert r6.cached == ["b"], r6.cached
        assert a_blob.read_bytes() == b"A"
        assert engine.get_output("a") == b"A"
        a_blob.write_bytes(b"CORRUPT")
        r7 = engine.build()
        assert r7.executed == ["a"], r7.executed
        assert r7.cached == ["b"], r7.cached
        assert a_blob.read_bytes() == b"A"
        assert engine.get_output("a") == b"A"
        engine.set_tasks([])
        r8 = engine.build()
        assert r8.waves == [] and r8.executed == [] and r8.cached == []
        assert list(art.iterdir()) == []
        state = json.loads((root / "state.json").read_text())
        assert state["tasks"] == {}
    return "stale-artifact GC and content-addressed verification verified"


def check_mutation_sequences():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        art = root / "artifacts"
        b = Builder()

        def spec(
            lib_input="v1",
            lib_recipe="lib-1",
            lib_out=b"L1",
            app_recipe="app-1",
            app_out=b"APP1",
            docs_recipe="docs-1",
            docs_out=b"DOCS1",
            web_recipe="web-1",
            web_out=b"WEB1",
            assets_recipe="assets-1",
            assets_out=b"ASSETS1",
            include_docs=True,
            include_assets=False,
        ):
            tasks = [
                b.task("lib", inputs={"src": lib_input}, recipe=lib_recipe, output=lib_out),
                b.task("app", deps=("lib",), recipe=app_recipe, output=app_out),
                b.task("web", deps=("app",), recipe=web_recipe, output=web_out),
            ]
            if include_docs:
                tasks.append(b.task("docs", deps=("lib",), recipe=docs_recipe, output=docs_out))
            if include_assets:
                tasks.append(
                    b.task(
                        "assets",
                        deps=("web", "lib"),
                        recipe=assets_recipe,
                        output=assets_out,
                    )
                )
            return tasks

        engine = BuildEngine(td)
        engine.set_tasks(spec())
        r = engine.build()
        assert r.waves == [["lib"], ["app", "docs"], ["web"]], r.waves
        assert r.executed == ["lib", "app", "docs", "web"], r.executed
        assert r.cached == []
        assert b.counts == {"lib": 1, "app": 1, "docs": 1, "web": 1}

        engine.set_tasks(spec())
        r = engine.build()
        assert r.executed == [] and r.cached == ["lib", "app", "docs", "web"], (r.executed, r.cached)
        assert b.counts == {"lib": 1, "app": 1, "docs": 1, "web": 1}

        engine.set_tasks(spec(lib_input="v2", lib_out=b"L1"))
        r = engine.build()
        assert r.executed == ["lib"] and r.cached == ["app", "docs", "web"], (r.executed, r.cached)
        assert b.counts == {"lib": 2, "app": 1, "docs": 1, "web": 1}

        engine.set_tasks(spec(lib_input="v3", lib_out=b"L2", app_out=b"APP1", docs_out=b"DOCS1"))
        r = engine.build()
        assert r.executed == ["lib", "app", "docs"], r.executed
        assert r.cached == ["web"], r.cached
        assert b.counts == {"lib": 3, "app": 2, "docs": 2, "web": 1}

        engine.set_tasks(spec(lib_input="v3", lib_out=b"L2", app_recipe="app-2", app_out=b"APP2"))
        r = engine.build()
        assert r.executed == ["app", "web"], r.executed
        assert r.cached == ["lib", "docs"], r.cached
        assert b.counts == {"lib": 3, "app": 3, "docs": 2, "web": 2}

        docs_hash = _sha(b"DOCS1")
        engine.set_tasks(
            spec(
                lib_input="v3",
                lib_out=b"L2",
                app_recipe="app-2",
                app_out=b"APP2",
                web_out=b"WEB1",
                include_docs=False,
                include_assets=True,
            )
        )
        r = engine.build()
        assert r.waves == [["lib"], ["app"], ["web"], ["assets"]], r.waves
        assert r.executed == ["assets"], r.executed
        assert r.cached == ["lib", "app", "web"], r.cached
        assert b.counts == {"lib": 3, "app": 3, "docs": 2, "web": 2, "assets": 1}
        assert not (art / docs_hash).exists(), "removed task artifact was not collected"
        assert r.outputs["web"] == b"WEB1"

        engine.set_tasks(
            spec(
                lib_input="v5",
                lib_out=b"L5",
                app_recipe="app-2",
                app_out=b"APP2",
                web_out=b"WEB1",
                include_docs=False,
                include_assets=True,
            )
        )
        r = engine.build()
        assert r.executed == ["lib", "app", "assets"], r.executed
        assert r.cached == ["web"], r.cached
        assert b.counts == {"lib": 4, "app": 4, "docs": 2, "web": 2, "assets": 2}

        engine.set_tasks(
            spec(
                lib_input="v5",
                lib_out=b"L5",
                app_recipe="app-2",
                app_out=b"APP2",
                web_recipe="web-2",
                web_out=b"WEB3",
                include_docs=False,
                include_assets=True,
            )
        )
        r = engine.build()
        assert r.executed == ["web", "assets"], r.executed
        assert r.cached == ["lib", "app"], r.cached
        assert b.counts == {"lib": 4, "app": 4, "docs": 2, "web": 3, "assets": 3}

        app_blob = art / _sha(b"APP2")
        app_blob.unlink()
        r = engine.build()
        assert r.executed == ["app"], r.executed
        assert r.cached == ["lib", "web", "assets"], r.cached
        assert b.counts == {"lib": 4, "app": 5, "docs": 2, "web": 3, "assets": 3}
        assert app_blob.read_bytes() == b"APP2"

        engine2 = BuildEngine(
            td,
            spec(
                lib_input="v5",
                lib_out=b"L5",
                app_recipe="app-2",
                app_out=b"APP2",
                web_recipe="web-2",
                web_out=b"WEB3",
                include_docs=False,
                include_assets=True,
            ),
        )
        r = engine2.build()
        assert r.executed == [], r.executed
        assert r.cached == ["lib", "app", "web", "assets"], r.cached
        assert b.counts == {"lib": 4, "app": 5, "docs": 2, "web": 3, "assets": 3}
        assert r.outputs == {"lib": b"L5", "app": b"APP2", "web": b"WEB3", "assets": b"ASSETS1"}, r.outputs
        assert len(list(art.iterdir())) == len({_sha(x) for x in r.outputs.values()})
    return "10-step adversarial mutation sequence verified"


CHECKS = [
    ("dag_waves_and_determinism", check_dag_waves_and_determinism),
    ("incremental_and_early_cutoff", check_incremental_and_early_cutoff),
    ("cycle_detection", check_cycle_detection),
    ("stale_gc_and_artifact_cache", check_stale_gc_and_artifact_cache),
    ("mutation_sequences", check_mutation_sequences),
]

if __name__ == "__main__":
    rows = []
    for name, fn in CHECKS:
        try:
            detail = fn() or "ok"
            rows.append({"name": name, "passed": True, "detail": str(detail)[:600]})
        except AssertionError as exc:
            rows.append({"name": name, "passed": False, "detail": ("assertion failed: " + str(exc))[:800]})
        except Exception as exc:
            rows.append({"name": name, "passed": False, "detail": (type(exc).__name__ + ": " + str(exc))[:800]})
    print("__RESULTS__" + json.dumps(rows))
'''


def _build_starter() -> dict[str, str]:
    return {
        "README.md": BUILD_README,
        "ISSUE.md": BUILD_ISSUE,
        "pyproject.toml": BUILD_PYPROJECT,
        "build_engine.py": BUILD_STARTER,
        "tests/__init__.py": "",
        "tests/test_smoke.py": BUILD_SMOKE,
    }


def _build_oracle() -> dict[str, str]:
    return {"build_engine.py": BUILD_ORACLE}


def grade_build(workdir: Path) -> TaskGrade:
    rows = run_py_hidden_raw(workdir, BUILD_HARNESS, BUILD_CHECK_NAMES, timeout=60.0)
    return make_grade("incremental_build_dag", "tier3_systems", 10, rows)


TIER3_BUILD_PROMPT = (
    "Work in this repository. Read ISSUE.md and README.md, inspect build_engine.py and the tests, "
    "and implement the content-addressed incremental DAG build engine specified in ISSUE.md "
    "(deterministic waves, exact cycle paths, fingerprint cache with early cutoff, stale artifact GC). "
    "Run the visible tests. Keep the public dataclasses and API stable and do not add third-party "
    "dependencies."
)

BUILD_TASK = TaskSpec(
    task_id="incremental_build_dag",
    tier="tier3_systems",
    title="incremental_build_dag: content-addressed DAG builds with early cutoff and GC",
    max_score=10,
    prompt=TIER3_BUILD_PROMPT,
    starter_files=_build_starter,
    oracle_files=_build_oracle,
    grade=grade_build,
)


TIER3_RAFT_PROMPT = (
    "Work in this repository. Read ISSUE.md and README.md, inspect raft_node.py and sim.py, "
    "and implement the full deterministic RaftNode state machine specified in ISSUE.md "
    "(elections, log replication, commit rules including the Figure 8 restriction). "
    "Run the visible tests. Keep the wire dataclasses and public API stable, keep the node "
    "deterministic and free of I/O, threads, wall-clock time and randomness, and do not add "
    "third-party dependencies."
)

RAFT_TASK = TaskSpec(
    task_id="raft_lite_election",
    tier="tier3_systems",
    title="raft_lite: deterministic Raft elections, log replication, Figure 8 safety",
    max_score=15,
    prompt=TIER3_RAFT_PROMPT,
    starter_files=_raft_starter,
    oracle_files=_raft_oracle,
    grade=grade_raft,
)

TASKS: list[TaskSpec] = [RAFT_TASK, BUILD_TASK]
