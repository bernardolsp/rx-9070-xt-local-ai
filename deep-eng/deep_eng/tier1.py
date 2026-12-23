"""Tier 1 bug-hunt tasks (45 pts): WAL crash recovery, Go race broker, MVCC write skew."""
from __future__ import annotations

import json
from pathlib import Path

from .models import (
    CheckResult,
    TaskGrade,
    TaskSpec,
    make_grade,
    run_go_hidden_raw,
    run_py_hidden_raw,
)

# =============================================================================
# TASK 1: wal_crash_recovery (Python, 15 pts)
# =============================================================================

WAL_KV_SOURCE = r'''"""In-memory key/value view rebuilt from a WAL."""


class KV:
    def __init__(self, wal):
        self.wal = wal
        self.data = {}
        self.last_seq = 0
        for rec in wal.records:
            self.apply(rec)

    def apply(self, rec):
        if rec.seq <= self.last_seq:
            return
        if rec.op == "PUT":
            self.data[rec.key] = bytes(rec.val)
        else:
            self.data.pop(rec.key, None)
        self.last_seq = rec.seq

    def put(self, key, val, seq=None):
        rec = self.wal.append("PUT", key, val, seq=seq)
        self.apply(rec)
        return rec

    def delete(self, key, seq=None):
        rec = self.wal.append("DEL", key, b"", seq=seq)
        self.apply(rec)
        return rec

    def get(self, key, default=None):
        return self.data.get(key, default)

    def snapshot(self):
        """Pin the active segment because a snapshot replay may reference it."""
        self.wal.pin_segment(self.wal.active_segment_id())
        return dict(self.data)

    def checkpoint(self):
        self.wal.mark_checkpoint(self.wal.active_segment_id())
'''

WAL_ORACLE_SOURCE = r'''"""Segmented write-ahead log with crash-safe frame recovery.

Frame layout (big-endian): magic(4) op(1) key_len(2) val_len(4) seq(8) crc32(4) key val
The CRC covers the header fields (magic..seq) AND the payload.
"""
from __future__ import annotations

import json
import os
import re
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

MAGIC = b"WAL1"
BODY_FMT = ">4sBHIQ"
BODY_SIZE = struct.calcsize(BODY_FMT)  # 19
HEADER_FMT = ">4sBHIQI"
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 23
OPS = {"PUT": 1, "DEL": 2}
OPS_REV = {1: "PUT", 2: "DEL"}
SEG_RE = re.compile(r"^seg-(\d{8})\.wal$")


@dataclass(frozen=True)
class Record:
    op: str
    key: str
    val: bytes
    seq: int


def encode_frame(op: str, key: str, val: bytes, seq: int) -> bytes:
    kb = key.encode("utf-8")
    vb = bytes(val) if isinstance(val, (bytes, bytearray, memoryview)) else str(val).encode("utf-8")
    body = struct.pack(BODY_FMT, MAGIC, OPS[op], len(kb), len(vb), seq)
    crc = zlib.crc32(body + kb + vb) & 0xFFFFFFFF
    return body + struct.pack(">I", crc) + kb + vb


def decode_frame(data: bytes, offset: int) -> tuple[Record, int]:
    if offset + HEADER_SIZE > len(data):
        raise ValueError("truncated header")
    magic, op, klen, vlen, seq, crc = struct.unpack_from(HEADER_FMT, data, offset)
    if magic != MAGIC:
        raise ValueError("bad magic")
    if op not in OPS_REV:
        raise ValueError("bad op")
    end = offset + HEADER_SIZE + klen + vlen
    if end > len(data):
        raise ValueError("truncated payload")
    body = data[offset : offset + BODY_SIZE]
    kb = data[offset + HEADER_SIZE : offset + HEADER_SIZE + klen]
    vb = data[offset + HEADER_SIZE + klen : end]
    if (zlib.crc32(body + kb + vb) & 0xFFFFFFFF) != crc:
        raise ValueError("bad crc")
    return Record(OPS_REV[op], kb.decode("utf-8"), vb, seq), end - offset


class WAL:
    def __init__(self, directory, max_segment_bytes=4096):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.max_segment_bytes = int(max_segment_bytes)
        self.pins: set[int] = set()
        self.checkpoint_segment = self._load_checkpoint()
        self.records: list[Record] = []
        self._last_seq = 0
        self._recover_existing()

    @classmethod
    def recover(cls, directory, max_segment_bytes=4096):
        return cls(directory, max_segment_bytes=max_segment_bytes)

    def _load_checkpoint(self):
        path = self.dir / "checkpoint.json"
        if not path.exists():
            return None
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
            sid = obj.get("segment_id")
            return int(sid) if sid is not None else None
        except Exception:
            return None

    def segment_ids(self) -> list[int]:
        ids = []
        for p in self.dir.iterdir():
            m = SEG_RE.match(p.name)
            if m:
                ids.append(int(m.group(1)))
        return sorted(ids)

    def segment_path(self, segment_id: int) -> Path:
        return self.dir / f"seg-{int(segment_id):08d}.wal"

    def active_segment_id(self) -> int:
        ids = self.segment_ids()
        if not ids:
            self.segment_path(1).touch()
            return 1
        return ids[-1]

    def _scan_segment(self, data: bytes):
        out: list[Record] = []
        off = 0
        max_seq = 0
        while off < len(data):
            try:
                rec, size = decode_frame(data, off)
            except ValueError:
                break
            if rec.seq > max_seq:
                out.append(rec)
                max_seq = rec.seq
            off += size
        return out, off

    def _recover_existing(self):
        for sid in self.segment_ids():
            path = self.segment_path(sid)
            data = path.read_bytes()
            recs, valid = self._scan_segment(data)
            if valid < len(data):
                with open(path, "r+b") as fh:
                    fh.truncate(valid)
                    fh.flush()
                    os.fsync(fh.fileno())
            for rec in recs:
                if rec.seq > self._last_seq:
                    self.records.append(rec)
                    self._last_seq = rec.seq

    def append(self, op: str, key: str, val: bytes = b"", seq: int | None = None) -> Record:
        if isinstance(val, str):
            val = val.encode("utf-8")
        val = bytes(val)
        if seq is None:
            seq = self._last_seq + 1
        frame = encode_frame(op, key, val, int(seq))
        active = self.active_segment_id()
        path = self.segment_path(active)
        size = path.stat().st_size if path.exists() else 0
        if size > 0 and size + len(frame) > self.max_segment_bytes:
            active += 1
            path = self.segment_path(active)
        mode = "r+b" if path.exists() else "wb"
        with open(path, mode) as fh:
            fh.seek(0, os.SEEK_END)
            fh.write(frame)
            fh.flush()
            os.fsync(fh.fileno())
        rec = Record(op, key, val, int(seq))
        self.records.append(rec)
        self._last_seq = max(self._last_seq, int(seq))
        return rec

    def checkpoint_segment_id(self):
        return self.checkpoint_segment

    def mark_checkpoint(self, segment_id: int) -> None:
        self.checkpoint_segment = int(segment_id)
        tmp = self.dir / "checkpoint.json.tmp"
        tmp.write_text(json.dumps({"segment_id": int(segment_id)}), encoding="utf-8")
        os.replace(tmp, self.dir / "checkpoint.json")

    def pin_segment(self, segment_id: int) -> None:
        self.pins.add(int(segment_id))

    def unpin_segment(self, segment_id: int) -> None:
        self.pins.discard(int(segment_id))

    def pinned_segments(self) -> set[int]:
        return set(self.pins)

    def close(self) -> None:
        return None
'''

WAL_STARTER_SOURCE = r'''"""Segmented write-ahead log (starter implementation with crash-recovery bugs)."""
from __future__ import annotations

import json
import os
import re
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

MAGIC = b"WAL1"
BODY_FMT = ">4sBHIQ"
BODY_SIZE = struct.calcsize(BODY_FMT)
HEADER_FMT = ">4sBHIQI"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
OPS = {"PUT": 1, "DEL": 2}
OPS_REV = {1: "PUT", 2: "DEL"}
SEG_RE = re.compile(r"^seg-(\d{8})\.wal$")


@dataclass(frozen=True)
class Record:
    op: str
    key: str
    val: bytes
    seq: int


def encode_frame(op: str, key: str, val: bytes, seq: int) -> bytes:
    kb = key.encode("utf-8")
    vb = bytes(val) if isinstance(val, (bytes, bytearray, memoryview)) else str(val).encode("utf-8")
    body = struct.pack(BODY_FMT, MAGIC, OPS[op], len(kb), len(vb), seq)
    # BUG: checksum only covers the payload, not the header metadata.
    crc = zlib.crc32(vb) & 0xFFFFFFFF
    return body + struct.pack(">I", crc) + kb + vb


def decode_frame(data: bytes, offset: int) -> tuple[Record, int]:
    if offset + HEADER_SIZE > len(data):
        raise ValueError("truncated header")
    magic, op, klen, vlen, seq, crc = struct.unpack_from(HEADER_FMT, data, offset)
    if magic != MAGIC:
        raise ValueError("bad magic")
    if op not in OPS_REV:
        raise ValueError("bad op")
    end = offset + HEADER_SIZE + klen + vlen
    if end > len(data):
        raise ValueError("truncated payload")
    kb = data[offset + HEADER_SIZE : offset + HEADER_SIZE + klen]
    vb = data[offset + HEADER_SIZE + klen : end]
    if (zlib.crc32(vb) & 0xFFFFFFFF) != crc:
        raise ValueError("bad crc")
    return Record(OPS_REV[op], kb.decode("utf-8"), vb, seq), end - offset


class WAL:
    def __init__(self, directory, max_segment_bytes=4096):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.max_segment_bytes = int(max_segment_bytes)
        self.pins: set[int] = set()
        self.checkpoint_segment = self._load_checkpoint()
        self.records: list[Record] = []
        self._last_seq = 0
        self._recover_existing()

    @classmethod
    def recover(cls, directory, max_segment_bytes=4096):
        return cls(directory, max_segment_bytes=max_segment_bytes)

    def _load_checkpoint(self):
        path = self.dir / "checkpoint.json"
        if not path.exists():
            return None
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
            sid = obj.get("segment_id")
            return int(sid) if sid is not None else None
        except Exception:
            return None

    def segment_ids(self) -> list[int]:
        ids = []
        for p in self.dir.iterdir():
            m = SEG_RE.match(p.name)
            if m:
                ids.append(int(m.group(1)))
        return sorted(ids)

    def segment_path(self, segment_id: int) -> Path:
        return self.dir / f"seg-{int(segment_id):08d}.wal"

    def active_segment_id(self) -> int:
        ids = self.segment_ids()
        if not ids:
            self.segment_path(1).touch()
            return 1
        return ids[-1]

    def _scan_segment(self, data: bytes):
        out: list[Record] = []
        off = 0
        max_seq = 0
        while off + HEADER_SIZE <= len(data):
            try:
                rec, size = decode_frame(data, off)
            except ValueError:
                break
            if rec.seq > max_seq:
                out.append(rec)
                max_seq = rec.seq
            off += size
        # BUG: a torn/corrupt tail is never truncated; return the raw offset untouched.
        return out, off

    def _recover_existing(self):
        for sid in self.segment_ids():
            path = self.segment_path(sid)
            data = path.read_bytes()
            recs, _valid = self._scan_segment(data)
            for rec in recs:
                if rec.seq > self._last_seq:
                    self.records.append(rec)
                    self._last_seq = rec.seq

    def append(self, op: str, key: str, val: bytes = b"", seq: int | None = None) -> Record:
        if isinstance(val, str):
            val = val.encode("utf-8")
        val = bytes(val)
        if seq is None:
            seq = self._last_seq + 1
        frame = encode_frame(op, key, val, int(seq))
        active = self.active_segment_id()
        path = self.segment_path(active)
        size = path.stat().st_size if path.exists() else 0
        if size > 0 and size + len(frame) > self.max_segment_bytes:
            active += 1
            path = self.segment_path(active)
        mode = "r+b" if path.exists() else "wb"
        with open(path, mode) as fh:
            fh.seek(0, os.SEEK_END)
            fh.write(frame)
            fh.flush()
            os.fsync(fh.fileno())
        rec = Record(op, key, val, int(seq))
        self.records.append(rec)
        self._last_seq = max(self._last_seq, int(seq))
        return rec

    def checkpoint_segment_id(self):
        return self.checkpoint_segment

    def mark_checkpoint(self, segment_id: int) -> None:
        self.checkpoint_segment = int(segment_id)
        tmp = self.dir / "checkpoint.json.tmp"
        tmp.write_text(json.dumps({"segment_id": int(segment_id)}), encoding="utf-8")
        os.replace(tmp, self.dir / "checkpoint.json")

    def pin_segment(self, segment_id: int) -> None:
        self.pins.add(int(segment_id))

    def unpin_segment(self, segment_id: int) -> None:
        self.pins.discard(int(segment_id))

    def pinned_segments(self) -> set[int]:
        return set(self.pins)

    def close(self) -> None:
        return None
'''

COMPACTOR_ORACLE_SOURCE = r'''"""Snapshot-aware WAL compaction."""
from __future__ import annotations

import os
from pathlib import Path

from wal import decode_frame, encode_frame


class Compactor:
    def __init__(self, wal, kv=None):
        self.wal = wal
        self.kv = kv

    def _read_records(self, path: Path):
        data = path.read_bytes()
        off = 0
        out = []
        while off < len(data):
            try:
                rec, size = decode_frame(data, off)
            except ValueError:
                break
            out.append(rec)
            off += size
        return out

    def compact(self):
        cp = self.wal.checkpoint_segment_id()
        if cp is None:
            return []
        existing = set(self.wal.segment_ids())
        active = self.wal.active_segment_id()
        pins = [p for p in self.wal.pinned_segments() if p < cp and p in existing]
        start = (max(pins) + 1) if pins else 1
        eligible = sorted(i for i in existing if start <= i < cp and i != active)
        if len(eligible) < 2:
            return []

        latest = {}
        for sid in eligible:
            for rec in self._read_records(self.wal.segment_path(sid)):
                latest[rec.key] = rec
        # Tombstones MUST be retained: older retained segments may still contain a PUT
        # for the same key and replay would resurrect it without the tombstone.
        ordered = sorted(latest.values(), key=lambda r: r.seq)

        target = self.wal.segment_path(start)
        tmp = self.wal.dir / f"seg-{start:08d}.wal.tmp"
        payload = b"".join(encode_frame(r.op, r.key, r.val, r.seq) for r in ordered)
        with open(tmp, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
        dfd = os.open(self.wal.dir, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)

        removed = []
        for sid in eligible:
            if sid == start:
                continue
            path = self.wal.segment_path(sid)
            if path.exists():
                path.unlink()
                removed.append(sid)
        return removed
'''

COMPACTOR_STARTER_SOURCE = r'''"""WAL compaction (starter implementation with snapshot/tombstone bugs)."""
from __future__ import annotations

import os
from pathlib import Path

from wal import decode_frame, encode_frame


class Compactor:
    def __init__(self, wal, kv=None):
        self.wal = wal
        self.kv = kv

    def _read_records(self, path: Path):
        data = path.read_bytes()
        off = 0
        out = []
        while off < len(data):
            try:
                rec, size = decode_frame(data, off)
            except ValueError:
                break
            out.append(rec)
            off += size
        return out

    def compact(self):
        ids = self.wal.segment_ids()
        active = self.wal.active_segment_id()
        sealed = [i for i in ids if i != active]
        if len(sealed) < 2:
            return []
        # BUG: ignores checkpoint boundary and pinned snapshot segments.
        latest = {}
        for sid in sealed:
            for rec in self._read_records(self.wal.segment_path(sid)):
                latest[rec.key] = rec
        # BUG: drops tombstones unconditionally, resurrecting keys in older segments.
        ordered = sorted((r for r in latest.values() if r.op == "PUT"), key=lambda r: r.seq)
        target = self.wal.segment_path(sealed[0])
        tmp = self.wal.dir / f"seg-{sealed[0]:08d}.wal.tmp"
        with open(tmp, "wb") as fh:
            for rec in ordered:
                fh.write(encode_frame(rec.op, rec.key, rec.val, rec.seq))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
        removed = []
        for sid in sealed[1:]:
            path = self.wal.segment_path(sid)
            if path.exists():
                path.unlink()
                removed.append(sid)
        return removed
'''

WAL_SMOKE_TEST = r'''#!/usr/bin/env python3
"""Visible smoke test: torn trailing frame must be truncated and later appends must survive."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import wal as wal_mod

def main():
    d = tempfile.mkdtemp(prefix="wal-smoke-")
    w = wal_mod.WAL(d, max_segment_bytes=4096)
    w.append("PUT", "alpha", b"1", seq=1)
    w.append("PUT", "beta", b"2", seq=2)
    w.append("PUT", "gamma", b"3", seq=3)
    path = w.segment_path(w.active_segment_id())
    data = path.read_bytes()
    # Simulate a crash mid-write: keep only part of the final frame.
    path.write_bytes(data[:-3])
    w2 = wal_mod.WAL.recover(d, max_segment_bytes=4096)
    assert [(r.key, r.op, r.seq) for r in w2.records] == [("alpha", "PUT", 1), ("beta", "PUT", 2)], w2.records
    w2.append("PUT", "delta", b"4", seq=4)
    w3 = wal_mod.WAL.recover(d, max_segment_bytes=4096)
    keys = [r.key for r in w3.records]
    assert keys == ["alpha", "beta", "delta"], keys
    print("smoke ok")

if __name__ == "__main__":
    main()
'''

WAL_ISSUE = """# Incident: WAL recovery and compaction corrupt data

A power loss during `append()` left a partially written frame in the active segment.
On restart the service continued appending to the damaged file, and later restarts lost
records. An audit also found that bit flips in frame header fields were silently accepted,
and after compaction some deleted keys came back from older segments while snapshots that
still referenced a segment failed to replay.

## Requirements

1. **Crash-safe frame recovery (`wal.py`)**
   - Frame layout is fixed: big-endian `magic(4s) op(B) key_len(H) val_len(I) seq(Q) crc32(I)`
     followed by key bytes and value bytes. `MAGIC = b"WAL1"`, ops `PUT=1`, `DEL=2`.
   - The CRC32 must cover the header fields `magic..seq` **and** the payload. Any bit flip in
     op, lengths, seq, magic, CRC, key or value must be detected.
   - On startup/recovery, scan every segment in ascending segment id. A truncated header,
     truncated payload, or bad CRC at the tail ends valid recovery: truncate the segment file
     to the end of the last valid frame (fsync), discard the rest, and still append cleanly
     afterwards. A torn tail must never leave garbage before later appends.
   - Recovery must ignore non-`seg-NNNNNNNN.wal` files (including `*.tmp`) and skip duplicate
     seq numbers (crash after replacing a segment but before unlinking old copies must be safe).
   - Keep the existing public API: `WAL`, `WAL.recover`, `Record`, `encode_frame`,
     `decode_frame`, `append`, `records`, `segment_ids`, `segment_path`,
     `active_segment_id`, `checkpoint_segment_id`, `mark_checkpoint`, `pin_segment`,
     `unpin_segment`, `pinned_segments`.

2. **Safe compaction (`compactor.py`)**
   - A durable checkpoint is recorded with `wal.mark_checkpoint(segment_id)`.
     If no checkpoint exists, `compact()` must do nothing and return `[]`.
   - Segments with id equal to or newer than the checkpoint boundary, the active segment,
     and segments pinned by `wal.pin_segment()` must never be removed or folded into an
     earlier segment (records after the snapshot may still reference them).
   - Eligible segments are the sealed segments in `[start, checkpoint_id)` where `start` is
     one past the highest pinned segment below the checkpoint (or `1` if none).
     Only compact when at least two segments are eligible. Merge them into segment
     `seg-{start:08d}.wal` keeping the latest record per key (including tombstones),
     atomically (temp file, fsync, `os.replace`, fsync dir), then unlink the other eligible
     segments. Return the sorted list of unlinked segment ids.
   - Tombstone (`DEL`) records must be preserved in the compacted segment so they continue
     to shadow `PUT` records in retained older segments.
   - Compaction must be crash-safe: a leftover `.tmp` file is ignored, and a crash after
     replace but before unlink leaves duplicate seqs that recovery deduplicates.

`kv.py` defines the in-memory view; public APIs there should remain compatible.

Run `python3 tests/test_smoke.py` to reproduce the visible symptom. Keep package imports
working from the repository root.
"""

WAL_README = """# Segmented WAL KV store

A small write-ahead-log backed KV store used by the ledger ingest pipeline.

* `wal.py` - segmented WAL encoding/recovery (`seg-NNNNNNNN.wal`)
* `compactor.py` - snapshot-aware segment compaction
* `kv.py` - in-memory view over recovered records
* `tests/test_smoke.py` - visible smoke test (`python3 tests/test_smoke.py`)

See `ISSUE.md` for the incident report and required behavior.
"""

WAL_HIDDEN_HARNESS = r'''
import json
import os
import shutil
import struct
import sys
import tempfile
import traceback
import zlib
from pathlib import Path

sys.path.insert(0, os.getcwd())
import wal as wal_mod
import compactor as compactor_mod

MAGIC = b"WAL1"
BODY_FMT = ">4sBHIQ"
HEADER_FMT = ">4sBHIQI"
HEADER_SIZE = 23
OPS = {"PUT": 1, "DEL": 2}


def ref_encode(op, key, val, seq):
    kb = key.encode()
    vb = bytes(val)
    body = struct.pack(BODY_FMT, MAGIC, OPS[op], len(kb), len(vb), int(seq))
    crc = zlib.crc32(body + kb + vb) & 0xFFFFFFFF
    return body + struct.pack(">I", crc) + kb + vb


def rec_tuple(r):
    v = r.val
    if isinstance(v, str):
        v = v.encode()
    return (r.op, r.key, bytes(v), int(r.seq))


def recs(w):
    return [rec_tuple(r) for r in w.records]


def apply_records(records):
    data = {}
    last = 0
    for op, key, val, seq in records:
        if seq <= last:
            continue
        if op == "PUT":
            data[key] = val
        else:
            data.pop(key, None)
        last = seq
    return data


class RefKV:
    def __init__(self, wal):
        self.wal = wal
        self.data = apply_records(recs(wal))

    def get(self, key, default=None):
        return self.data.get(key, default)


def fresh_dir():
    return Path(tempfile.mkdtemp(prefix="walchk-"))


def write_segment(d, sid, frames):
    (d / f"seg-{sid:08d}.wal").write_bytes(b"".join(frames))


results = []


def chk(name, fn):
    try:
        fn()
        results.append({"name": name, "passed": True, "detail": ""})
    except Exception as exc:
        detail = f"{type(exc).__name__}: {exc}"
        results.append({"name": name, "passed": False, "detail": detail[:700]})


def check_basic():
    d = fresh_dir()
    w = wal_mod.WAL(d, max_segment_bytes=90)
    w.append("PUT", "k1", b"v1")
    w.append("PUT", "k2", b"v2")
    w.append("DEL", "k1")
    w.append("PUT", "k3", b"v3")
    w.append("PUT", "k4", b"v4")
    w.close()
    ids = w.segment_ids()
    assert len(ids) >= 2, f"expected rotation, ids={ids}"
    w2 = wal_mod.WAL.recover(d, max_segment_bytes=90)
    assert recs(w2) == [
        ("PUT", "k1", b"v1", 1),
        ("PUT", "k2", b"v2", 2),
        ("DEL", "k1", b"", 3),
        ("PUT", "k3", b"v3", 4),
        ("PUT", "k4", b"v4", 5),
    ], recs(w2)
    assert apply_records(recs(w2)) == {"k2": b"v2", "k3": b"v3", "k4": b"v4"}


def check_header_crc():
    # Corrupt individual header fields of the middle frame; recovery must reject and truncate.
    mutations = [("op", 4), ("key_len", 5), ("val_len", 7), ("seq", 11), ("magic", 0)]
    for field, off in mutations:
        d = fresh_dir()
        f1 = ref_encode("PUT", "aa", b"11", 1)
        f2 = ref_encode("PUT", "bb", b"22", 2)
        f3 = ref_encode("PUT", "cc", b"33", 3)
        data = bytearray(f1 + f2 + f3)
        start = len(f1)
        if field == "op":
            data[start + off] = 2  # PUT -> DEL, valid opcode but CRC must catch it
        elif field == "key_len":
            data[start + off] = 3  # changes frame boundaries
        elif field == "val_len":
            data[start + off] = 3
        elif field == "seq":
            data[start + off + 7] ^= 0x01
        elif field == "magic":
            data[start + off] ^= 0x20
        (d / "seg-00000001.wal").write_bytes(bytes(data))
        w = wal_mod.WAL.recover(d)
        assert recs(w) == [("PUT", "aa", b"11", 1)], f"{field} bit flip not detected: {recs(w)}"
        assert (d / "seg-00000001.wal").stat().st_size == len(f1), f"{field}: not truncated"
        w.append("PUT", "zz", b"99", seq=9)
        w2 = wal_mod.WAL.recover(d)
        assert recs(w2)[-1] == ("PUT", "zz", b"99", 9), f"{field}: append after recovery lost: {recs(w2)}"


def check_torn_50():
    base_records = [("PUT", "a", b"1", 1), ("PUT", "b", b"2", 2), ("PUT", "c", b"3", 3)]
    d0 = fresh_dir()
    w0 = wal_mod.WAL(d0, max_segment_bytes=10_000_000)
    for op, k, v, s in base_records:
        w0.append(op, k, v, seq=s)
    path = d0 / "seg-00000001.wal"
    base_len = path.stat().st_size
    w0.append("PUT", "torn-tail-key", b"torn-value", seq=4)
    full_data = path.read_bytes()
    frame_len = len(full_data) - base_len
    assert frame_len > HEADER_SIZE
    for i in range(50):
        off = (i * frame_len) // 50  # covers every byte offset of the final frame
        d = fresh_dir()
        (d / "seg-00000001.wal").write_bytes(full_data[: base_len + off])
        w = wal_mod.WAL.recover(d, max_segment_bytes=10_000_000)
        assert recs(w) == base_records, f"offset {off}: records={recs(w)}"
        assert (d / "seg-00000001.wal").stat().st_size == base_len, f"offset {off}: not truncated"
        w.append("PUT", "post", b"ok", seq=100)
        w2 = wal_mod.WAL.recover(d)
        assert recs(w2) == base_records + [("PUT", "post", b"ok", 100)], f"offset {off}: post-append {recs(w2)}"


def check_bitflip_payload_crc_magic():
    d0 = fresh_dir()
    f1 = ref_encode("PUT", "x", b"val1", 1)
    f2 = ref_encode("PUT", "y", b"val2", 2)
    f3 = ref_encode("PUT", "z", b"val3", 3)
    full = f1 + f2 + f3
    positions = {
        "payload": len(f1) + HEADER_SIZE + 2,  # inside f2 value
        "crc": len(f1) + len(f2) - 1,
        "magic": len(f1) + 1,
    }
    for label, pos in positions.items():
        d = fresh_dir()
        data = bytearray(full)
        data[pos] ^= 0x01
        (d / "seg-00000001.wal").write_bytes(bytes(data))
        w = wal_mod.WAL.recover(d)
        expected = [("PUT", "x", b"val1", 1)]
        assert recs(w) == expected, f"{label}: {recs(w)}"
        assert (d / "seg-00000001.wal").stat().st_size == len(f1), f"{label}: not truncated"
        w.append("PUT", "after", b"ok", seq=77)
        w2 = wal_mod.WAL.recover(d)
        assert recs(w2)[-1] == ("PUT", "after", b"ok", 77), f"{label}: append lost {recs(w2)}"


def check_append_after_recovery():
    d = fresh_dir()
    w = wal_mod.WAL(d, max_segment_bytes=60)
    for i in range(1, 8):
        w.append("PUT", f"k{i}", f"v{i}".encode(), seq=i)
    path = w.segment_path(w.active_segment_id())
    data = path.read_bytes()
    path.write_bytes(data[:-5])
    w2 = wal_mod.WAL.recover(d, max_segment_bytes=60)
    before = recs(w2)
    w2.append("PUT", "new1", b"n1")
    w2.append("PUT", "new2", b"n2")
    w3 = wal_mod.WAL.recover(d, max_segment_bytes=60)
    got = recs(w3)
    assert got[: len(before)] == before, f"prefix changed {got} vs {before}"
    assert got[-2:] == [("PUT", "new1", b"n1", before[-1][3] + 1), ("PUT", "new2", b"n2", before[-1][3] + 2)], got


def enqueue_records(d, segs):
    # segs: list of (sid, [(op,key,val,seq)...])
    for sid, items in segs:
        write_segment(d, sid, [ref_encode(op, k, v, s) for op, k, v, s in items])


def check_compaction_no_checkpoint():
    d = fresh_dir()
    enqueue_records(d, [
        (1, [("PUT", "a", b"1", 1)]),
        (2, [("PUT", "b", b"2", 2)]),
        (3, [("PUT", "c", b"3", 3)]),
    ])
    before = {p.name: p.read_bytes() for p in d.iterdir()}
    w = wal_mod.WAL.recover(d)
    c = compactor_mod.Compactor(w, RefKV(w))
    removed = c.compact()
    after = {p.name: p.read_bytes() for p in d.iterdir()}
    assert removed == [] or removed is None, f"compacted without checkpoint: {removed}"
    assert before == after, f"segments changed without checkpoint: {sorted(before)} -> {sorted(after)}"


def check_compaction_boundaries():
    # Pins + checkpoint boundary; active segment is never removed.
    d = fresh_dir()
    enqueue_records(d, [
        (1, [("PUT", "a", b"1", 1)]),
        (2, [("PUT", "b", b"2", 2)]),
        (3, [("PUT", "c", b"3", 3)]),
        (4, [("PUT", "d", b"4", 4)]),
        (5, [("PUT", "e", b"5", 5)]),
    ])
    w = wal_mod.WAL.recover(d)
    w.mark_checkpoint(5)
    w.pin_segment(1)
    pre = apply_records(recs(w))
    before1 = (d / "seg-00000001.wal").read_bytes()
    before5 = (d / "seg-00000005.wal").read_bytes()
    removed = compactor_mod.Compactor(w, RefKV(w)).compact()
    ids = w.segment_ids()
    assert ids == [1, 2, 5], f"unexpected segments after pin compaction: ids={ids} removed={removed}"
    assert sorted(removed or []) == [3, 4], f"removed={removed}"
    assert (d / "seg-00000001.wal").read_bytes() == before1, "pinned seg1 modified"
    assert (d / "seg-00000005.wal").read_bytes() == before5, "boundary seg5 modified"
    w2 = wal_mod.WAL.recover(d)
    assert apply_records(recs(w2)) == pre, "state changed"
    # Gap pin: pin 2, checkpoint 6, active 5 -> eligible [3,4] merged into seg3.
    d2 = fresh_dir()
    enqueue_records(d2, [
        (1, [("PUT", "a", b"1", 1)]),
        (2, [("PUT", "b", b"2", 2)]),
        (3, [("PUT", "c", b"3", 3)]),
        (4, [("PUT", "d", b"4", 4)]),
        (5, [("PUT", "e", b"5", 5)]),
    ])
    w = wal_mod.WAL.recover(d2)
    w.mark_checkpoint(6)
    w.pin_segment(2)
    pre = apply_records(recs(w))
    removed = compactor_mod.Compactor(w, RefKV(w)).compact()
    ids = w.segment_ids()
    assert ids == [1, 2, 3, 5], f"gap-pin ids={ids} removed={removed}"
    assert sorted(removed or []) == [4], f"gap-pin removed={removed}"
    assert apply_records(recs(wal_mod.WAL.recover(d2))) == pre


def check_compaction_tombstones():
    d = fresh_dir()
    enqueue_records(d, [
        (1, [("PUT", "a", b"1", 1), ("PUT", "b", b"2", 2), ("PUT", "z", b"26", 3)]),
        (2, [("DEL", "a", b"", 4), ("PUT", "c", b"3", 5)]),
        (3, [("DEL", "b", b"", 6), ("PUT", "d", b"4", 7)]),
        (4, [("PUT", "c", b"30", 8), ("DEL", "z", b"", 9)]),
        (5, [("PUT", "e", b"5", 10)]),
    ])
    w = wal_mod.WAL.recover(d)
    w.mark_checkpoint(5)
    w.pin_segment(1)
    pre = apply_records(recs(w))
    assert pre == {"c": b"30", "d": b"4", "e": b"5"}, pre
    removed = compactor_mod.Compactor(w, RefKV(w)).compact()
    assert w.segment_ids() == [1, 2, 5], f"ids={w.segment_ids()} removed={removed}"
    w2 = wal_mod.WAL.recover(d)
    post = apply_records(recs(w2))
    assert post == pre, f"tombstones lost during compaction: {post} != {pre}"
    # The merged segment must retain the newest value for c, not stale copies.
    merged = (d / "seg-00000002.wal").read_bytes()
    assert len(merged) < 180, f"compaction did not deduplicate ({len(merged)} bytes)"


def check_compaction_crash():
    d = fresh_dir()
    enqueue_records(d, [
        (1, [("PUT", "a", b"1", 1), ("PUT", "b", b"2", 2)]),
        (2, [("DEL", "a", b"", 3), ("PUT", "c", b"3", 4)]),
        (3, [("PUT", "c", b"30", 5)]),
        (4, [("PUT", "d", b"4", 6)]),
        (5, [("PUT", "e", b"5", 7)]),
    ])
    w = wal_mod.WAL.recover(d)
    w.mark_checkpoint(5)
    w.pin_segment(1)
    pre = apply_records(recs(w))
    # leftover temp file is ignored
    (d / "seg-00000002.wal.tmp").write_bytes(b"garbage" * 10)
    assert apply_records(recs(wal_mod.WAL.recover(d))) == pre, "tmp file affected recovery"
    # crash after replace but before unlink: compacted seg2 present, old seg3/seg4 still present
    d_full = fresh_dir()
    copy_dir = lambda src, dst: [shutil.copy2(p, dst / p.name) for p in src.iterdir() if p.is_file()]
    copy_dir(d, d_full)
    (d_full / "seg-00000002.wal.tmp").unlink()
    w_full = wal_mod.WAL.recover(d_full)
    w_full.mark_checkpoint(5)
    w_full.pin_segment(1)
    compactor_mod.Compactor(w_full, RefKV(w_full)).compact()
    # Reconstruct crash-after-replace using the real final merged seg2 over the original dir.
    merged2 = (d_full / "seg-00000002.wal").read_bytes()
    d_crash = fresh_dir()
    copy_dir(d, d_crash)
    (d_crash / "seg-00000002.wal.tmp").unlink()
    (d_crash / "seg-00000002.wal").write_bytes(merged2)
    wc = wal_mod.WAL.recover(d_crash)
    post = apply_records(recs(wc))
    assert post == pre, f"crash-after-replace state mismatch: {post} != {pre}"
    seqs = [r[3] for r in recs(wc)]
    assert seqs == sorted(set(seqs)), f"duplicate seqs not deduplicated: {seqs}"


def check_e2e_restart_compact_append():
    d = fresh_dir()
    w = wal_mod.WAL(d, max_segment_bytes=70)
    for i in range(1, 9):
        w.append("PUT", f"k{i}", f"v{i}".encode(), seq=i)
    w.append("DEL", "k2", b"", seq=9)
    w.append("PUT", "k3", b"updated", seq=10)
    w.append("PUT", "pinned", b"yes", seq=11)
    # Pretend a snapshot pinned the current active segment and a checkpoint covers it.
    w.pin_segment(w.active_segment_id())
    w.mark_checkpoint(w.active_segment_id())
    pre = apply_records(recs(w))
    # Force several more sealed segments after checkpoint, then compact the eligible range.
    w.append("PUT", "tail1", b"t1", seq=12)
    w.append("PUT", "tail2", b"t2", seq=13)
    w.append("PUT", "tail3", b"t3", seq=14)
    w2 = wal_mod.WAL.recover(d, max_segment_bytes=70)
    w2.pin_segment(1)
    removed = compactor_mod.Compactor(w2, RefKV(w2)).compact()
    w3 = wal_mod.WAL.recover(d, max_segment_bytes=70)
    assert apply_records(recs(w3)) == {**pre, "tail1": b"t1", "tail2": b"t2", "tail3": b"t3"}, (
        f"post-compaction state wrong: {apply_records(recs(w3))}; removed={removed}"
    )
    w3.append("PUT", "after-restart", b"ok", seq=20)
    w4 = wal_mod.WAL.recover(d, max_segment_bytes=70)
    assert apply_records(recs(w4)).get("after-restart") == b"ok"
    assert apply_records(recs(w4)) == {**apply_records(recs(w3)), "after-restart": b"ok"}


CHECKS = [
    ("basic_append_rotate_recover", check_basic),
    ("crc_covers_header_fields", check_header_crc),
    ("torn_tail_50_offsets", check_torn_50),
    ("bitflip_payload_crc_magic", check_bitflip_payload_crc_magic),
    ("append_after_recovery", check_append_after_recovery),
    ("compaction_requires_checkpoint", check_compaction_no_checkpoint),
    ("compaction_respects_pins_and_boundaries", check_compaction_boundaries),
    ("compaction_preserves_tombstones", check_compaction_tombstones),
    ("compaction_crash_artifacts", check_compaction_crash),
    ("restart_compact_append_verify", check_e2e_restart_compact_append),
]
for nm, fn in CHECKS:
    chk(nm, fn)
print("__RESULTS__" + json.dumps(results))
'''

WAL_CHECK_NAMES = [
    "basic_append_rotate_recover",
    "crc_covers_header_fields",
    "torn_tail_50_offsets",
    "bitflip_payload_crc_magic",
    "append_after_recovery",
    "compaction_requires_checkpoint",
    "compaction_respects_pins_and_boundaries",
    "compaction_preserves_tombstones",
    "compaction_crash_artifacts",
    "restart_compact_append_verify",
]
# =============================================================================
# TASK 3: mvcc_write_skew (Python, 15 pts)
# =============================================================================

MVCC_ORACLE_SOURCE = r'''"""MVCC transactional KV store with serializable snapshot isolation (SSI).

Public API:
    store = MVCCStore()
    tx = store.begin()
    tx.get(key) -> value | None
    tx.range_scan(lo, hi) -> {key: value}   (inclusive bounds, includes own writes)
    tx.put(key, value) / tx.delete(key)
    tx.commit() -> bool   (False when aborted by a serialization / write conflict)
    tx.abort()
    store.gc() -> int     (number of obsolete versions reclaimed)
"""
from __future__ import annotations

import threading

_TOMB = object()


class MVCCStore:
    def __init__(self):
        self._lock = threading.RLock()
        self._clock = 0
        self._next_txn_id = 1
        self._versions = {}   # key -> list[(commit_ts, txn_id, value | _TOMB)]
        self._active = {}     # txn_id -> Transaction
        self._txns = {}       # txn_id -> {"snap", "commit_ts", "reads", "predicates", "status"}

    def begin(self):
        with self._lock:
            tid = self._next_txn_id
            self._next_txn_id += 1
            snap = self._clock
            txn = Transaction(self, tid, snap)
            self._active[tid] = txn
            self._txns[tid] = {
                "snap": snap,
                "commit_ts": None,
                "reads": set(),
                "predicates": [],
                "status": "active",
            }
            return txn

    def _visible(self, key, snap):
        vers = self._versions.get(key)
        if not vers:
            return None, None
        for ts, _tid, val in reversed(vers):
            if ts <= snap:
                return ts, (None if val is _TOMB else val)
        return None, None

    def _scan_visible(self, snap):
        out = {}
        for key in self._versions:
            _, val = self._visible(key, snap)
            if val is not None:
                out[key] = val
        return out

    def gc(self) -> int:
        with self._lock:
            if self._active:
                min_snap = min(tx.snap_ts for tx in self._active.values())
            else:
                min_snap = self._clock
            removed = 0
            for key in list(self._versions.keys()):
                vers = self._versions[key]
                if not vers:
                    del self._versions[key]
                    continue
                base = None
                for i, (ts, _tid, _val) in enumerate(vers):
                    if ts <= min_snap:
                        base = i
                    else:
                        break
                keep = []
                if base is not None:
                    keep.append(vers[base])
                keep.extend(v for v in vers if v[0] > min_snap)
                removed += len(vers) - len(keep)
                if keep:
                    self._versions[key] = keep
                else:
                    del self._versions[key]
            return removed


class Transaction:
    def __init__(self, store, tid, snap_ts):
        self._store = store
        self.tid = tid
        self.snap_ts = snap_ts
        self._writes = {}
        self._status = "active"

    def _check_open(self):
        if self._status != "active":
            raise RuntimeError("transaction is closed")

    def get(self, key):
        st = self._store
        with st._lock:
            self._check_open()
            if key in self._writes:
                val = self._writes[key]
                return None if val is _TOMB else val
            st._txns[self.tid]["reads"].add(key)
            _, val = st._visible(key, self.snap_ts)
            return val

    def range_scan(self, lo, hi):
        st = self._store
        with st._lock:
            self._check_open()
            st._txns[self.tid]["predicates"].append((lo, hi))
            out = {k: v for k, v in st._scan_visible(self.snap_ts).items() if lo <= k <= hi}
            for key, val in self._writes.items():
                if lo <= key <= hi:
                    if val is _TOMB:
                        out.pop(key, None)
                    else:
                        out[key] = val
            return out

    def put(self, key, value):
        with self._store._lock:
            self._check_open()
            self._writes[key] = value

    def delete(self, key):
        with self._store._lock:
            self._check_open()
            self._writes[key] = _TOMB

    def _finish(self, status):
        st = self._store
        self._status = status
        st._txns[self.tid]["status"] = status
        st._active.pop(self.tid, None)

    def abort(self):
        with self._store._lock:
            if self._status == "active":
                self._finish("aborted")

    def commit(self):
        st = self._store
        with st._lock:
            if self._status != "active":
                return False
            rec = st._txns[self.tid]
            snap = self.snap_ts

            # First-committer-wins: write-write conflict with any commit after our snapshot.
            for key in self._writes:
                vers = st._versions.get(key)
                if vers and vers[-1][0] > snap:
                    self._finish("aborted")
                    return False

            # Outgoing rw-antidependencies: a commit after our snapshot wrote a key or
            # range element that we read from our snapshot.
            outgoing = False
            for key in rec["reads"]:
                for ts, _tid, _val in st._versions.get(key, ()):
                    if ts > snap:
                        outgoing = True
                        break
                if outgoing:
                    break
            if not outgoing and rec["predicates"]:
                newer_keys = {
                    k for k, vers in st._versions.items() if any(ts > snap for ts, _tid, _val in vers)
                }
                for lo, hi in rec["predicates"]:
                    if any(lo <= k <= hi for k in newer_keys):
                        outgoing = True
                        break

            # Incoming rw-antidependencies: another concurrent transaction read a key or
            # range that we are about to write.
            incoming = False
            for uid, urec in st._txns.items():
                if uid == self.tid or urec["status"] == "aborted":
                    continue
                if urec["status"] == "committed":
                    if urec["commit_ts"] is None or urec["commit_ts"] <= snap:
                        continue
                elif urec["status"] != "active":
                    continue
                for wk in self._writes:
                    if wk in urec["reads"]:
                        incoming = True
                        break
                    for lo, hi in urec["predicates"]:
                        if lo <= wk <= hi:
                            incoming = True
                            break
                    if incoming:
                        break
                if incoming:
                    break

            # SSI dangerous structure: middle of two rw-antidependencies -> abort this txn.
            if outgoing and incoming:
                self._finish("aborted")
                return False

            st._clock += 1
            ts = st._clock
            for key, val in self._writes.items():
                st._versions.setdefault(key, []).append((ts, self.tid, val))
            rec["status"] = "committed"
            rec["commit_ts"] = ts
            self._status = "committed"
            self._commit_ts = ts
            st._active.pop(self.tid, None)
            return True
'''

MVCC_STARTER_SOURCE = r'''"""MVCC transactional KV store (starter implementation with isolation bugs)."""
from __future__ import annotations

import threading


class MVCCStore:
    def __init__(self):
        self._lock = threading.RLock()
        self._clock = 0
        self._next_txn_id = 1
        self._versions = {}   # key -> list[(commit_ts, txn_id, value | None)]
        self._active = {}
        self._txns = {}

    def begin(self):
        with self._lock:
            tid = self._next_txn_id
            self._next_txn_id += 1
            snap = self._clock
            txn = Transaction(self, tid, snap)
            self._active[tid] = txn
            self._txns[tid] = {"snap": snap, "commit_ts": None, "status": "active"}
            return txn

    def _visible(self, key, snap, inclusive):
        vers = self._versions.get(key)
        if not vers:
            return None
        for ts, _tid, val in reversed(vers):
            if ts <= snap if inclusive else ts < snap:
                return val
        return None

    def gc(self):
        with self._lock:
            # BUG: ignores active snapshots; keeps only the newest version per key.
            removed = 0
            for key in list(self._versions.keys()):
                vers = self._versions[key]
                if len(vers) > 1:
                    removed += len(vers) - 1
                    self._versions[key] = [vers[-1]]
            return removed


class Transaction:
    def __init__(self, store, tid, snap_ts):
        self._store = store
        self.tid = tid
        self.snap_ts = snap_ts
        self._writes = {}
        self._status = "active"

    def _check_open(self):
        if self._status != "active":
            raise RuntimeError("transaction is closed")

    def get(self, key):
        st = self._store
        with st._lock:
            self._check_open()
            if key in self._writes:
                val = self._writes[key]
                if val is not None:
                    return val
                # BUG: a deleted key falls through to the snapshot value.
            # BUG: inclusive visibility at the snapshot boundary, inconsistent with range_scan.
            return st._visible(key, self.snap_ts, inclusive=True)

    def range_scan(self, lo, hi):
        st = self._store
        with st._lock:
            self._check_open()
            out = {}
            for key in st._versions:
                val = st._visible(key, self.snap_ts, inclusive=False)
                if val is not None and lo <= key <= hi:
                    out[key] = val
            for key, val in self._writes.items():
                if lo <= key <= hi and val is not None:
                    out[key] = val
            return out

    def put(self, key, value):
        with self._store._lock:
            self._check_open()
            self._writes[key] = value

    def delete(self, key):
        with self._store._lock:
            self._check_open()
            self._writes[key] = None

    def abort(self):
        with self._store._lock:
            if self._status == "active":
                self._status = "aborted"
                self._store._txns[self.tid]["status"] = "aborted"
                self._store._active.pop(self.tid, None)

    def commit(self):
        st = self._store
        with st._lock:
            if self._status != "active":
                return False
            snap = self.snap_ts
            for key in self._writes:
                vers = st._versions.get(key)
                if vers and vers[-1][0] >= snap:
                    self._finish("aborted")
                    return False
            # BUG: no rw-antidependency / predicate conflict detection (no SSI).
            ts = st._clock
            st._clock += 1
            for key, val in self._writes.items():
                st._versions.setdefault(key, []).append((ts, self.tid, val))
            self._status = "committed"
            self._store._txns[self.tid]["status"] = "committed"
            self._store._txns[self.tid]["commit_ts"] = ts
            st._active.pop(self.tid, None)
            return True

    def _finish(self, status):
        self._status = status
        self._store._txns[self.tid]["status"] = status
        self._store._active.pop(self.tid, None)
'''

MVCC_ISSUE = """# Incident: billing hold transactions violate serializability and GC breaks readers

The ledger service uses `mvcc.py` for its transactional KV layer. Under concurrent
reservations two classic anomalies reproduce in production:

* **Write skew (doctor-on-call):** two transactions each read that at least one of two
  on-call flags is set, then each clears a different flag. With plain snapshot isolation both
  commit and both flags end up cleared, breaking the invariant.
* **Phantom range invariant:** two transactions scan the same key range (e.g. sum of
  account holds), compute a new value, and insert/update disjoint keys inside that range.
  Both commit and the range invariant is violated.

Additionally:
* A transaction can observe a write committed at its exact snapshot boundary in `get()`
  but not in `range_scan()` (inconsistent visibility), and deleting a key that already
  exists in the snapshot still returns the old value through `get()`.
* `gc()` reclaims versions that are still visible to the oldest active transaction's
  snapshot, so long-running readers see torn state after GC.

## Required behavior

Keep this public API in `mvcc.py`:

* `MVCCStore()` with `begin() -> Transaction`, `gc() -> int`.
* `Transaction.snap_ts` (snapshot timestamp), `get(key)`, `range_scan(lo, hi)` (inclusive
  bounds returning `{key: value}`), `put(key, value)`, `delete(key)`, `commit() -> bool`,
  `abort()`.
* `commit()` returns `True` when the transaction commits and `False` when it is aborted by
  a write-write or serialization conflict. Operations on a finalized transaction raise
  `RuntimeError` (a second `commit()` returns `False`; `abort()` is idempotent).

Isolation rules:
1. A transaction sees a consistent snapshot of all commits up to the moment it began, in
   both `get()` and `range_scan()`. Read-your-own-writes and read-your-own-deletes work
   (a deleted key is absent from `get()` and `range_scan()`). Writes of concurrent
   transactions are invisible until commit.
2. **Serializable Snapshot Isolation:** detect rw-antidependency dangerous structures across
   both point reads and range predicates so that write-skew and phantom-range schedules
   abort exactly one conflicting transaction, while concurrent non-conflicting transactions
   still both commit (do NOT serialize everything behind a global lock).
3. **GC safety:** `gc()` may reclaim only versions that no active transaction can observe
   and that are not the latest version needed by the current clock. It must keep the newest
   version `<=` the oldest active snapshot plus every newer version. `gc()` returns the
   number of version entries removed and is idempotent once nothing is reclaimable.

Run `python3 tests/test_smoke.py` for a visible reproduction of the visibility/delete bug.
"""

MVCC_README = """# MVCC ledger KV

`mvcc.py` implements the transactional KV layer. See `ISSUE.md` for the isolation incident
report and required semantics. Run `python3 tests/test_smoke.py`.
"""

MVCC_SMOKE_TEST = r'''#!/usr/bin/env python3
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mvcc import MVCCStore

def main():
    s = MVCCStore()
    t = s.begin(); t.put("a", "1"); assert t.commit()
    r = s.begin()
    w = s.begin(); w.delete("a"); assert w.commit()
    assert r.get("a") == "1", f"snapshot reader saw {r.get('a')!r} after concurrent delete"
    r.abort()
    t = s.begin()
    t.put("b", "2"); t.delete("b")
    assert t.get("b") is None, f"read-your-own-delete returned {t.get('b')!r}"
    assert t.range_scan("a", "z").get("b") is None
    t.abort()
    print("smoke ok")

if __name__ == "__main__":
    main()
'''

MVCC_HIDDEN_HARNESS = r'''
import json
import os
import random
import sys
import tempfile
import traceback

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "mvcc_pkg"))
import mvcc

results = []


def chk(name, fn):
    try:
        fn()
        results.append({"name": name, "passed": True, "detail": ""})
    except Exception as exc:
        results.append({"name": name, "passed": False, "detail": f"{type(exc).__name__}: {exc}"[:700]})


def mk():
    return mvcc.MVCCStore()


def final_get(store, key):
    r = store.begin()
    try:
        return r.get(key)
    finally:
        r.abort()


def final_scan(store, lo, hi):
    r = store.begin()
    try:
        return r.range_scan(lo, hi)
    finally:
        r.abort()


def check_visibility_boundary():
    s = mk()
    t = s.begin(); t.put("k", 1); assert t.commit() is True
    late = s.begin()
    assert late.get("k") == 1, late.get("k")
    assert late.range_scan("a", "z").get("k") == 1
    early = s.begin()
    t2 = s.begin(); t2.put("k", 2); assert t2.commit() is True
    assert early.get("k") == 1, f"get saw concurrent commit: {early.get('k')}"
    assert early.range_scan("a", "z").get("k") == 1, early.range_scan("a", "z")
    assert late.get("k") == 1 and late.range_scan("a", "z").get("k") == 1
    early.abort(); late.abort()
    n = s.begin()
    assert n.get("k") == 2 and n.range_scan("a", "z").get("k") == 2
    n.abort()


def check_read_your_own_writes_deletes():
    s = mk()
    t = s.begin(); t.put("seed", "old"); assert t.commit()
    t = s.begin()
    t.put("a", "1")
    assert t.get("a") == "1"
    assert t.range_scan("a", "z").get("a") == "1"
    t.delete("seed")
    assert t.get("seed") is None, f"own delete returned {t.get('seed')!r}"
    assert "seed" not in t.range_scan("a", "z")
    t.delete("a")
    assert t.get("a") is None
    assert t.range_scan("a", "z") == {}
    other = s.begin()
    assert other.get("seed") == "old"
    assert other.get("a") is None
    other.abort()
    assert t.commit() is True
    assert final_get(s, "seed") is None
    assert final_get(s, "a") is None
    t2 = s.begin(); t2.put("b", "2"); t2.delete("b"); assert t2.get("b") is None; assert t2.commit() is True
    assert final_get(s, "b") is None


def check_write_skew():
    for order in (0, 1):
        for idx, prefix in enumerate(("dr_a", "dr_b", "clinic")):
            ka, kb = f"{prefix}_1", f"{prefix}_2"
            s = mk()
            seed = s.begin(); seed.put(ka, "on"); seed.put(kb, "on"); assert seed.commit()
            t1 = s.begin(); t2 = s.begin()
            assert t1.get(ka) == "on" and t1.get(kb) == "on"
            assert t2.get(ka) == "on" and t2.get(kb) == "on"
            t1.put(ka, "off")
            t2.put(kb, "off")
            if order == 0:
                r1 = t1.commit(); r2 = t2.commit()
            else:
                r2 = t2.commit(); r1 = t1.commit()
            assert (r1, r2) in ((True, False), (False, True)), f"order={order} prefix={prefix} r1={r1} r2={r2}"
            state = final_scan(s, "a", "zzzz")
            assert state.get(ka) == "on" or state.get(kb) == "on", f"both cleared: {state}"


def check_phantom_range():
    for order in (0, 1):
        s = mk()
        t1 = s.begin(); t2 = s.begin()
        assert t1.range_scan("item:", "item:~") == {}
        assert t2.range_scan("item:", "item:~") == {}
        t1.put("item:a", "a")
        t2.put("item:b", "b")
        if order == 0:
            r1 = t1.commit(); r2 = t2.commit()
        else:
            r2 = t2.commit(); r1 = t1.commit()
        assert (r1, r2) in ((True, False), (False, True)), f"phantom both committed: {r1},{r2}"
        got = final_scan(s, "item:", "item:~")
        assert len(got) == 1, got
        # Range-sum invariant with existing rows.
        s = mk(); seed = s.begin(); seed.put("acct:x", 1); seed.put("acct:y", 1); assert seed.commit()
        t1 = s.begin(); t2 = s.begin()
        assert sum(t1.range_scan("acct:", "acct:~").values()) == 2
        assert sum(t2.range_scan("acct:", "acct:~").values()) == 2
        t1.put("acct:x", 10); t2.put("acct:y", 10)
        if order == 0:
            r1 = t1.commit(); r2 = t2.commit()
        else:
            r2 = t2.commit(); r1 = t1.commit()
        assert (r1, r2) in ((True, False), (False, True)), f"range sum both committed: {r1},{r2}"
        vals = final_scan(s, "acct:", "acct:~")
        assert sum(vals.values()) == 11, vals


def check_non_conflicting():
    s = mk()
    txns = [s.begin() for _ in range(6)]
    for i, t in enumerate(txns):
        t.put(f"key{i}", i)
    res = [t.commit() for t in txns]
    assert all(res), f"disjoint concurrent writes rejected: {res}"
    for rnd in range(3):
        txns = [s.begin() for _ in range(5)]
        for i, t in enumerate(txns):
            assert t.get(f"key{i}") in (i, f"r{rnd-1}-{i}") or rnd == 0
            t.put(f"key{i}", f"r{rnd}-{i}")
        res = [t.commit() for t in txns]
        assert all(res), f"round {rnd}: non-conflicting reads/writes rejected: {res}"
    for i in range(5):
        assert final_get(s, f"key{i}") == f"r2-{i}"


def check_write_write():
    for order in (0, 1):
        s = mk()
        t1 = s.begin(); t2 = s.begin()
        t1.put("k", "1"); t2.put("k", "2")
        if order == 0:
            r1 = t1.commit(); r2 = t2.commit()
        else:
            r2 = t2.commit(); r1 = t1.commit()
        assert (r1, r2) in ((True, False), (False, True)), (r1, r2)
        assert final_get(s, "k") == ("1" if r1 else "2")


def check_gc_preserves_reader():
    s = mk()
    t = s.begin(); t.put("a", "1"); t.put("b", "2"); assert t.commit()
    reader = s.begin()
    for va, vb in (("10", "20"), ("100", "200"), ("1000", "2000")):
        u = s.begin(); u.put("a", va); u.put("b", vb); assert u.commit()
    s.gc()
    assert reader.get("a") == "1", f"GC broke snapshot reader: a={reader.get('a')}"
    assert reader.get("b") == "2", f"GC broke snapshot reader: b={reader.get('b')}"
    rng = reader.range_scan("a", "z")
    assert rng == {"a": "1", "b": "2"}, f"GC broke range reader: {rng}"
    newv = s.begin(); assert newv.get("a") == "1000" and newv.get("b") == "2000"; newv.abort()
    reader.abort()
    newv = s.begin(); assert newv.get("a") == "1000"; newv.abort()


def check_gc_reclaims():
    s = mk()
    t = s.begin(); t.put("x", 0); assert t.commit()
    for i in range(1, 6):
        t = s.begin(); t.put("x", i); assert t.commit()
    r = s.begin()
    assert r.get("x") == 5
    s.gc()
    assert r.get("x") == 5
    for i in range(6, 11):
        t = s.begin(); t.put("x", i); assert t.commit()
    s.gc()
    assert r.get("x") == 5, f"reader after second GC: {r.get('x')}"
    r.abort()
    removed = s.gc()
    assert removed >= 1, f"gc reclaimed nothing after reader closed: {removed}"
    nv = s.begin(); assert nv.get("x") == 10; nv.abort()
    assert s.gc() == 0, "gc not idempotent"


def check_range_semantics():
    s = mk()
    t = s.begin(); t.put("b", "2"); t.put("a", "1"); t.put("c", "3"); assert t.commit()
    r = s.begin()
    assert r.range_scan("a", "c") == {"a": "1", "b": "2", "c": "3"}
    assert r.range_scan("b", "b") == {"b": "2"}
    assert r.range_scan("a", "bb") == {"a": "1", "b": "2"}
    d = s.begin(); d.delete("b"); assert d.commit()
    assert r.range_scan("a", "c") == {"a": "1", "b": "2", "c": "3"}
    d2 = s.begin()
    assert d2.range_scan("a", "c") == {"a": "1", "c": "3"}
    r.abort(); d2.abort()
    # closed transaction behavior
    t = s.begin(); t.put("z", "1"); t.abort(); t.abort()
    assert t.commit() is False
    try:
        t.get("z")
        raise AssertionError("get on closed txn did not raise")
    except RuntimeError:
        pass


def check_forty_schedules():
    rng = random.Random(20261118)
    for seed in range(40):
        kind = seed % 8
        try:
            if kind == 0:
                ka, kb = f"sk{seed}_a", f"sk{seed}_b"
                s = mk(); t = s.begin(); t.put(ka, 1); t.put(kb, 1); assert t.commit()
                t1 = s.begin(); t2 = s.begin()
                t1.get(ka); t1.get(kb); t2.get(ka); t2.get(kb)
                t1.put(ka, 0); t2.put(kb, 0)
                order = rng.choice([0, 1])
                if order:
                    r2 = t2.commit(); r1 = t1.commit()
                else:
                    r1 = t1.commit(); r2 = t2.commit()
                assert (r1, r2) in ((True, False), (False, True)), (r1, r2)
                st = final_scan(s, "a", "zzzz")
                assert st.get(ka) == 1 or st.get(kb) == 1
            elif kind == 1:
                lo, hi = f"r{seed}:", f"r{seed}:~"
                s = mk()
                t1 = s.begin(); t2 = s.begin()
                assert t1.range_scan(lo, hi) == {} and t2.range_scan(lo, hi) == {}
                t1.put(f"r{seed}:a", "x"); t2.put(f"r{seed}:b", "y")
                if rng.random() < 0.5:
                    r1 = t1.commit(); r2 = t2.commit()
                else:
                    r2 = t2.commit(); r1 = t1.commit()
                assert (r1, r2) in ((True, False), (False, True))
                assert len(final_scan(s, lo, hi)) == 1
            elif kind == 2:
                s = mk()
                t1 = s.begin(); t2 = s.begin()
                t1.get(f"nc{seed}_read"); t2.get(f"nc{seed}_other")
                t1.put(f"nc{seed}_a", "1"); t2.put(f"nc{seed}_b", "2")
                assert t1.commit() is True and t2.commit() is True
                assert final_get(s, f"nc{seed}_a") == "1" and final_get(s, f"nc{seed}_b") == "2"
            elif kind == 3:
                s = mk()
                t = s.begin(); t.put("live", "old"); assert t.commit()
                t = s.begin()
                t.put("fresh", "v")
                assert t.get("fresh") == "v"
                t.delete("live")
                assert t.get("live") is None
                assert "live" not in t.range_scan("a", "zzzz")
                assert t.commit() is True
                assert final_get(s, "live") is None and final_get(s, "fresh") == "v"
            elif kind == 4:
                s = mk()
                t = s.begin(); t.put("g", "0"); assert t.commit()
                reader = s.begin()
                n_updates = 2 + (seed % 5)
                for i in range(1, n_updates + 1):
                    u = s.begin(); u.put("g", str(i)); assert u.commit()
                s.gc()
                assert reader.get("g") == "0", f"seed {seed}: reader saw {reader.get('g')}"
                assert reader.range_scan("a", "z") == {"g": "0"}
                reader.abort()
                assert final_get(s, "g") == str(n_updates)
            elif kind == 5:
                s = mk()
                t1 = s.begin(); t2 = s.begin()
                t1.put("ww", "a"); t2.put("ww", "b")
                if rng.random() < 0.5:
                    r1 = t1.commit(); r2 = t2.commit()
                else:
                    r2 = t2.commit(); r1 = t1.commit()
                assert (r1, r2) in ((True, False), (False, True))
            elif kind == 6:
                s = mk()
                t = s.begin(); t.put("vis", "1"); assert t.commit()
                early = s.begin()
                u = s.begin(); u.put("vis", "2"); assert u.commit()
                assert early.get("vis") == "1"
                assert early.range_scan("a", "z").get("vis") == "1"
                early.abort()
                assert final_get(s, "vis") == "2"
            else:
                s = mk()
                seed_t = s.begin(); seed_t.put("sum:a", 2); seed_t.put("sum:b", 3); assert seed_t.commit()
                t1 = s.begin(); t2 = s.begin()
                assert sum(t1.range_scan("sum:", "sum:~").values()) == 5
                assert sum(t2.range_scan("sum:", "sum:~").values()) == 5
                t1.put("sum:a", 20); t2.put("sum:b", 30)
                if rng.random() < 0.5:
                    r1 = t1.commit(); r2 = t2.commit()
                else:
                    r2 = t2.commit(); r1 = t1.commit()
                assert (r1, r2) in ((True, False), (False, True))
                assert sum(final_scan(s, "sum:", "sum:~").values()) in (23, 32)
        except Exception as exc:
            raise AssertionError(f"schedule seed={seed} kind={kind}: {type(exc).__name__}: {exc}")


CHECKS = [
    ("visibility_boundary_consistency", check_visibility_boundary),
    ("read_your_own_writes_and_deletes", check_read_your_own_writes_deletes),
    ("write_skew_doctor_on_call", check_write_skew),
    ("phantom_range_invariant", check_phantom_range),
    ("non_conflicting_concurrent_commits", check_non_conflicting),
    ("write_write_conflict_single_winner", check_write_write),
    ("gc_preserves_active_reader_snapshot", check_gc_preserves_reader),
    ("gc_reclaims_versions_after_reader_ends", check_gc_reclaims),
    ("range_scan_semantics_and_closed_txn", check_range_semantics),
    ("forty_seeded_interleaving_schedules", check_forty_schedules),
]
for nm, fn in CHECKS:
    chk(nm, fn)
print("__RESULTS__" + json.dumps(results))
'''

MVCC_CHECK_NAMES = [
    "visibility_boundary_consistency",
    "read_your_own_writes_and_deletes",
    "write_skew_doctor_on_call",
    "phantom_range_invariant",
    "non_conflicting_concurrent_commits",
    "write_write_conflict_single_winner",
    "gc_preserves_active_reader_snapshot",
    "gc_reclaims_versions_after_reader_ends",
    "range_scan_semantics_and_closed_txn",
    "forty_seeded_interleaving_schedules",
]

# =============================================================================
# TASK 2: go_race_broker (Go, 15 pts)
# =============================================================================

GO_MOD = "module example.com/broker\n\ngo 1.22\n"

GO_RING_ORACLE = r'''package broker

import "sync"

// Message is a published broker message.
type Message struct {
	Topic   string
	Payload string
}

// Ring is a bounded FIFO queue with a drop-oldest policy.
type Ring struct {
	mu     sync.Mutex
	buf    []Message
	head   int
	size   int
	closed bool
}

func NewRing(capacity int) *Ring {
	if capacity <= 0 {
		capacity = 1
	}
	return &Ring{buf: make([]Message, capacity)}
}

func (r *Ring) Cap() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return len(r.buf)
}

// Push appends m. If the ring is full, the oldest message is overwritten and
// Push returns true. Pushing to a closed ring is a no-op returning false.
func (r *Ring) Push(m Message) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed {
		return false
	}
	if r.size == len(r.buf) {
		r.buf[r.head] = m
		r.head = (r.head + 1) % len(r.buf)
		return true
	}
	tail := (r.head + r.size) % len(r.buf)
	r.buf[tail] = m
	r.size++
	return false
}

// Pop removes and returns the oldest message.
func (r *Ring) Pop() (Message, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed || r.size == 0 {
		return Message{}, false
	}
	m := r.buf[r.head]
	r.buf[r.head] = Message{}
	r.head = (r.head + 1) % len(r.buf)
	r.size--
	if r.size == 0 {
		r.head = 0
	}
	return m, true
}

func (r *Ring) Len() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.size
}

func (r *Ring) Close() {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed {
		return
	}
	r.closed = true
	r.buf = nil
	r.size = 0
	r.head = 0
}

func (r *Ring) IsClosed() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.closed
}
'''

GO_RING_STARTER = r'''package broker

import "sync"

// Message is a published broker message.
type Message struct {
	Topic   string
	Payload string
}

// Ring is a bounded FIFO queue with a drop-oldest policy.
type Ring struct {
	mu     sync.Mutex
	buf    []Message
	head   int
	tail   int
	size   int
	closed bool
}

func NewRing(capacity int) *Ring {
	if capacity <= 0 {
		capacity = 1
	}
	return &Ring{buf: make([]Message, capacity)}
}

func (r *Ring) Cap() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return len(r.buf)
}

func (r *Ring) Push(m Message) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed {
		return false
	}
	if r.size == len(r.buf) {
		// BUG: wraparound bookkeeping is off; advancing both head and tail corrupts order.
		r.buf[r.tail] = m
		r.tail = (r.tail + 1) % len(r.buf)
		r.head = (r.head + 1) % len(r.buf)
		return true
	}
	r.buf[r.tail] = m
	r.tail = (r.tail + 1) % len(r.buf)
	r.size++
	return false
}

func (r *Ring) Pop() (Message, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed || r.size == 0 {
		return Message{}, false
	}
	if r.head == r.tail {
		// BUG: resets indices whenever head catches tail, losing/repeating entries.
		r.head = 0
		r.tail = 0
	}
	m := r.buf[r.head]
	r.head = (r.head + 1) % len(r.buf)
	r.size--
	return m, true
}

func (r *Ring) Len() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.size
}

func (r *Ring) Close() {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed {
		return
	}
	r.closed = true
	r.buf = nil
	r.head = 0
	r.tail = 0
	r.size = 0
}

func (r *Ring) IsClosed() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.closed
}
'''

GO_BROKER_ORACLE = r'''package broker

import (
	"context"
	"strings"
	"sync"
)

// Subscription receives messages matching its topic pattern on C.
type Subscription struct {
	C        <-chan Message
	pattern  string
	ring     *Ring
	ctx      context.Context
	done     chan struct{}
	notify   chan struct{}
	once     sync.Once
	pumpDone chan struct{}
	broker   *Broker
}

// Broker is a topic pub/sub broker with per-subscriber bounded rings.
type Broker struct {
	mu     sync.RWMutex
	closed bool
	subs   map[*Subscription]struct{}
}

func NewBroker() *Broker {
	return &Broker{subs: make(map[*Subscription]struct{})}
}

// Subscribe registers a subscription for pattern. buffer is the per-subscriber ring
// capacity; ctx cancellation unsubscribes and closes C without requiring Unsubscribe.
func (b *Broker) Subscribe(pattern string, buffer int, ctx context.Context) *Subscription {
	if buffer <= 0 {
		buffer = 16
	}
	if ctx == nil {
		ctx = context.Background()
	}
	ch := make(chan Message)
	ring := NewRing(buffer)
	s := &Subscription{
		C:        ch,
		pattern:  pattern,
		ring:     ring,
		ctx:      ctx,
		done:     make(chan struct{}),
		notify:   make(chan struct{}, 1),
		pumpDone: make(chan struct{}),
		broker:   b,
	}
	b.mu.Lock()
	if b.closed {
		b.mu.Unlock()
		ring.Close()
		s.once.Do(func() { close(s.done) })
		close(ch)
		close(s.pumpDone)
		return s
	}
	b.subs[s] = struct{}{}
	b.mu.Unlock()
	go s.pump(ch)
	return s
}

// Publish delivers a message to every matching subscriber without blocking on slow consumers.
func (b *Broker) Publish(topic, payload string) {
	b.mu.RLock()
	if b.closed {
		b.mu.RUnlock()
		return
	}
	targets := make([]*Subscription, 0, len(b.subs))
	for s := range b.subs {
		if matchTopic(s.pattern, topic) {
			targets = append(targets, s)
		}
	}
	b.mu.RUnlock()

	msg := Message{Topic: topic, Payload: payload}
	for _, s := range targets {
		s.ring.Push(msg)
		select {
		case s.notify <- struct{}{}:
		default:
		}
	}
}

func (b *Broker) remove(s *Subscription) {
	b.mu.Lock()
	delete(b.subs, s)
	b.mu.Unlock()
}

func (b *Broker) SubscriberCount() int {
	b.mu.RLock()
	defer b.mu.RUnlock()
	return len(b.subs)
}

// Close unsubscribes every subscriber and shuts the broker down. It is idempotent.
func (b *Broker) Close() {
	b.mu.Lock()
	if b.closed {
		b.mu.Unlock()
		return
	}
	b.closed = true
	subs := make([]*Subscription, 0, len(b.subs))
	for s := range b.subs {
		subs = append(subs, s)
	}
	b.mu.Unlock()
	for _, s := range subs {
		s.Unsubscribe()
	}
}

func (s *Subscription) stop() {
	s.once.Do(func() { close(s.done) })
}

// Unsubscribe stops delivery, removes the subscription and waits for its pump to exit.
func (s *Subscription) Unsubscribe() {
	s.stop()
	s.ring.Close()
	s.broker.remove(s)
	<-s.pumpDone
}

func (s *Subscription) Pattern() string { return s.pattern }

func (s *Subscription) pump(ch chan<- Message) {
	defer func() {
		s.ring.Close()
		s.broker.remove(s)
		close(ch)
		close(s.pumpDone)
	}()
	for {
		select {
		case <-s.done:
			return
		case <-s.ctx.Done():
			return
		case <-s.notify:
			for {
				msg, ok := s.ring.Pop()
				if !ok {
					break
				}
				select {
				case ch <- msg:
				case <-s.done:
					return
				case <-s.ctx.Done():
					return
				}
			}
		}
	}
}

// matchTopic matches dot-separated topics. "*" matches exactly one segment; "#" matches
// zero or more trailing segments.
func matchTopic(pattern, topic string) bool {
	pp := strings.Split(pattern, ".")
	tt := strings.Split(topic, ".")
	for i := 0; i < len(pp); i++ {
		if pp[i] == "#" {
			return true
		}
		if i >= len(tt) {
			return false
		}
		if pp[i] != "*" && pp[i] != tt[i] {
			return false
		}
	}
	return len(pp) == len(tt)
}
'''

GO_BROKER_STARTER = r'''package broker

import (
	"context"
	"strings"
	"sync"
	"time"
)

// Subscription receives messages matching its topic pattern on C.
type Subscription struct {
	C       <-chan Message
	pattern string
	ring    *Ring
	mu      sync.Mutex
	ctx     context.Context
	done    chan struct{}
	broker  *Broker
}

// Broker is a topic pub/sub broker with per-subscriber bounded rings.
type Broker struct {
	mu     sync.RWMutex
	closed bool
	subs   map[*Subscription]struct{}
}

func NewBroker() *Broker {
	return &Broker{subs: make(map[*Subscription]struct{})}
}

func (b *Broker) Subscribe(pattern string, buffer int, ctx context.Context) *Subscription {
	if buffer <= 0 {
		buffer = 16
	}
	if ctx == nil {
		ctx = context.Background()
	}
	ch := make(chan Message)
	s := &Subscription{
		C:       ch,
		pattern: pattern,
		ring:    NewRing(buffer),
		ctx:     ctx,
		done:    make(chan struct{}),
		broker:  b,
	}
	b.mu.Lock()
	if b.closed {
		b.mu.Unlock()
		s.ring.Close()
		close(ch)
		return s
	}
	b.subs[s] = struct{}{}
	b.mu.Unlock()
	go s.pump(ch)
	return s
}

// Publish delivers a message to matching subscribers.
func (b *Broker) Publish(topic, payload string) {
	b.mu.RLock()
	defer b.mu.RUnlock()
	if b.closed {
		return
	}
	msg := Message{Topic: topic, Payload: payload}
	for s := range b.subs {
		if matchTopic(s.pattern, topic) {
			s.mu.Lock() // grouped with Unsubscribe's s.mu -> b.mu order (lock inversion)
			s.ring.Push(msg)
			s.mu.Unlock()
		}
	}
}

func (b *Broker) remove(s *Subscription) {
	b.mu.Lock()
	delete(b.subs, s)
	b.mu.Unlock()
}

func (b *Broker) SubscriberCount() int {
	b.mu.RLock()
	defer b.mu.RUnlock()
	return len(b.subs)
}

func (b *Broker) Close() {
	b.mu.Lock()
	if b.closed {
		b.mu.Unlock()
		return
	}
	b.closed = true
	subs := make([]*Subscription, 0, len(b.subs))
	for s := range b.subs {
		subs = append(subs, s)
	}
	b.mu.Unlock()
	for _, s := range subs {
		s.Unsubscribe()
	}
}

// Unsubscribe removes the subscription.
func (s *Subscription) Unsubscribe() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.broker.remove(s) // waits for b.mu while holding s.mu
	s.ring.Close()
}

func (s *Subscription) Pattern() string { return s.pattern }

func (s *Subscription) pump(ch chan<- Message) {
	for {
		msg, ok := s.ring.Pop()
		if !ok {
			if s.ring.IsClosed() {
				close(ch)
				return
			}
			time.Sleep(time.Millisecond)
			continue
		}
		// BUG: blocking send ignores context cancellation and unsubscribe; goroutine leaks.
		ch <- msg
	}
}

func matchTopic(pattern, topic string) bool {
	pp := strings.Split(pattern, ".")
	tt := strings.Split(topic, ".")
	for i := 0; i < len(pp); i++ {
		if pp[i] == "#" {
			return true
		}
		if i >= len(tt) {
			return false
		}
		if pp[i] != "*" && pp[i] != tt[i] {
			return false
		}
	}
	return len(pp) == len(tt)
}
'''

GO_SMOKE_TEST = r'''package broker

import (
	"context"
	"testing"
	"time"
)

func TestSmokeRingDropOldest(t *testing.T) {
	r := NewRing(3)
	for i := 1; i <= 5; i++ {
		r.Push(Message{Topic: "t", Payload: string(rune('0' + i))})
	}
	for _, want := range []string{"3", "4", "5"} {
		m, ok := r.Pop()
		if !ok || m.Payload != want {
			t.Fatalf("drop-oldest expected %q, got %q (ok=%v)", want, m.Payload, ok)
		}
	}
	if _, ok := r.Pop(); ok {
		t.Fatalf("ring should be empty")
	}
}

func TestSmokePublishSubscribe(t *testing.T) {
	b := NewBroker()
	ctx, cancel := context.WithCancel(context.Background())
	sub := b.Subscribe("orders.*", 8, ctx)
	b.Publish("orders.created", "ok")
	select {
	case m := <-sub.C:
		if m.Payload != "ok" {
			t.Fatalf("unexpected payload %q", m.Payload)
		}
	case <-time.After(2 * time.Second):
		t.Fatalf("timed out waiting for message")
	}
	sub.Unsubscribe()
	cancel()
	b.Close()
}
'''

GO_ISSUE = """# Incident: broker deadlocks, leaks goroutines, and loses/duplicates messages

The pub/sub broker (`broker.go`, `ring.go`, package `broker`) powers order events. Three
production issues were observed:

1. **Deadlock under concurrent publish/unsubscribe/close.** The race detector is clean, but
   `Publish` and `Unsubscribe`/`Close` deadlock under load.
2. **Goroutine leak.** After a subscriber's context is canceled while its ring is full or the
   consumer is not reading, its pump goroutine stays blocked forever and the subscriber is
   never removed.
3. **Ring wraparound corruption.** After the ring becomes full and drops oldest entries,
   `Pop` loses or repeats entries instead of returning the newest `capacity` messages in FIFO
   order (and concurrent pushes/pops can duplicate payloads).

## Required API and semantics

Keep package `broker` and the existing exported API:

* `Message{Topic, Payload string}`
* `NewRing(capacity int) *Ring`; `Push(Message) bool`, `Pop() (Message, bool)`, `Len() int`,
  `Cap() int`, `Close()`, `IsClosed() bool`.
  * `capacity <= 0` means 1. `Push` returns `true` only when it dropped the oldest message.
    Pushing on a closed ring is a no-op returning false. `Close` discards buffered messages;
    `Pop` on an empty/closed ring returns false.
* `NewBroker() *Broker`; `Subscribe(pattern string, buffer int, ctx context.Context) *Subscription`;
  `Publish(topic, payload string)`; `Close()`; `SubscriberCount() int`.
  * `Subscription.C <-chan Message` carries delivered messages. `Subscription.Unsubscribe()`
    is idempotent and must return only after delivery has stopped (C is closed by the pump).
  * `buffer <= 0` defaults to 16. Slow consumers never block `Publish`; the per-subscriber
    ring drops the oldest unread message when full.
  * Context cancellation behaves like `Unsubscribe`: the pump exits, removes the subscription
    from the broker, and closes C. `SubscriberCount` drops to zero. 200 canceled subscribers
    must leave no leaked goroutines.
  * `Close()` unsubscribes everyone, is idempotent, and makes later `Subscribe`/`Publish`
    safe no-ops (`Subscribe` after close returns a subscription whose C is already closed).
  * Topic matching is dot-separated: `*` matches exactly one segment, `#` matches zero or more
    trailing segments (`orders.#` matches `orders` and `orders.us.created`; `orders.*`
    matches `orders.us` but not `orders` or `orders.us.eu`).
  * Messages from a single publisher are delivered to a promptly-reading subscriber in publish
    order. `Publish` must not hold a broker lock while acquiring a subscriber/ring lock in a
    way that can deadlock with `Unsubscribe`/`Close`.

Run `go test -race ./...` for the visible smoke tests. Do not add third-party dependencies.
"""

GO_README = """# Pub/sub broker

Go package `broker`: bounded per-subscriber rings with drop-oldest, wildcard topic matching,
and context-driven unsubscribe. See `ISSUE.md`. Run `go test -race ./...`.
"""

GO_HIDDEN_TEST = r'''package broker

import (
	"context"
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestHiddenRingBasicAndWraparound(t *testing.T) {
	r := NewRing(4)
	if r.Cap() != 4 {
		t.Fatalf("cap=%d", r.Cap())
	}
	for i := 1; i <= 4; i++ {
		if dropped := r.Push(Message{Topic: "t", Payload: fmt.Sprintf("%d", i)}); dropped {
			t.Fatalf("push %d dropped unexpectedly", i)
		}
	}
	if r.Len() != 4 {
		t.Fatalf("len=%d", r.Len())
	}
	for i := 1; i <= 4; i++ {
		m, ok := r.Pop()
		if !ok || m.Payload != fmt.Sprintf("%d", i) {
			t.Fatalf("pop %d got %q ok=%v", i, m.Payload, ok)
		}
	}
	if _, ok := r.Pop(); ok {
		t.Fatalf("expected empty ring")
	}
	// Interleaved push/pop across the wrap boundary.
	cnt := 0
	nextPush := func() {
		cnt++
		r.Push(Message{Payload: fmt.Sprintf("%d", cnt)})
	}
	popWant := func(w int) {
		m, ok := r.Pop()
		if !ok || m.Payload != fmt.Sprintf("%d", w) {
			t.Fatalf("interleaved expected %d got %q ok=%v", w, m.Payload, ok)
		}
	}
	nextPush(); nextPush(); popWant(1); nextPush(); nextPush(); popWant(2); nextPush(); popWant(3); popWant(4); popWant(5)
	if r.Len() != 0 {
		t.Fatalf("len after drain=%d", r.Len())
	}
	r.Close()
	if r.Push(Message{Payload: "x"}) {
		t.Fatalf("push on closed ring reported drop")
	}
	if _, ok := r.Pop(); ok {
		t.Fatalf("pop on closed ring succeeded")
	}
}

func TestHiddenRingDropOldest(t *testing.T) {
	r := NewRing(3)
	for i := 1; i <= 3; i++ {
		if r.Push(Message{Payload: fmt.Sprintf("%d", i)}) {
			t.Fatalf("unexpected drop at %d", i)
		}
	}
	if !r.Push(Message{Payload: "4"}) {
		t.Fatalf("expected drop on 4")
	}
	if !r.Push(Message{Payload: "5"}) {
		t.Fatalf("expected drop on 5")
	}
	for _, want := range []string{"3", "4", "5"} {
		m, ok := r.Pop()
		if !ok || m.Payload != want {
			t.Fatalf("drop-oldest expected %q got %q ok=%v", want, m.Payload, ok)
		}
	}
	if _, ok := r.Pop(); ok {
		t.Fatalf("ring should be empty")
	}
	r1 := NewRing(1)
	if r1.Push(Message{Payload: "a"}) {
		t.Fatalf("drop on first item")
	}
	if !r1.Push(Message{Payload: "b"}) {
		t.Fatalf("expected drop on second item")
	}
	if m, ok := r1.Pop(); !ok || m.Payload != "b" {
		t.Fatalf("cap1 expected b got %q ok=%v", m.Payload, ok)
	}
}

func TestHiddenRingConcurrentPushPop(t *testing.T) {
	r := NewRing(32)
	var wg sync.WaitGroup
	var mu sync.Mutex
	seen := make(map[string]bool)
	for p := 0; p < 4; p++ {
		wg.Add(1)
		go func(p int) {
			defer wg.Done()
			for i := 0; i < 300; i++ {
				r.Push(Message{Topic: "t", Payload: fmt.Sprintf("p%d-%d", p, i)})
				if i%13 == 0 {
					runtime.Gosched()
				}
			}
		}(p)
	}
	done := make(chan struct{})
	var popped int64
	var dup atomic.Int64
	var pwg sync.WaitGroup
	for q := 0; q < 3; q++ {
		pwg.Add(1)
		go func() {
			defer pwg.Done()
			for {
				select {
				case <-done:
					for {
						m, ok := r.Pop()
						if !ok {
							return
						}
						mu.Lock()
						if seen[m.Payload] {
							dup.Add(1)
						}
						seen[m.Payload] = true
						mu.Unlock()
						atomic.AddInt64(&popped, 1)
					}
				default:
					m, ok := r.Pop()
					if !ok {
						runtime.Gosched()
						continue
					}
					mu.Lock()
					if seen[m.Payload] {
						dup.Add(1)
					}
					seen[m.Payload] = true
					mu.Unlock()
					atomic.AddInt64(&popped, 1)
				}
			}
		}()
	}
	wg.Wait()
	close(done)
	pwg.Wait()
	if dup.Load() != 0 {
		t.Fatalf("duplicate messages popped: %d", dup.Load())
	}
	if atomic.LoadInt64(&popped) == 0 {
		t.Fatalf("popped nothing")
	}
	if r.Len() != 0 {
		t.Fatalf("ring not drained: len=%d", r.Len())
	}
}

func readTopics(t *testing.T, sub *Subscription, n int) []string {
	t.Helper()
	out := []string{}
	deadline := time.After(3 * time.Second)
	for len(out) < n {
		select {
		case m := <-sub.C:
			out = append(out, m.Topic)
		case <-deadline:
			t.Fatalf("timeout waiting for %d topics, got %v", n, out)
		}
	}
	select {
	case m := <-sub.C:
		t.Fatalf("unexpected extra message %v", m)
	case <-time.After(60 * time.Millisecond):
	}
	return out
}

func TestHiddenWildcardMatching(t *testing.T) {
	b := NewBroker()
	defer b.Close()
	ctx := context.Background()
	s1 := b.Subscribe("orders.*.created", 16, ctx)
	s2 := b.Subscribe("orders.#", 32, ctx)
	s3 := b.Subscribe("payments.*", 8, ctx)
	topics := []string{
		"orders.us.created", "orders.eu.created", "orders.us.updated", "orders",
		"orders.us.eu.created", "payments.card", "payments", "inventory.x",
	}
	for _, tp := range topics {
		b.Publish(tp, "p")
	}
	got1 := readTopics(t, s1, 2)
	got2 := readTopics(t, s2, 5)
	got3 := readTopics(t, s3, 1)
	expect := func(name string, got, want []string) {
		if fmt.Sprint(got) != fmt.Sprint(want) {
			t.Fatalf("%s got %v want %v", name, got, want)
		}
	}
	expect("orders.*.created", got1, []string{"orders.us.created", "orders.eu.created"})
	expect("orders.#", got2, []string{"orders.us.created", "orders.eu.created", "orders.us.updated", "orders", "orders.us.eu.created"})
	expect("payments.*", got3, []string{"payments.card"})
}

func TestHiddenPublishOrderingAndUnsubscribe(t *testing.T) {
	b := NewBroker()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	sub := b.Subscribe("t", 64, ctx)
	for i := 0; i < 20; i++ {
		b.Publish("t", fmt.Sprintf("m%d", i))
	}
	for i := 0; i < 20; i++ {
		select {
		case m := <-sub.C:
			if m.Payload != fmt.Sprintf("m%d", i) {
				t.Fatalf("order: expected m%d got %q", i, m.Payload)
			}
		case <-time.After(2 * time.Second):
			t.Fatalf("timeout at message %d", i)
		}
	}
	sub.Unsubscribe()
	sub.Unsubscribe()
	b.Publish("t", "after")
	select {
	case m, ok := <-sub.C:
		if ok {
			t.Fatalf("delivered after unsubscribe: %v", m)
		}
	case <-time.After(100 * time.Millisecond):
	}
	if b.SubscriberCount() != 0 {
		t.Fatalf("subscriber count after unsubscribe=%d", b.SubscriberCount())
	}
	b.Close()
}

func TestHiddenSlowConsumerNoBlock(t *testing.T) {
	b := NewBroker()
	defer b.Close()
	sub := b.Subscribe("t", 2, context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		for i := 0; i < 60; i++ {
			b.Publish("t", fmt.Sprintf("s%d", i))
		}
	}()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatalf("Publish blocked on slow consumer")
	}
	got := []string{}
	deadline := time.After(3 * time.Second)
	for {
		select {
		case m := <-sub.C:
			got = append(got, m.Payload)
			if m.Payload == "s59" {
				sub.Unsubscribe()
				return
			}
		case <-deadline:
			t.Fatalf("slow consumer never received latest message: got %v", got)
		}
	}
}

func TestHiddenCanceledSubscribersNoLeak(t *testing.T) {
	b := NewBroker()
	defer b.Close()
	runtime.GC()
	time.Sleep(30 * time.Millisecond)
	baseline := runtime.NumGoroutine()
	subs := make([]*Subscription, 0, 200)
	cancels := make([]context.CancelFunc, 0, 200)
	for i := 0; i < 200; i++ {
		ctx, cancel := context.WithCancel(context.Background())
		s := b.Subscribe("t", 4, ctx)
		subs = append(subs, s)
		cancels = append(cancels, cancel)
		b.Publish("t", "warmup")
	}
	for _, c := range cancels {
		c()
	}
	deadline := time.Now().Add(4 * time.Second)
	for {
		runtime.GC()
		if runtime.NumGoroutine() <= baseline+10 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("goroutine leak: baseline=%d now=%d", baseline, runtime.NumGoroutine())
		}
		time.Sleep(20 * time.Millisecond)
	}
	if n := b.SubscriberCount(); n != 0 {
		t.Fatalf("subscriber count after cancel=%d", n)
	}
	for i := 0; i < 20; i++ {
		subs[i].Unsubscribe()
		subs[i].Unsubscribe()
	}
}

func TestHiddenDeadlockStress(t *testing.T) {
	for iter := 0; iter < 20; iter++ {
		done := make(chan struct{})
		go func(iter int) {
			defer close(done)
			b := NewBroker()
			ctx, cancel := context.WithCancel(context.Background())
			subs := make([]*Subscription, 0, 10)
			for i := 0; i < 10; i++ {
				subs = append(subs, b.Subscribe("t", 4, ctx))
			}
			var wg sync.WaitGroup
			for p := 0; p < 4; p++ {
				wg.Add(1)
				go func(p int) {
					defer wg.Done()
					for k := 0; k < 40; k++ {
						b.Publish("t", fmt.Sprintf("%d-%d-%d", iter, p, k))
					}
				}(p)
			}
			var uw sync.WaitGroup
			for _, s := range subs {
				uw.Add(1)
				go func(s *Subscription) {
					defer uw.Done()
					s.Unsubscribe()
				}(s)
			}
			for i := 0; i < 4; i++ {
				wg.Add(1)
				go func() {
					defer wg.Done()
					for k := 0; k < 20; k++ {
						b.Publish("t", "x")
					}
				}()
			}
			wg.Wait()
			uw.Wait()
			cancel()
			b.Close()
		}(iter)
		select {
		case <-done:
		case <-time.After(4 * time.Second):
			t.Fatalf("iteration %d deadlocked or leaked", iter)
		}
	}
}

func TestHiddenCloseCleanShutdown(t *testing.T) {
	b := NewBroker()
	ctx := context.Background()
	s1 := b.Subscribe("t", 4, ctx)
	s2 := b.Subscribe("t", 4, ctx)
	b.Publish("t", "m1")
	if b.SubscriberCount() != 2 {
		t.Fatalf("count=%d", b.SubscriberCount())
	}
	b.Close()
	b.Close()
	if b.SubscriberCount() != 0 {
		t.Fatalf("count after close=%d", b.SubscriberCount())
	}
	for _, s := range []*Subscription{s1, s2} {
		select {
		case _, ok := <-s.C:
			if ok {
				t.Fatalf("received message after close")
			}
		case <-time.After(time.Second):
			t.Fatalf("subscription channel not closed after Close")
		}
	}
	s3 := b.Subscribe("t", 2, ctx)
	select {
	case _, ok := <-s3.C:
		if ok {
			t.Fatalf("subscription after close delivered a message")
		}
	case <-time.After(time.Second):
		t.Fatalf("closed-broker subscription channel not closed")
	}
	b.Publish("t", "x")
	s3.Unsubscribe()
	s1.Unsubscribe()
	s2.Unsubscribe()
}
'''

GO_TEST_NAMES = [
    "TestHiddenRingBasicAndWraparound",
    "TestHiddenRingDropOldest",
    "TestHiddenRingConcurrentPushPop",
    "TestHiddenWildcardMatching",
    "TestHiddenPublishOrderingAndUnsubscribe",
    "TestHiddenSlowConsumerNoBlock",
    "TestHiddenCanceledSubscribersNoLeak",
    "TestHiddenDeadlockStress",
    "TestHiddenCloseCleanShutdown",
]


# =============================================================================
# TIER 1 TASK SPECS
# =============================================================================

TIER1_PROMPT = (
    "Work in this repository. Read ISSUE.md and README.md, inspect the code and tests, "
    "reproduce the reported failures, fix the bugs in place, and run the visible tests. "
    "Keep public APIs stable and do not add third-party dependencies."
)


def _wal_starter() -> dict[str, str]:
    return {
        "README.md": WAL_README,
        "ISSUE.md": WAL_ISSUE,
        "wal.py": WAL_STARTER_SOURCE,
        "compactor.py": COMPACTOR_STARTER_SOURCE,
        "kv.py": WAL_KV_SOURCE,
        "tests/test_smoke.py": WAL_SMOKE_TEST,
    }


def _wal_oracle() -> dict[str, str]:
    return {"wal.py": WAL_ORACLE_SOURCE, "compactor.py": COMPACTOR_ORACLE_SOURCE}


def grade_wal(workdir: Path) -> TaskGrade:
    rows = run_py_hidden_raw(workdir, WAL_HIDDEN_HARNESS, WAL_CHECK_NAMES, timeout=60.0)
    return make_grade("wal_crash_recovery", "tier1_bughunt", 15, rows)


def _go_starter() -> dict[str, str]:
    return {
        "README.md": GO_README,
        "ISSUE.md": GO_ISSUE,
        "go.mod": GO_MOD,
        "ring.go": GO_RING_STARTER,
        "broker.go": GO_BROKER_STARTER,
        "broker_smoke_test.go": GO_SMOKE_TEST,
    }


def _go_oracle() -> dict[str, str]:
    return {"ring.go": GO_RING_ORACLE, "broker.go": GO_BROKER_ORACLE}


def grade_go_broker(workdir: Path) -> TaskGrade:
    rows = run_go_hidden_raw(workdir, GO_HIDDEN_TEST, GO_TEST_NAMES, timeout=75.0)
    return make_grade("go_race_broker", "tier1_bughunt", 15, rows)


def _mvcc_starter() -> dict[str, str]:
    return {
        "README.md": MVCC_README,
        "ISSUE.md": MVCC_ISSUE,
        "mvcc.py": MVCC_STARTER_SOURCE,
        "tests/test_smoke.py": MVCC_SMOKE_TEST,
    }


def _mvcc_oracle() -> dict[str, str]:
    return {"mvcc.py": MVCC_ORACLE_SOURCE}


def grade_mvcc(workdir: Path) -> TaskGrade:
    rows = run_py_hidden_raw(workdir, MVCC_HIDDEN_HARNESS, MVCC_CHECK_NAMES, timeout=60.0)
    return make_grade("mvcc_write_skew", "tier1_bughunt", 15, rows)


WAL_TASK = TaskSpec(
    task_id="wal_crash_recovery",
    tier="tier1_bughunt",
    title="WAL crash recovery + snapshot compaction",
    max_score=15,
    prompt=TIER1_PROMPT,
    starter_files=_wal_starter,
    oracle_files=_wal_oracle,
    grade=grade_wal,
)

GO_TASK = TaskSpec(
    task_id="go_race_broker",
    tier="tier1_bughunt",
    title="Go pub/sub broker concurrency",
    max_score=15,
    prompt=TIER1_PROMPT,
    starter_files=_go_starter,
    oracle_files=_go_oracle,
    grade=grade_go_broker,
)

MVCC_TASK = TaskSpec(
    task_id="mvcc_write_skew",
    tier="tier1_bughunt",
    title="MVCC serializable snapshot isolation + GC",
    max_score=15,
    prompt=TIER1_PROMPT,
    starter_files=_mvcc_starter,
    oracle_files=_mvcc_oracle,
    grade=grade_mvcc,
)

TASKS: list[TaskSpec] = [WAL_TASK, GO_TASK, MVCC_TASK]

