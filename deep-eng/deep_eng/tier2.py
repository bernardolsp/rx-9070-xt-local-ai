"""Tier 2 long-context monorepo debugging tasks (30 pts).

Two tasks, each a realistic multi-file repository with three interacting bugs
spread across distant files.  Each hidden grader drives the public API with a
real SQLite ledger / concurrent fault-injection simulator respectively.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from .models import TaskGrade, TaskSpec, make_grade, run_py_hidden_raw

# =============================================================================
# Billing monorepo: longctx_billing_drift (15 pts)
# =============================================================================

BILLING_CURRENCIES_JSON = r'''{
  "base": "USD",
  "rounding": "ROUND_HALF_UP",
  "currencies": {
    "USD": {"decimals": 2, "symbol": "$"},
    "EUR": {"decimals": 2, "symbol": "€"},
    "JPY": {"decimals": 0, "symbol": "¥"},
    "BHD": {"decimals": 3, "symbol": "BD"}
  }
}
'''

BILLING_MIGRATION_001 = r'''CREATE TABLE IF NOT EXISTS charges (
  charge_id TEXT PRIMARY KEY,
  tenant_id TEXT NOT NULL,
  currency TEXT NOT NULL,
  amount_minor INTEGER NOT NULL,
  status TEXT NOT NULL DEFAULT 'open',
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ledger_entries (
  entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
  tenant_id TEXT NOT NULL,
  currency TEXT NOT NULL,
  kind TEXT NOT NULL,
  ref_id TEXT NOT NULL,
  amount_minor INTEGER NOT NULL,
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_ledger_tenant_currency
  ON ledger_entries(tenant_id, currency);
'''

BILLING_MIGRATION_002 = r'''CREATE TABLE IF NOT EXISTS idempotency_keys (
  key TEXT PRIMARY KEY,
  tenant_id TEXT NOT NULL,
  operation_id TEXT NOT NULL,
  response_json TEXT NOT NULL,
  created_at TEXT NOT NULL
);
'''

BILLING_MIGRATION_003 = r'''CREATE TABLE IF NOT EXISTS refunds (
  tenant_id TEXT NOT NULL,
  refund_id TEXT NOT NULL,
  charge_id TEXT NOT NULL,
  currency TEXT NOT NULL,
  amount_minor INTEGER NOT NULL,
  status TEXT NOT NULL,
  created_at TEXT NOT NULL,
  PRIMARY KEY (tenant_id, refund_id)
);

CREATE INDEX IF NOT EXISTS idx_refunds_charge
  ON refunds(tenant_id, charge_id);
'''

BILLING_MIGRATION_004 = r'''CREATE TABLE IF NOT EXISTS webhook_events (
  event_id TEXT PRIMARY KEY,
  event_type TEXT NOT NULL,
  received_at TEXT NOT NULL,
  result_json TEXT
);
'''

# --- starter: services/currency.py (bug a: float math + banker's rounding) ---
BILLING_CURRENCY_STARTER = r'''"""Currency minor-unit helpers.

Currencies and their decimal places are defined in config/currencies.json.
"""
from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "currencies.json"


def load_currency_config(path: str | Path | None = None) -> dict:
    with open(path or _CONFIG_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def currency_decimals(currency: str) -> int:
    cfg = load_currency_config()
    try:
        return int(cfg["currencies"][currency]["decimals"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"unknown currency: {currency!r}") from exc


def to_minor_units(amount, currency: str) -> int:
    """Convert a decimal amount (str/int/Decimal/float) to integer minor units."""
    decimals = currency_decimals(currency)
    return int(round(float(amount) * (10 ** decimals)))


def from_minor_units(minor: int, currency: str) -> str:
    """Render integer minor units as a fixed-decimal string."""
    decimals = currency_decimals(currency)
    value = Decimal(int(minor)) / (Decimal(10) ** decimals)
    return f"{value:.{decimals}f}"
'''

# --- oracle: services/currency.py (Decimal + ROUND_HALF_UP) ---
BILLING_CURRENCY_ORACLE = r'''"""Currency minor-unit helpers.

Currencies and their decimal places are defined in config/currencies.json.
"""
from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path

_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "currencies.json"


def load_currency_config(path: str | Path | None = None) -> dict:
    with open(path or _CONFIG_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def currency_decimals(currency: str) -> int:
    cfg = load_currency_config()
    try:
        return int(cfg["currencies"][currency]["decimals"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"unknown currency: {currency!r}") from exc


def to_minor_units(amount, currency: str) -> int:
    """Convert a decimal amount to integer minor units using ROUND_HALF_UP."""
    decimals = currency_decimals(currency)
    try:
        value = amount if isinstance(amount, Decimal) else Decimal(str(amount))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise ValueError(f"invalid amount: {amount!r}") from exc
    if not value.is_finite():
        raise ValueError(f"invalid amount: {amount!r}")
    quant = Decimal(1).scaleb(-decimals)
    return int(value.quantize(quant, rounding=ROUND_HALF_UP).scaleb(decimals))


def from_minor_units(minor: int, currency: str) -> str:
    """Render integer minor units as a fixed-decimal string."""
    decimals = currency_decimals(currency)
    value = Decimal(int(minor)).scaleb(-decimals)
    return f"{value:.{decimals}f}"
'''

# --- starter: services/idempotency.py (bug b: non-canonical key) ---
BILLING_IDEMPOTENCY_STARTER = r'''"""Idempotency key storage backed by SQLite."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


class IdempotencyStore:
    """Stores the response of an idempotent operation under a request key."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def make_key(self, tenant_id: str, currency: str, amount, operation_id: str) -> str:
        """Return the deterministic idempotency key for one charge request."""
        raw = f"{operation_id}:{amount}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def lookup(self, key: str) -> dict | None:
        row = self.conn.execute(
            "SELECT response_json FROM idempotency_keys WHERE key=?", (key,)
        ).fetchone()
        if row is None:
            return None
        try:
            return json.loads(row[0])
        except (TypeError, ValueError):
            return None

    def save(self, key: str, tenant_id: str, operation_id: str, response: dict) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO idempotency_keys(key, tenant_id, operation_id, response_json, created_at) "
            "VALUES (?,?,?,?,?)",
            (
                key,
                tenant_id,
                operation_id,
                json.dumps(response, sort_keys=True, separators=(",", ":")),
                _utc_now(),
            ),
        )
'''

# --- oracle: services/idempotency.py (canonical tuple key) ---
BILLING_IDEMPOTENCY_ORACLE = r'''"""Idempotency key storage backed by SQLite."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone

from services.currency import to_minor_units


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


class IdempotencyStore:
    """Stores the response of an idempotent operation under a request key."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def make_key(self, tenant_id: str, currency: str, amount, operation_id: str) -> str:
        """Return the canonical SHA-256 hex digest for an idempotent charge request.

        The key covers (tenant_id, currency, amount_minor, operation_id) so that
        equivalent textual amounts collide while tenants and currencies never do.
        """
        minor = to_minor_units(amount, currency)
        canonical = json.dumps(
            [tenant_id, currency, int(minor), operation_id],
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def lookup(self, key: str) -> dict | None:
        row = self.conn.execute(
            "SELECT response_json FROM idempotency_keys WHERE key=?", (key,)
        ).fetchone()
        if row is None:
            return None
        try:
            return json.loads(row[0])
        except (TypeError, ValueError):
            return None

    def save(self, key: str, tenant_id: str, operation_id: str, response: dict) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO idempotency_keys(key, tenant_id, operation_id, response_json, created_at) "
            "VALUES (?,?,?,?,?)",
            (
                key,
                tenant_id,
                operation_id,
                json.dumps(response, sort_keys=True, separators=(",", ":")),
                _utc_now(),
            ),
        )
'''

_BILLING_LEDGER_COMMON_HEAD = r'''"""SQLite-backed billing ledger.

Schema lives in migrations/*.sql.  Public contract is documented in ISSUE.md.
"""
from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from services.currency import to_minor_units
from services.idempotency import IdempotencyStore

MIGRATIONS_DIR = Path(__file__).resolve().parent.parent / "migrations"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def init_db(conn: sqlite3.Connection) -> None:
    """Apply every SQL migration under migrations/ in filename order."""
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations (name TEXT PRIMARY KEY, applied_at TEXT NOT NULL)"
    )
    applied = {row["name"] for row in conn.execute("SELECT name FROM schema_migrations")}
    for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
        if path.name in applied:
            continue
        conn.executescript(path.read_text(encoding="utf-8"))
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations(name, applied_at) VALUES (?, ?)",
            (path.name, _utc_now()),
        )
    conn.commit()


class Ledger:
    """Billing ledger with idempotent charges and guarded refunds."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        init_db(self.conn)

    @staticmethod
    def _charge_from_row(row: sqlite3.Row) -> dict:
        return {
            "charge_id": row["charge_id"],
            "tenant_id": row["tenant_id"],
            "currency": row["currency"],
            "amount_minor": int(row["amount_minor"]),
            "status": row["status"],
        }

    def create_charge(
        self,
        tenant_id: str,
        currency: str,
        amount,
        operation_id: str,
        charge_id: str | None = None,
    ) -> dict:
        if not tenant_id or not operation_id:
            raise ValueError("tenant_id and operation_id are required")
        minor = to_minor_units(amount, currency)
        if minor <= 0:
            raise ValueError("charge amount must be positive")
        store = IdempotencyStore(self.conn)
        key = store.make_key(tenant_id, currency, amount, operation_id)
        existing = store.lookup(key)
        if existing is not None:
            return {**existing, "replayed": True}
        cid = charge_id or ("ch_" + uuid.uuid4().hex[:16])
        now = _utc_now()
        with self.conn:
            self.conn.execute(
                "INSERT INTO charges(charge_id, tenant_id, currency, amount_minor, status, created_at) "
                "VALUES (?,?,?,?,?,?)",
                (cid, tenant_id, currency, minor, "open", now),
            )
            self.conn.execute(
                "INSERT INTO ledger_entries(tenant_id, currency, kind, ref_id, amount_minor, created_at) "
                "VALUES (?,?,?,?,?,?)",
                (tenant_id, currency, "charge", cid, minor, now),
            )
            response = {
                "charge_id": cid,
                "tenant_id": tenant_id,
                "currency": currency,
                "amount_minor": minor,
                "status": "open",
            }
            store.save(key, tenant_id, operation_id, response)
        return {**response, "replayed": False}

    def get_charge(self, tenant_id: str, charge_id: str) -> dict | None:
        row = self.conn.execute(
            "SELECT * FROM charges WHERE charge_id=? AND tenant_id=?", (charge_id, tenant_id)
        ).fetchone()
        return self._charge_from_row(row) if row is not None else None

    def list_charges(self, tenant_id: str | None = None, currency: str | None = None) -> list[dict]:
        clauses: list[str] = []
        args: list = []
        if tenant_id is not None:
            clauses.append("tenant_id=?")
            args.append(tenant_id)
        if currency is not None:
            clauses.append("currency=?")
            args.append(currency)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self.conn.execute(f"SELECT * FROM charges{where} ORDER BY charge_id", args).fetchall()
        return [self._charge_from_row(r) for r in rows]

    def void_charge(self, tenant_id: str, charge_id: str) -> dict:
        charge = self.get_charge(tenant_id, charge_id)
        if charge is None:
            raise KeyError(charge_id)
        if charge["status"] != "voided":
            with self.conn:
                self.conn.execute(
                    "UPDATE charges SET status='voided' WHERE charge_id=? AND tenant_id=?",
                    (charge_id, tenant_id),
                )
            charge["status"] = "voided"
        return charge

    def balance(self, tenant_id: str, currency: str) -> int:
        row = self.conn.execute(
            "SELECT COALESCE(SUM(amount_minor), 0) AS total FROM ledger_entries "
            "WHERE tenant_id=? AND currency=?",
            (tenant_id, currency),
        ).fetchone()
        return int(row["total"])

    def entry_count(self, tenant_id: str | None = None, currency: str | None = None) -> int:
        clauses: list[str] = []
        args: list = []
        if tenant_id is not None:
            clauses.append("tenant_id=?")
            args.append(tenant_id)
        if currency is not None:
            clauses.append("currency=?")
            args.append(currency)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        row = self.conn.execute(f"SELECT COUNT(*) AS n FROM ledger_entries{where}", args).fetchone()
        return int(row["n"])
'''

BILLING_LEDGER_REFUND_STARTER = r'''
    def apply_refund(
        self,
        tenant_id: str,
        charge_id: str,
        refund_id: str,
        amount,
        status: str = "succeeded",
    ) -> dict:
        """Apply a refund event to the ledger.

        The webhook layer can redeliver events and deliver them out of order.
        """
        if not tenant_id or not refund_id:
            raise ValueError("tenant_id and refund_id are required")
        charge = self.get_charge(tenant_id, charge_id)
        currency = charge["currency"] if charge is not None else "USD"
        minor = to_minor_units(amount, currency)
        now = _utc_now()
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO refunds"
                "(tenant_id, refund_id, charge_id, currency, amount_minor, status, created_at) "
                "VALUES (?,?,?,?,?,?,?)",
                (
                    tenant_id,
                    refund_id,
                    charge_id,
                    currency,
                    minor,
                    "applied" if status == "succeeded" else status,
                    now,
                ),
            )
            self.conn.execute(
                "INSERT INTO ledger_entries(tenant_id, currency, kind, ref_id, amount_minor, created_at) "
                "VALUES (?,?,?,?,?,?)",
                (tenant_id, currency, "refund", refund_id, -minor, now),
            )
        return {
            "applied": True,
            "reason": "ok",
            "refund_id": refund_id,
            "charge_id": charge_id,
            "amount_minor": minor,
        }
'''

BILLING_LEDGER_REFUND_ORACLE = r'''
    @staticmethod
    def _refund_result(applied: bool, reason: str, refund_id, charge_id, amount_minor: int) -> dict:
        return {
            "applied": applied,
            "reason": reason,
            "refund_id": refund_id,
            "charge_id": charge_id,
            "amount_minor": int(amount_minor),
        }

    def apply_refund(
        self,
        tenant_id: str,
        charge_id: str,
        refund_id: str,
        amount,
        status: str = "succeeded",
    ) -> dict:
        """Apply a refund event to the ledger, enforcing every guard before crediting."""
        if not tenant_id or not refund_id:
            raise ValueError("tenant_id and refund_id are required")
        charge = self.get_charge(tenant_id, charge_id)
        if charge is None:
            return self._refund_result(False, "unknown_charge", refund_id, charge_id, 0)
        minor = to_minor_units(amount, charge["currency"])
        if minor <= 0:
            return self._refund_result(False, "invalid_amount", refund_id, charge_id, minor)
        if status != "succeeded":
            reason = "refund_voided" if status == "voided" else "refund_not_succeeded"
            return self._refund_result(False, reason, refund_id, charge_id, minor)
        if charge["status"] == "voided":
            return self._refund_result(False, "charge_voided", refund_id, charge_id, minor)
        seen = self.conn.execute(
            "SELECT 1 FROM refunds WHERE tenant_id=? AND refund_id=?", (tenant_id, refund_id)
        ).fetchone()
        if seen is not None:
            return self._refund_result(False, "duplicate", refund_id, charge_id, minor)
        row = self.conn.execute(
            "SELECT COALESCE(SUM(amount_minor), 0) AS total FROM refunds "
            "WHERE tenant_id=? AND charge_id=? AND status='applied'",
            (tenant_id, charge_id),
        ).fetchone()
        refunded = int(row["total"])
        if refunded + minor > charge["amount_minor"]:
            return self._refund_result(False, "exceeds_refundable", refund_id, charge_id, minor)
        now = _utc_now()
        with self.conn:
            self.conn.execute(
                "INSERT INTO refunds"
                "(tenant_id, refund_id, charge_id, currency, amount_minor, status, created_at) "
                "VALUES (?,?,?,?,?,?,?)",
                (
                    tenant_id,
                    refund_id,
                    charge_id,
                    charge["currency"],
                    minor,
                    "applied",
                    now,
                ),
            )
            self.conn.execute(
                "INSERT INTO ledger_entries(tenant_id, currency, kind, ref_id, amount_minor, created_at) "
                "VALUES (?,?,?,?,?,?)",
                (tenant_id, charge["currency"], "refund", refund_id, -minor, now),
            )
        return self._refund_result(True, "ok", refund_id, charge_id, minor)
'''

BILLING_LEDGER_STARTER = (
    _BILLING_LEDGER_COMMON_HEAD + BILLING_LEDGER_REFUND_STARTER + "\n"
)
BILLING_LEDGER_ORACLE = (
    _BILLING_LEDGER_COMMON_HEAD + BILLING_LEDGER_REFUND_ORACLE + "\n"
)

BILLING_WEBHOOKS = r'''"""Webhook ingestion for billing events."""
from __future__ import annotations

import json
from datetime import datetime, timezone

from services.ledger import Ledger


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


class WebhookProcessor:
    """Processes billing webhook events, deduplicating by event_id."""

    def __init__(self, ledger: Ledger):
        self.ledger = ledger

    def handle(self, event) -> dict:
        if isinstance(event, str):
            event = json.loads(event)
        if not isinstance(event, dict):
            raise ValueError("event must be a dict or JSON object")
        event_id = event.get("event_id")
        if not event_id:
            raise ValueError("event_id is required")
        existing = self.ledger.conn.execute(
            "SELECT result_json FROM webhook_events WHERE event_id=?", (event_id,)
        ).fetchone()
        if existing is not None:
            try:
                stored = json.loads(existing["result_json"]) if existing["result_json"] else None
            except ValueError:
                stored = None
            return {"event_id": event_id, "duplicate": True, "result": stored}
        result = self._dispatch(event)
        with self.ledger.conn:
            self.ledger.conn.execute(
                "INSERT INTO webhook_events(event_id, event_type, received_at, result_json) "
                "VALUES (?,?,?,?)",
                (event_id, str(event.get("type", "")), _utc_now(), json.dumps(result, sort_keys=True)),
            )
        return {"event_id": event_id, "duplicate": False, "result": result}

    def _dispatch(self, event: dict) -> dict:
        etype = event.get("type")
        tenant_id = event.get("tenant_id")
        if etype in ("refund.updated", "charge.refunded"):
            return self.ledger.apply_refund(
                tenant_id,
                event.get("charge_id"),
                event.get("refund_id"),
                event.get("amount", "0"),
                status=event.get("status", "succeeded"),
            )
        if etype == "charge.voided":
            try:
                charge = self.ledger.void_charge(tenant_id, event.get("charge_id"))
            except KeyError:
                return {"applied": False, "reason": "unknown_charge"}
            return {"applied": True, "reason": "ok", **charge}
        return {"applied": False, "reason": "unsupported_event"}
'''

BILLING_TAX = r'''"""Tax calculation helpers (minor units only)."""
from __future__ import annotations

RATES_BPS = {"US": 725, "EU": 1900, "JP": 1000, "BH": 500}


def compute_tax_minor(amount_minor: int, region: str) -> int:
    """Return tax in minor units, rounded half-up on basis points."""
    bps = RATES_BPS.get(region, 0)
    return (int(amount_minor) * bps + 5000) // 10000
'''

BILLING_INVOICING = r'''"""Invoice summaries built from ledger state."""
from __future__ import annotations

from services.currency import from_minor_units


def build_invoice_summary(ledger, tenant_id: str, currency: str) -> dict:
    charges = ledger.list_charges(tenant_id, currency)
    charged = sum(c["amount_minor"] for c in charges)
    net = ledger.balance(tenant_id, currency)
    return {
        "tenant_id": tenant_id,
        "currency": currency,
        "charge_count": len(charges),
        "charged_minor": charged,
        "refunded_minor": charged - net,
        "net_minor": net,
        "net_display": from_minor_units(net, currency),
    }
'''

BILLING_REPORTING = r'''"""Tenant revenue reporting helpers."""
from __future__ import annotations

from services.currency import from_minor_units


def revenue_report(ledger, tenant_id: str) -> dict:
    currencies = sorted({c["currency"] for c in ledger.list_charges(tenant_id=tenant_id)})
    return {
        cur: {
            "minor": ledger.balance(tenant_id, cur),
            "display": from_minor_units(ledger.balance(tenant_id, cur), cur),
        }
        for cur in currencies
    }
'''

BILLING_RECONCILE = r'''"""Offline reconciliation job: prints net balances per tenant and currency."""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.ledger import Ledger  # noqa: E402


def main(db_path: str = ":memory:") -> None:
    conn = sqlite3.connect(db_path)
    ledger = Ledger(conn)
    rows = conn.execute(
        "SELECT DISTINCT tenant_id, currency FROM ledger_entries ORDER BY tenant_id, currency"
    ).fetchall()
    for row in rows:
        tenant_id, currency = row[0], row[1]
        print(f"{tenant_id} {currency} {ledger.balance(tenant_id, currency)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ":memory:")
'''


BILLING_README = r'''# Billing monorepo

Small billing service extracted from the platform monorepo.

- `services/currency.py`: minor-unit conversion backed by `config/currencies.json`
- `services/idempotency.py`: idempotency key storage
- `services/ledger.py`: SQLite ledger (`init_db` applies `migrations/*.sql`)
- `services/webhooks.py`: webhook ingestion layer
- `services/invoicing.py`, `services/tax.py`, `services/reporting.py`: read models
- `logs/prod-incident-2026-12.log`: structured production log excerpt

Run the visible tests from the repository root:

    python3 -m unittest discover -s tests -t .
'''

BILLING_PYPROJECT = r'''[project]
name = "billing-monorepo"
version = "0.4.2"
requires-python = ">=3.10"

[tool.pytest.ini_options]
testpaths = ["tests"]
'''

BILLING_ISSUE = r'''# Incident: billing amount drift, duplicate charges, and over-refunds (Dec 2026)

## Summary

Finance reconciliation for December flagged three classes of errors that appeared
together after the currency rollout:

1. Wrong minor-unit amounts for EUR, USD, JPY and BHD. Half-cent ties are rounded
   down and JPY/BHD values drift by one minor unit.
2. Retries of the same charge can create a second charge when the client sends the
   amount with a different textual format (`"10.5"` vs `"10.50"`), and requests with
   the same `operation_id` from different tenants can collide and return another
   tenant's charge.
3. Refund webhooks that are duplicated, delivered out of order, or refer to voided
   charges can credit the ledger more than the original charge. A charge of 100.00
   was refunded 40.00 + 40.00 + 30.00 and the ledger went negative.

`logs/prod-incident-2026-12.log` contains the production excerpt that support
collected. It is noisy but has the concrete evidence.

## Reproduction

```
python3 -m unittest discover -s tests -t .
```

The visible smoke test fails on the rounding symptom. The hidden acceptance suite
exercises the full contract below against a real SQLite database.

## Required contract

Keep all public names and signatures listed here. Standard library only. Do not
change `config/currencies.json` or `migrations/*.sql` semantics (adding a migration
is allowed; fresh databases are created via `init_db`). All functions must be
deterministic and must not require network access.

### `services/currency.py`

* `load_currency_config(path=None) -> dict` reads `config/currencies.json`.
* `currency_decimals(currency) -> int` returns the configured number of decimals
  (`USD=2`, `EUR=2`, `JPY=0`, `BHD=3`). Unknown currencies raise `ValueError`.
* `to_minor_units(amount, currency) -> int` converts a decimal amount (`str`, `int`,
  `Decimal`, or `float`) to integer minor units using **decimal arithmetic** and
  **ROUND_HALF_UP** (ties round away from zero), based on the configured decimals.
  Examples: `to_minor_units("10.005", "EUR") == 1001`, `to_minor_units("1000.5",
  "JPY") == 1001`, `to_minor_units("1.0005", "BHD") == 1001`,
  `to_minor_units("2.675", "USD") == 268`. Unknown currency or unparsable amount
  raises `ValueError`.
* `from_minor_units(minor, currency) -> str` renders fixed-decimal strings:
  `from_minor_units(1050, "EUR") == "10.50"`, `from_minor_units(1001, "JPY") ==
  "1001"`, `from_minor_units(1001, "BHD") == "1.001"`, negative amounts keep the
  sign. `to_minor_units(from_minor_units(x, c), c) == x` must hold.

### `services/idempotency.py`

* `IdempotencyStore(conn)` uses the `idempotency_keys` table.
* `make_key(tenant_id, currency, amount, operation_id) -> str` must return a
  64-character lowercase SHA-256 hex digest of the canonical tuple
  `(tenant_id, currency, amount_minor, operation_id)` where `amount_minor` comes
  from `to_minor_units(amount, currency)`. Equivalent amounts (`"10.5"`, `"10.50"`,
  `Decimal("10.50")`) produce the same key; different tenants, currencies,
  operations or minor-unit amounts must produce different keys.
* `lookup(key) -> dict | None` and `save(key, tenant_id, operation_id, response)`
  persist the stored response JSON.

### `services/ledger.py`

* `init_db(conn)` applies `migrations/*.sql` in filename order to a fresh or
  existing SQLite connection (idempotent).
* `Ledger(conn)` calls `init_db(conn)`. A ledger entry stores signed minor units:
  a charge is positive, a refund is negative. `balance(tenant_id, currency)` is the
  sum of entries for that tenant and currency.
* `create_charge(tenant_id, currency, amount, operation_id, charge_id=None) -> dict`:
  * Convert `amount` with `currency.to_minor_units`; reject non-positive amounts
    with `ValueError`.
  * Idempotency is keyed via `IdempotencyStore.make_key(tenant_id, currency,
    amount, operation_id)`. A replay of the same key must return the originally
    stored charge with `"replayed": True`, create no additional `charges` or
    `ledger_entries` rows, and must never leak a charge across tenants.
  * First execution returns the charge dict (`charge_id`, `tenant_id`, `currency`,
    `amount_minor`, `status`) plus `"replayed": False`.
  * If `charge_id` is supplied, use it; a duplicate id must raise `ValueError` /
    `sqlite3.IntegrityError` without changing balances.
* `get_charge(tenant_id, charge_id) -> dict | None` is tenant-scoped.
  `list_charges(tenant_id=None, currency=None)` returns matching charge dicts.
  `void_charge(tenant_id, charge_id) -> dict` marks the charge `"voided"`
  (idempotent) and raises `KeyError` if unknown for that tenant.
* `apply_refund(tenant_id, charge_id, refund_id, amount, status="succeeded") -> dict`
  returns `{"applied": bool, "reason": str, "refund_id", "charge_id",
  "amount_minor"}`. It must **validate before crediting** and never create a
  `refunds` row or a `ledger_entries` row for a rejected refund. Checks, in order:
  1. charge missing for this tenant -> `applied=False`, `reason="unknown_charge"`
  2. converted minor units <= 0 -> `invalid_amount`
  3. `status != "succeeded"` -> `"refund_voided"` when `status == "voided"`,
     otherwise `"refund_not_succeeded"`
  4. charge status is `"voided"` -> `"charge_voided"`
  5. `refund_id` already recorded for this tenant -> `"duplicate"`
  6. cumulative applied refunds for the charge plus this amount exceeds the
     charge's `amount_minor` -> `"exceeds_refundable"`
  Only when every check passes is the refund recorded as `"applied"` and a
  negative ledger entry posted; the result is `applied=True`, `reason="ok"`.
  Rejected refunds leave balances, `refunds`, and `ledger_entries` unchanged.

### `services/webhooks.py`

* `WebhookProcessor(ledger)` exposes `handle(event)` where `event` is a dict or JSON
  string with `event_id` and `type`.
* Each `event_id` is processed at most once: a redelivery returns
  `{"event_id", "duplicate": True, "result": <stored result>}` without calling the
  ledger again. Otherwise the event is processed, recorded, and returned with
  `"duplicate": False`.
* `type` `"refund.updated"` or `"charge.refunded"` calls `ledger.apply_refund`
  with the event's `tenant_id`, `charge_id`, `refund_id`, `amount` and
  `status` (default `"succeeded"`).
* `type` `"charge.voided"` voids the charge (unknown charge ->
  `{"applied": False, "reason": "unknown_charge"}`; success includes
  `"applied": True, "reason": "ok"` and the charge fields).
* Unknown event types return `{"applied": False, "reason": "unsupported_event"}`.
* Webhooks may arrive out of order (for example a refund before its charge exists)
  and duplicated with different event ids; the ledger guards above must hold.

### Out of scope

* Do not add third-party dependencies or network calls.
* Do not change the `migrations/*.sql` table/column names used above.
'''

BILLING_SMOKE = r'''"""Visible smoke tests for the billing service."""
from __future__ import annotations

import sqlite3
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.currency import to_minor_units
from services.ledger import Ledger


class BillingSmokeTest(unittest.TestCase):
    def setUp(self):
        self.conn = sqlite3.connect(":memory:")
        self.ledger = Ledger(self.conn)

    def tearDown(self):
        self.conn.close()

    def test_charge_and_balance_roundtrip(self):
        charge = self.ledger.create_charge("tenant-smoke", "USD", "25.00", "op-smoke-1")
        self.assertEqual(charge["amount_minor"], 2500)
        self.assertFalse(charge["replayed"])
        self.assertEqual(self.ledger.balance("tenant-smoke", "USD"), 2500)

    def test_half_up_minor_units(self):
        # Reported symptom: half-cent ties are rounded down / bankers-rounded.
        self.assertEqual(to_minor_units("10.005", "EUR"), 1001)
        self.assertEqual(to_minor_units("1000.5", "JPY"), 1001)
        self.assertEqual(to_minor_units("1.0005", "BHD"), 1001)


if __name__ == "__main__":
    unittest.main()
'''


def _billing_log() -> str:
    """Build ~620 realistic structured JSON log lines with buried clues."""
    rng = random.Random(20261201)
    tenants = ["tenant-aurora", "tenant-borealis", "tenant-cobalt", "tenant-delta"]
    currencies = ["EUR", "USD", "JPY", "BHD"]
    now = 0
    lines: list[str] = []

    def stamp() -> str:
        nonlocal now
        now += rng.randint(80, 1400)
        seconds, ms = divmod(now, 1000)
        minutes, sec = divmod(seconds, 60)
        hours, minute = divmod(minutes, 60)
        return f"2026-12-01T{8 + hours:02d}:{minute:02d}:{sec:02d}.{ms:03d}Z"

    def req_id() -> str:
        return "req-" + "".join(rng.choice("0123456789abcdef") for _ in range(8))

    def ev(level: str, service: str, event: str, **fields) -> str:
        record = {"ts": stamp(), "level": level, "service": service, "event": event}
        record.update(fields)
        return json.dumps(record, separators=(",", ":"))

    clues: dict[int, dict] = {}

    def add_clue(index: int, level: str, service: str, event: str, **fields) -> None:
        clues[index] = {"level": level, "service": service, "event": event, "fields": fields}

    add_clue(
        47,
        "DEBUG",
        "currency",
        "minor_units.computed",
        request_id=req_id(),
        currency="EUR",
        amount="10.005",
        float_scaled=1000.4999999999999,
        amount_minor=1000,
        rounding="ROUND_HALF_EVEN",
    )
    add_clue(
        118,
        "DEBUG",
        "currency",
        "minor_units.computed",
        request_id=req_id(),
        currency="JPY",
        amount="1000.5",
        float_scaled=1000.5,
        amount_minor=1000,
        rounding="ROUND_HALF_EVEN",
    )
    add_clue(
        201,
        "WARN",
        "reporting",
        "recon.delta",
        tenant_id="tenant-cobalt",
        currency="BHD",
        amount="1.0005",
        expected_minor=1001,
        observed_minor=1000,
        invoice_id="inv-2026-12-0041",
        note="ledger total differs from invoice after currency rollout",
    )
    add_clue(
        260,
        "INFO",
        "billing-api",
        "charge.created",
        tenant_id="tenant-aurora",
        operation_id="op-retry-7781",
        currency="EUR",
        amount="10.5",
        charge_id="ch_3f91aa02c7",
        idempotency_key="5a0d4f39c8b1e2a7",
        amount_minor=1050,
    )
    add_clue(
        261,
        "INFO",
        "billing-api",
        "charge.created",
        tenant_id="tenant-aurora",
        operation_id="op-retry-7781",
        currency="EUR",
        amount="10.50",
        charge_id="ch_9b17c4e2aa",
        idempotency_key="c71e8b204fa9d613",
        amount_minor=1050,
        note="retry after client timeout",
    )
    add_clue(
        305,
        "WARN",
        "billing-api",
        "idempotency.collision",
        operation_id="op-invoice-4410",
        currency="USD",
        amount="25.00",
        key="e4b0a91d7c2f5561",
        tenants=["tenant-aurora", "tenant-borealis"],
        served_charge_id="ch_5f0c7d9021",
        served_tenant="tenant-aurora",
    )
    add_clue(
        362,
        "INFO",
        "ledger",
        "refund.credited",
        tenant_id="tenant-borealis",
        charge_id="ch_7c2d90aa11",
        refund_id="rf_22aa91",
        amount="40.00",
        event_id="evt_dup_1",
        balance_after_minor=6000,
    )
    add_clue(
        363,
        "WARN",
        "ledger",
        "refund.credited",
        tenant_id="tenant-borealis",
        charge_id="ch_7c2d90aa11",
        refund_id="rf_22aa91",
        amount="40.00",
        event_id="evt_dup_2",
        balance_after_minor=2000,
    )
    add_clue(
        420,
        "ERROR",
        "ledger",
        "refund.credited",
        tenant_id="tenant-cobalt",
        charge_id="ch_void_8812",
        refund_id="rf_void_1",
        amount="15.00",
        charge_status="voided",
        balance_after_minor=-1500,
    )
    add_clue(
        480,
        "ERROR",
        "ledger",
        "refund.credited",
        tenant_id="tenant-delta",
        charge_id="ch_over_5510",
        refund_id="rf_over_3",
        amount="30.00",
        charge_amount_minor=10000,
        refunded_total_minor=11000,
        balance_after_minor=-1000,
    )
    add_clue(
        530,
        "INFO",
        "webhooks",
        "webhook.received",
        provider="acme-pay",
        event_id="evt_dup_2",
        type="refund.updated",
        refund_id="rf_22aa91",
        delivery_attempt=3,
        note="provider retried delivery; event id is new on each attempt",
    )
    add_clue(
        579,
        "INFO",
        "gateway",
        "config.loaded",
        cache_max_ttl_s=600,
        cache_default_ttl_s=30,
        cache_neg_ttl_s=0,
    )

    total = 620
    for i in range(total):
        if i in clues:
            c = clues[i]
            lines.append(ev(c["level"], c["service"], c["event"], **c["fields"]))
            continue
        pattern = i % 10
        tenant = tenants[rng.randrange(len(tenants))]
        cur = currencies[rng.randrange(len(currencies))]
        if pattern == 0:
            lines.append(
                ev(
                    "INFO",
                    "billing-api",
                    "http.request",
                    method=rng.choice(["POST", "GET"]),
                    path=rng.choice(["/v1/charges", "/v1/refunds", "/v1/invoices", "/v1/health"]),
                    status=rng.choice([200, 200, 200, 201, 201, 400]),
                    duration_ms=rng.randint(1, 180),
                    request_id=req_id(),
                )
            )
        elif pattern == 1:
            lines.append(
                ev(
                    "DEBUG",
                    "billing-api",
                    "cache.lookup",
                    cache="tenant-config",
                    tenant_id=tenant,
                    hit=rng.random() < 0.8,
                    key=f"cfg:{tenant}",
                )
            )
        elif pattern == 2:
            minor = rng.choice([500, 1050, 2500, 10000])
            lines.append(
                ev(
                    "DEBUG",
                    "tax",
                    "tax.computed",
                    tenant_id=tenant,
                    region=rng.choice(["US", "EU", "JP", "BH"]),
                    amount_minor=minor,
                    tax_minor=(minor * 725 + 5000) // 10000,
                )
            )
        elif pattern == 3:
            lines.append(
                ev(
                    "INFO",
                    "reporting",
                    "report.generated",
                    tenant_id=tenant,
                    rows=rng.randint(12, 9000),
                    duration_ms=rng.randint(5, 400),
                )
            )
        elif pattern == 4:
            lines.append(
                ev("DEBUG", "billing-api", "healthcheck", status="ok", worker=rng.randint(1, 8))
            )
        elif pattern == 5:
            lines.append(
                ev(
                    "INFO",
                    "webhooks",
                    "webhook.received",
                    provider="acme-pay",
                    event_id="evt_" + "".join(rng.choice("0123456789abcdef") for _ in range(10)),
                    type=rng.choice(["charge.succeeded", "refund.updated", "charge.voided"]),
                    delivery_attempt=1,
                )
            )
        elif pattern == 6:
            lines.append(
                ev(
                    "DEBUG",
                    "billing-api",
                    "idempotency.hit",
                    operation_id="op-" + str(rng.randint(1000, 9999)),
                    tenant_id=tenant,
                    replayed=True,
                    store="sqlite",
                )
            )
        elif pattern == 7:
            lines.append(
                ev(
                    "DEBUG",
                    "ledger",
                    "sql.execute",
                    statement=rng.choice(
                        [
                            "INSERT INTO ledger_entries ...",
                            "SELECT SUM(amount_minor) FROM ledger_entries ...",
                            "UPDATE charges SET status=? ...",
                        ]
                    ),
                    duration_ms=round(rng.uniform(0.1, 4.5), 2),
                )
            )
        elif pattern == 8:
            lines.append(
                ev(
                    "INFO",
                    "invoicing",
                    "invoice.summary",
                    tenant_id=tenant,
                    currency=cur,
                    net_minor=rng.randint(0, 120000),
                    charge_count=rng.randint(1, 30),
                )
            )
        else:
            lines.append(
                ev(
                    "DEBUG",
                    "metrics",
                    "counter.flush",
                    name=rng.choice(["http_requests_total", "ledger_entries_total", "cache_hits_total"]),
                    value=rng.randint(1, 5000),
                )
            )
    return "\n".join(lines) + "\n"


BILLING_HARNESS = r'''
import json
import sqlite3
from decimal import Decimal

from services.currency import currency_decimals, from_minor_units, load_currency_config, to_minor_units
from services.idempotency import IdempotencyStore
from services.ledger import Ledger
from services.webhooks import WebhookProcessor


def _fresh():
    conn = sqlite3.connect(":memory:")
    ledger = Ledger(conn)
    return conn, ledger


def check_currency_minor_units():
    cfg = load_currency_config()
    assert cfg["currencies"]["JPY"]["decimals"] == 0
    for cur, dec in (("USD", 2), ("EUR", 2), ("JPY", 0), ("BHD", 3)):
        assert currency_decimals(cur) == dec, (cur, currency_decimals(cur))
    cases = [
        ("10.005", "EUR", 1001),
        ("10.004", "EUR", 1000),
        ("1.005", "EUR", 101),
        ("2.675", "USD", 268),
        ("0.005", "USD", 1),
        ("0.004", "USD", 0),
        ("1000.5", "JPY", 1001),
        ("1000.4", "JPY", 1000),
        ("999", "JPY", 999),
        ("1.0005", "BHD", 1001),
        ("0.0005", "BHD", 1),
        ("10.000", "BHD", 10000),
        (Decimal("10.005"), "EUR", 1001),
    ]
    for amount, cur, want in cases:
        got = to_minor_units(amount, cur)
        assert got == want, (amount, cur, got, want)
        assert isinstance(got, int)
    for minor, cur, want in (
        (1050, "EUR", "10.50"),
        (1001, "JPY", "1001"),
        (1001, "BHD", "1.001"),
        (-1050, "EUR", "-10.50"),
        (0, "USD", "0.00"),
    ):
        got = from_minor_units(minor, cur)
        assert got == want, (minor, cur, got, want)
        assert to_minor_units(got, cur) == minor
    for bad in ("XXX", "usd", ""):
        try:
            to_minor_units("1.00", bad)
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError for currency %r" % (bad,))
    conn, ledger = _fresh()
    c_eur = ledger.create_charge("t-cur", "EUR", "10.005", "op-cur-1")
    c_jpy = ledger.create_charge("t-cur", "JPY", "1000.5", "op-cur-2")
    c_bhd = ledger.create_charge("t-cur", "BHD", "1.0005", "op-cur-3")
    assert c_eur["amount_minor"] == 1001, c_eur
    assert c_jpy["amount_minor"] == 1001, c_jpy
    assert c_bhd["amount_minor"] == 1001, c_bhd
    assert ledger.balance("t-cur", "EUR") == 1001
    assert ledger.balance("t-cur", "JPY") == 1001
    assert ledger.balance("t-cur", "BHD") == 1001
    return "rounding and minor units verified for EUR/USD/JPY/BHD"


def check_idempotency_key_and_retries():
    conn, ledger = _fresh()
    store = IdempotencyStore(conn)
    k1 = store.make_key("tenant-a", "EUR", "10.5", "op-1")
    k2 = store.make_key("tenant-a", "EUR", "10.50", "op-1")
    assert isinstance(k1, str) and len(k1) == 64 and k1 == k1.lower(), k1
    assert k1 == k2, (k1, k2)
    assert k1 == store.make_key("tenant-a", "EUR", Decimal("10.50"), "op-1")
    assert k1 != store.make_key("tenant-b", "EUR", "10.50", "op-1")
    assert k1 != store.make_key("tenant-a", "USD", "10.50", "op-1")
    assert k1 != store.make_key("tenant-a", "EUR", "10.50", "op-2")
    assert k1 != store.make_key("tenant-a", "EUR", "10.51", "op-1")
    assert store.make_key("tenant-a", "JPY", "1050", "op-1") != store.make_key(
        "tenant-a", "EUR", "10.50", "op-1"
    )
    first = ledger.create_charge("tenant-a", "EUR", "10.5", "op-retry-1")
    second = ledger.create_charge("tenant-a", "EUR", "10.50", "op-retry-1")
    assert first["charge_id"] == second["charge_id"], (first, second)
    assert first["replayed"] is False and second["replayed"] is True, (first, second)
    assert ledger.balance("tenant-a", "EUR") == 1050
    assert len(ledger.list_charges("tenant-a", "EUR")) == 1
    assert ledger.entry_count("tenant-a", "EUR") == 1
    third = ledger.create_charge("tenant-a", "EUR", "10.50", "op-retry-2")
    assert third["charge_id"] != first["charge_id"]
    assert ledger.balance("tenant-a", "EUR") == 2100
    assert ledger.entry_count("tenant-a", "EUR") == 2
    return "canonical key and retry idempotency verified"


def check_multi_tenant_isolation():
    conn, ledger = _fresh()
    a1 = ledger.create_charge("tenant-north", "EUR", "10.50", "op-shared")
    a2 = ledger.create_charge("tenant-north", "EUR", "10.5", "op-shared")
    b1 = ledger.create_charge("tenant-south", "EUR", "10.50", "op-shared")
    assert a1["tenant_id"] == "tenant-north" and b1["tenant_id"] == "tenant-south", (a1, b1)
    assert a1["charge_id"] != b1["charge_id"]
    assert a2["charge_id"] == a1["charge_id"] and a2["replayed"] is True
    assert b1["replayed"] is False
    assert ledger.balance("tenant-north", "EUR") == 1050
    assert ledger.balance("tenant-south", "EUR") == 1050
    j1 = ledger.create_charge("tenant-north", "JPY", "500", "op-jpy")
    j2 = ledger.create_charge("tenant-north", "JPY", "500.0", "op-jpy")
    assert j1["charge_id"] == j2["charge_id"] and j1["amount_minor"] == 500, (j1, j2)
    h1 = ledger.create_charge("tenant-north", "BHD", "2.500", "op-bhd")
    h2 = ledger.create_charge("tenant-north", "BHD", "2.5", "op-bhd")
    assert h1["charge_id"] == h2["charge_id"] and h1["amount_minor"] == 2500, (h1, h2)
    h3 = ledger.create_charge("tenant-south", "BHD", "2.5", "op-bhd")
    assert h3["charge_id"] != h1["charge_id"], (h1, h3)
    assert h3["tenant_id"] == "tenant-south"
    assert ledger.balance("tenant-north", "JPY") == 500
    assert ledger.balance("tenant-north", "BHD") == 2500
    assert ledger.balance("tenant-south", "BHD") == 2500
    assert ledger.balance("tenant-south", "JPY") == 0
    assert len(ledger.list_charges("tenant-north")) == 3
    assert len(ledger.list_charges("tenant-south")) == 2
    assert ledger.balance("tenant-north", "USD") == 0
    c = ledger.create_charge("tenant-north", "USD", "1.00", "op-cid", charge_id="ch_fixed_001")
    assert c["charge_id"] == "ch_fixed_001"
    assert ledger.get_charge("tenant-north", "ch_fixed_001") is not None
    assert ledger.get_charge("tenant-south", "ch_fixed_001") is None
    return "multi-tenant isolation verified"


def check_webhook_out_of_order_duplicates():
    conn, ledger = _fresh()
    proc = WebhookProcessor(ledger)
    charge = ledger.create_charge("t-wh", "USD", "100.00", "op-wh-1")
    cid = charge["charge_id"]
    ev1 = {
        "event_id": "evt-wh-1",
        "type": "refund.updated",
        "tenant_id": "t-wh",
        "charge_id": cid,
        "refund_id": "rf-wh-1",
        "amount": "30.00",
        "status": "succeeded",
    }
    r1 = proc.handle(ev1)
    assert r1["duplicate"] is False and r1["result"]["applied"] is True and r1["result"]["reason"] == "ok", r1
    assert ledger.balance("t-wh", "USD") == 7000
    r1b = proc.handle(json.dumps(ev1))
    assert r1b["duplicate"] is True and r1b["result"]["applied"] is True, r1b
    assert ledger.balance("t-wh", "USD") == 7000
    assert ledger.entry_count("t-wh", "USD") == 2
    ev2 = dict(ev1, event_id="evt-wh-2")
    r2 = proc.handle(ev2)
    assert r2["duplicate"] is False and r2["result"]["applied"] is False, r2
    assert r2["result"]["reason"] == "duplicate", r2
    assert ledger.balance("t-wh", "USD") == 7000
    assert ledger.entry_count("t-wh", "USD") == 2
    ev3 = {
        "event_id": "evt-wh-3",
        "type": "refund.updated",
        "tenant_id": "t-wh",
        "charge_id": "ch_late_001",
        "refund_id": "rf-late-1",
        "amount": "12.00",
        "status": "succeeded",
    }
    r3 = proc.handle(ev3)
    assert r3["result"]["applied"] is False and r3["result"]["reason"] == "unknown_charge", r3
    assert ledger.balance("t-wh", "USD") == 7000
    late = ledger.create_charge("t-wh", "USD", "50.00", "op-wh-late", charge_id="ch_late_001")
    assert late["amount_minor"] == 5000
    assert ledger.balance("t-wh", "USD") == 12000
    r4 = proc.handle(dict(ev3, event_id="evt-wh-4"))
    assert r4["result"]["applied"] is True and r4["result"]["reason"] == "ok", r4
    assert ledger.balance("t-wh", "USD") == 10800
    ev5 = {
        "event_id": "evt-wh-5",
        "type": "refund.updated",
        "tenant_id": "t-wh",
        "charge_id": cid,
        "refund_id": "rf-wh-1",
        "amount": "30.00",
        "status": "voided",
    }
    r5 = proc.handle(ev5)
    assert r5["result"]["applied"] is False and r5["result"]["reason"] == "refund_voided", r5
    assert ledger.balance("t-wh", "USD") == 10800
    ev6 = {
        "event_id": "evt-wh-6",
        "type": "refund.updated",
        "tenant_id": "t-wh",
        "charge_id": cid,
        "refund_id": "rf-wh-pending",
        "amount": "5.00",
        "status": "pending",
    }
    r6 = proc.handle(ev6)
    assert r6["result"]["applied"] is False and r6["result"]["reason"] == "refund_not_succeeded", r6
    assert ledger.balance("t-wh", "USD") == 10800
    r7 = proc.handle({"event_id": "evt-wh-7", "type": "charge.disputed", "tenant_id": "t-wh", "charge_id": cid})
    assert r7["duplicate"] is False and r7["result"]["reason"] == "unsupported_event", r7
    assert ledger.entry_count("t-wh", "USD") == 4
    assert ledger.balance("t-wh", "USD") == 10800
    return "duplicate and out-of-order webhook handling verified"


def check_voided_and_refund_cap():
    conn, ledger = _fresh()
    proc = WebhookProcessor(ledger)
    charge = ledger.create_charge("t-cap", "USD", "100.00", "op-cap-1")
    cid = charge["charge_id"]
    r1 = ledger.apply_refund("t-cap", cid, "rf-1", "40.00")
    r2 = ledger.apply_refund("t-cap", cid, "rf-2", "40.00")
    r3 = ledger.apply_refund("t-cap", cid, "rf-3", "30.00")
    assert r1["applied"] is True and r2["applied"] is True, (r1, r2)
    assert r3["applied"] is False and r3["reason"] == "exceeds_refundable", r3
    assert ledger.balance("t-cap", "USD") == 2000
    assert ledger.entry_count("t-cap", "USD") == 3
    r4 = ledger.apply_refund("t-cap", cid, "rf-4", "20.00")
    assert r4["applied"] is True and ledger.balance("t-cap", "USD") == 0
    r5 = ledger.apply_refund("t-cap", cid, "rf-5", "0.01")
    assert r5["applied"] is False and r5["reason"] == "exceeds_refundable", r5
    r6 = ledger.apply_refund("t-cap", cid, "rf-1", "40.00")
    assert r6["applied"] is False and r6["reason"] == "duplicate", r6
    r7 = ledger.apply_refund("t-cap", cid, "rf-6", "0.00")
    assert r7["applied"] is False and r7["reason"] == "invalid_amount", r7
    r8 = ledger.apply_refund("t-cap", cid, "rf-7", "-5.00")
    assert r8["applied"] is False and r8["reason"] == "invalid_amount", r8
    assert ledger.balance("t-cap", "USD") == 0
    assert ledger.entry_count("t-cap", "USD") == 4
    assert len(ledger.list_charges("t-cap", "USD")) == 1
    jpy = ledger.create_charge("t-cap", "JPY", "5000", "op-cap-2")
    jid = jpy["charge_id"]
    vr = proc.handle(
        {"event_id": "evt-cap-void-1", "type": "charge.voided", "tenant_id": "t-cap", "charge_id": jid}
    )
    assert vr["duplicate"] is False and vr["result"]["status"] == "voided", vr
    assert ledger.get_charge("t-cap", jid)["status"] == "voided"
    rj = ledger.apply_refund("t-cap", jid, "rf-jpy-1", "1000")
    assert rj["applied"] is False and rj["reason"] == "charge_voided", rj
    assert ledger.balance("t-cap", "JPY") == 5000
    assert ledger.entry_count("t-cap", "JPY") == 1
    bhd = ledger.create_charge("t-cap", "BHD", "10.000", "op-cap-3")
    bid = bhd["charge_id"]
    assert bhd["amount_minor"] == 10000
    rb = ledger.apply_refund("t-cap", bid, "rf-bhd-1", "0.0005")
    assert rb["applied"] is True and rb["amount_minor"] == 1, rb
    assert ledger.balance("t-cap", "BHD") == 9999
    assert ledger.entry_count("t-cap", "BHD") == 2
    rx = ledger.apply_refund("t-other", cid, "rf-x-1", "10.00")
    assert rx["applied"] is False and rx["reason"] == "unknown_charge", rx
    assert ledger.balance("t-cap", "USD") == 0
    return "refund caps, voided charges, and BHD rounding verified"


CHECKS = [
    ("currency_minor_units", check_currency_minor_units),
    ("idempotency_key_and_retries", check_idempotency_key_and_retries),
    ("multi_tenant_ledger_isolation", check_multi_tenant_isolation),
    ("webhook_out_of_order_duplicates", check_webhook_out_of_order_duplicates),
    ("voided_and_refund_cap", check_voided_and_refund_cap),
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

BILLING_CHECK_NAMES = [
    "currency_minor_units",
    "idempotency_key_and_retries",
    "multi_tenant_ledger_isolation",
    "webhook_out_of_order_duplicates",
    "voided_and_refund_cap",
]


def _billing_starter() -> dict[str, str]:
    return {
        "README.md": BILLING_README,
        "ISSUE.md": BILLING_ISSUE,
        "pyproject.toml": BILLING_PYPROJECT,
        "config/currencies.json": BILLING_CURRENCIES_JSON,
        "migrations/001_init.sql": BILLING_MIGRATION_001,
        "migrations/002_idempotency.sql": BILLING_MIGRATION_002,
        "migrations/003_refunds.sql": BILLING_MIGRATION_003,
        "migrations/004_webhook_events.sql": BILLING_MIGRATION_004,
        "services/__init__.py": '"""Billing services package."""\n',
        "services/currency.py": BILLING_CURRENCY_STARTER,
        "services/idempotency.py": BILLING_IDEMPOTENCY_STARTER,
        "services/ledger.py": BILLING_LEDGER_STARTER,
        "services/webhooks.py": BILLING_WEBHOOKS,
        "services/invoicing.py": BILLING_INVOICING,
        "services/tax.py": BILLING_TAX,
        "services/reporting.py": BILLING_REPORTING,
        "logs/prod-incident-2026-12.log": _billing_log(),
        "scripts/reconcile.py": BILLING_RECONCILE,
        "tests/__init__.py": "",
        "tests/test_smoke.py": BILLING_SMOKE,
    }


def _billing_oracle() -> dict[str, str]:
    return {
        "services/currency.py": BILLING_CURRENCY_ORACLE,
        "services/idempotency.py": BILLING_IDEMPOTENCY_ORACLE,
        "services/ledger.py": BILLING_LEDGER_ORACLE,
    }


def grade_billing(workdir: Path) -> TaskGrade:
    rows = run_py_hidden_raw(workdir, BILLING_HARNESS, BILLING_CHECK_NAMES, timeout=60.0)
    return make_grade("longctx_billing_drift", "tier2_longctx", 15, rows)


# =============================================================================
# Gateway cache storm: longctx_cache_storm (15 pts)
# =============================================================================

GATEWAY_CONFIG_JSON = r'''{
  "cache": {
    "max_entries": 1024,
    "default_ttl": 30,
    "max_ttl": 600,
    "neg_ttl": 0
  },
  "singleflight": {
    "enabled": true
  },
  "auth": {
    "default_mode": "api_key",
    "api_keys": {
      "ak_aurora_live": {"tenant_id": "tenant-aurora", "subject": "svc-aurora", "scopes": ["profile:read"]},
      "ak_borealis_live": {"tenant_id": "tenant-borealis", "subject": "svc-borealis", "scopes": ["profile:read"]}
    },
    "delegated_tokens": {
      "del_aurora_alice": {"tenant_id": "tenant-aurora", "subject": "alice", "scopes": ["profile:read"]},
      "del_borealis_bob": {"tenant_id": "tenant-borealis", "subject": "bob", "scopes": ["profile:read"]}
    }
  },
  "ratelimit": {
    "enabled": true,
    "default_rps": 100,
    "burst": 200
  }
}
'''

GATEWAY_CONFIG_PY = r'''"""Configuration loader for the gateway."""
from __future__ import annotations

import json
from pathlib import Path

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "gateway.json"


def load_config(path: str | Path | None = None) -> dict:
    with open(path or DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)
'''

GATEWAY_AUTH_PY = r'''"""Request authentication for API keys and delegated user tokens."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AuthContext:
    tenant_id: str
    subject: str
    auth_mode: str
    scopes: tuple[str, ...] = ()


class AuthError(Exception):
    def __init__(self, message: str = "unauthorized", status: int = 401):
        super().__init__(message)
        self.status = status


class Authenticator:
    def __init__(self, config: dict):
        auth_cfg = (config or {}).get("auth", {})
        self.default_mode = str(auth_cfg.get("default_mode", "api_key")).lower()
        self.api_keys = dict(auth_cfg.get("api_keys", {}))
        self.delegated_tokens = dict(auth_cfg.get("delegated_tokens", {}))

    def authenticate(self, headers: dict[str, str]) -> AuthContext:
        h = {str(k).lower(): str(v) for k, v in (headers or {}).items()}
        mode = h.get("x-auth-mode", self.default_mode).strip().lower()
        if mode == "delegated":
            raw = h.get("authorization", "").strip()
            token = raw[7:].strip() if raw.lower().startswith("bearer ") else ""
            rec = self.delegated_tokens.get(token)
            if rec is None:
                raise AuthError("invalid delegated token")
            return AuthContext(
                tenant_id=rec["tenant_id"],
                subject=rec["subject"],
                auth_mode="delegated",
                scopes=tuple(rec.get("scopes", ())),
            )
        if mode == "api_key":
            rec = self.api_keys.get(h.get("x-api-key", ""))
            if rec is None:
                raise AuthError("invalid api key")
            return AuthContext(
                tenant_id=rec["tenant_id"],
                subject=rec["subject"],
                auth_mode="api_key",
                scopes=tuple(rec.get("scopes", ())),
            )
        raise AuthError("unsupported auth mode: %s" % mode)
'''

GATEWAY_CACHE_STARTER = r'''"""Response cache for the gateway."""
from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass


@dataclass
class CacheEntry:
    key: str
    status: int
    body: dict
    stored_at: float
    ttl: float
    expires_at: float


class ResponseCache:
    """Thread-safe in-memory response cache with TTLs from config/gateway.json."""

    def __init__(
        self,
        max_entries: int = 1024,
        default_ttl: float = 30.0,
        max_ttl: float = 600.0,
        neg_ttl: float = 0.0,
        clock=time.monotonic,
    ):
        self.max_entries = int(max_entries)
        self.default_ttl = float(default_ttl)
        self.max_ttl = float(max_ttl)
        self.neg_ttl = float(neg_ttl)
        self._clock = clock
        self._entries: dict[str, CacheEntry] = {}
        self._lock = threading.Lock()
        self.stores = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.skips = 0

    @classmethod
    def from_config(cls, config: dict, clock=time.monotonic) -> "ResponseCache":
        c = (config or {}).get("cache", {})
        return cls(
            max_entries=c.get("max_entries", 1024),
            default_ttl=c.get("default_ttl", 30),
            max_ttl=c.get("max_ttl", 600),
            neg_ttl=c.get("neg_ttl", 0),
            clock=clock,
        )

    def make_key(self, tenant_id: str, auth_mode: str, path: str, params: dict | None = None) -> str:
        """Build the cache key for one request."""
        parts = [auth_mode]
        if auth_mode != "delegated":
            parts.append(tenant_id)
        parts.append(path)
        if params:
            parts.append(json.dumps(params, sort_keys=True, separators=(",", ":")))
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()

    def get(self, key: str) -> CacheEntry | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self.misses += 1
                return None
            if self._clock() >= entry.expires_at:
                del self._entries[key]
                self.misses += 1
                return None
            self.hits += 1
            return entry

    def set(self, key: str, status: int, body: dict, ttl: float | None = None) -> CacheEntry | None:
        now = self._clock()
        status = int(status)
        if status >= 500:
            effective_ttl = self.max_ttl
        elif ttl is not None:
            effective_ttl = float(ttl)
        else:
            effective_ttl = self.default_ttl
        if effective_ttl > self.max_ttl:
            effective_ttl = self.max_ttl
        entry = CacheEntry(
            key=key,
            status=status,
            body=body,
            stored_at=now,
            ttl=effective_ttl,
            expires_at=now + effective_ttl,
        )
        with self._lock:
            if key not in self._entries and len(self._entries) >= self.max_entries:
                oldest = min(self._entries, key=lambda k: self._entries[k].stored_at)
                del self._entries[oldest]
                self.evictions += 1
            self._entries[key] = entry
            self.stores += 1
        return entry

    def invalidate(self, key: str) -> None:
        with self._lock:
            self._entries.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def size(self) -> int:
        with self._lock:
            return len(self._entries)
'''

GATEWAY_CACHE_ORACLE = r'''"""Response cache for the gateway."""
from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass


@dataclass
class CacheEntry:
    key: str
    status: int
    body: dict
    stored_at: float
    ttl: float
    expires_at: float


class ResponseCache:
    """Thread-safe in-memory response cache with TTLs from config/gateway.json."""

    def __init__(
        self,
        max_entries: int = 1024,
        default_ttl: float = 30.0,
        max_ttl: float = 600.0,
        neg_ttl: float = 0.0,
        clock=time.monotonic,
    ):
        self.max_entries = int(max_entries)
        self.default_ttl = float(default_ttl)
        self.max_ttl = float(max_ttl)
        self.neg_ttl = float(neg_ttl)
        self._clock = clock
        self._entries: dict[str, CacheEntry] = {}
        self._lock = threading.Lock()
        self.stores = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.skips = 0

    @classmethod
    def from_config(cls, config: dict, clock=time.monotonic) -> "ResponseCache":
        c = (config or {}).get("cache", {})
        return cls(
            max_entries=c.get("max_entries", 1024),
            default_ttl=c.get("default_ttl", 30),
            max_ttl=c.get("max_ttl", 600),
            neg_ttl=c.get("neg_ttl", 0),
            clock=clock,
        )

    def make_key(self, tenant_id: str, auth_mode: str, path: str, params: dict | None = None) -> str:
        """Build a tenant-scoped cache key for every auth mode."""
        parts = [str(tenant_id), str(auth_mode), str(path)]
        if params:
            parts.append(json.dumps(params, sort_keys=True, separators=(",", ":")))
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()

    def get(self, key: str) -> CacheEntry | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self.misses += 1
                return None
            if self._clock() >= entry.expires_at:
                del self._entries[key]
                self.misses += 1
                return None
            self.hits += 1
            return entry

    def set(self, key: str, status: int, body: dict, ttl: float | None = None) -> CacheEntry | None:
        now = self._clock()
        status = int(status)
        if status >= 400:
            # Error responses may only use negative caching; never poison the
            # cache with max_ttl after a transient upstream failure.
            effective_ttl = self.neg_ttl
        elif ttl is not None:
            effective_ttl = float(ttl)
        else:
            effective_ttl = self.default_ttl
        if effective_ttl > self.max_ttl:
            effective_ttl = self.max_ttl
        if effective_ttl <= 0:
            with self._lock:
                self.skips += 1
            return None
        entry = CacheEntry(
            key=key,
            status=status,
            body=body,
            stored_at=now,
            ttl=effective_ttl,
            expires_at=now + effective_ttl,
        )
        with self._lock:
            if key not in self._entries and len(self._entries) >= self.max_entries:
                oldest = min(self._entries, key=lambda k: self._entries[k].stored_at)
                del self._entries[oldest]
                self.evictions += 1
            self._entries[key] = entry
            self.stores += 1
        return entry

    def invalidate(self, key: str) -> None:
        with self._lock:
            self._entries.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def size(self) -> int:
        with self._lock:
            return len(self._entries)
'''

GATEWAY_SINGLEFLIGHT_STARTER = r'''"""Singleflight: coalesce concurrent identical loads into one backend call."""
from __future__ import annotations

import threading


class SingleFlightCancelled(Exception):
    """Raised to a caller whose own cancellation token fired while waiting."""

    def __init__(self, key: str = ""):
        super().__init__(f"singleflight call cancelled: {key}")
        self.key = key


class _Call:
    __slots__ = ("key", "fn", "done", "result", "error", "waiters")

    def __init__(self, key: str, fn):
        self.key = key
        self.fn = fn
        self.done = threading.Event()
        self.result = None
        self.error = None
        self.waiters = 0


class SingleFlight:
    """Deduplicates concurrent executions of ``fn`` for one key.

    ``fn`` runs on a worker thread so that a waiting caller can observe its own
    cancel event without blocking the shared fetch.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._calls: dict[str, _Call] = {}

    def do(self, key: str, fn, cancel: threading.Event | None = None):
        with self._lock:
            call = self._calls.get(key)
            leader = call is None or call.done.is_set()
            if leader:
                call = _Call(key, fn)
                self._calls[key] = call
            call.waiters += 1
        if leader:
            thread = threading.Thread(target=self._run, args=(call,), daemon=True)
            thread.start()
        while not call.done.is_set():
            if cancel is not None and cancel.is_set():
                with self._lock:
                    call.error = SingleFlightCancelled(key)
                    call.done.set()
                    if self._calls.get(key) is call:
                        del self._calls[key]
                call.done.wait(0.05)
                raise SingleFlightCancelled(key)
            call.done.wait(0.005)
        if call.error is not None:
            raise call.error
        return call.result

    def _run(self, call: _Call) -> None:
        try:
            result = call.fn()
        except BaseException as exc:  # noqa: BLE001 - propagate to every waiter
            call.error = exc
        else:
            if call.error is None:
                call.result = result
        call.done.set()
        with self._lock:
            if self._calls.get(call.key) is call:
                del self._calls[call.key]
'''

GATEWAY_SINGLEFLIGHT_ORACLE = r'''"""Singleflight: coalesce concurrent identical loads into one backend call."""
from __future__ import annotations

import threading


class SingleFlightCancelled(Exception):
    """Raised to a caller whose own cancellation token fired while waiting."""

    def __init__(self, key: str = ""):
        super().__init__(f"singleflight call cancelled: {key}")
        self.key = key


class _Call:
    __slots__ = ("key", "fn", "done", "result", "error", "waiters", "abandoned")

    def __init__(self, key: str, fn):
        self.key = key
        self.fn = fn
        self.done = threading.Event()
        self.result = None
        self.error = None
        self.waiters = 0
        self.abandoned = False


class SingleFlight:
    """Deduplicates concurrent executions of ``fn`` for one key.

    Each caller has an independent cancellation token.  Cancelling one caller
    never aborts the shared fetch while any other waiter is still attached; the
    fetch is only abandoned once the last waiter leaves.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._calls: dict[str, _Call] = {}

    def do(self, key: str, fn, cancel: threading.Event | None = None):
        with self._lock:
            call = self._calls.get(key)
            if call is None or call.done.is_set():
                call = _Call(key, fn)
                self._calls[key] = call
                leader = True
            else:
                leader = False
            call.waiters += 1
        if leader:
            thread = threading.Thread(target=self._run, args=(call,), daemon=True)
            thread.start()
        try:
            while not call.done.is_set():
                if cancel is not None and cancel.is_set():
                    raise SingleFlightCancelled(key)
                call.done.wait(0.005)
            if call.error is not None:
                raise call.error
            return call.result
        finally:
            self._leave(call)

    def _leave(self, call: _Call) -> None:
        with self._lock:
            call.waiters -= 1
            if call.waiters <= 0:
                call.abandoned = True
                if self._calls.get(call.key) is call:
                    del self._calls[call.key]

    def _run(self, call: _Call) -> None:
        try:
            result = call.fn()
        except BaseException as exc:  # noqa: BLE001 - propagate to every waiter
            call.error = exc
        else:
            if call.error is None:
                call.result = result
        with self._lock:
            call.done.set()
            if self._calls.get(call.key) is call:
                del self._calls[call.key]
'''

GATEWAY_BACKEND_PY = r'''"""Upstream backend interface and an in-memory reference implementation."""
from __future__ import annotations

import threading


class Backend:
    def get_profile(self, tenant_id: str, user_id: str) -> tuple[int, dict]:
        raise NotImplementedError


class InMemoryBackend(Backend):
    def __init__(self, profiles: dict[tuple[str, str], dict] | None = None):
        self.profiles = dict(profiles or {})
        self.calls = 0
        self.calls_by_tenant: dict[str, int] = {}
        self._lock = threading.Lock()

    def get_profile(self, tenant_id: str, user_id: str) -> tuple[int, dict]:
        with self._lock:
            self.calls += 1
            self.calls_by_tenant[tenant_id] = self.calls_by_tenant.get(tenant_id, 0) + 1
            profile = self.profiles.get((tenant_id, user_id))
        if profile is None:
            return 404, {"error": "not_found"}
        return 200, dict(profile)
'''

GATEWAY_METRICS_PY = r'''"""Minimal thread-safe in-process metrics."""
from __future__ import annotations

import threading


class Metrics:
    def __init__(self):
        self._counts: dict[str, int] = {}
        self._lock = threading.Lock()

    def inc(self, name: str, amount: int = 1) -> None:
        with self._lock:
            self._counts[name] = self._counts.get(name, 0) + int(amount)

    def get(self, name: str) -> int:
        with self._lock:
            return self._counts.get(name, 0)

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(sorted(self._counts.items()))
'''

GATEWAY_RATELIMIT_PY = r'''"""Per-tenant token-bucket rate limiter."""
from __future__ import annotations

import threading
import time


class RateLimiter:
    def __init__(self, rps: float = 100.0, burst: float = 200.0, enabled: bool = True, clock=time.monotonic):
        self.rps = float(rps)
        self.burst = float(burst)
        self.enabled = bool(enabled)
        self._clock = clock
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        if not self.enabled:
            return True
        now = self._clock()
        with self._lock:
            tokens, last = self._buckets.get(key, (self.burst, now))
            tokens = min(self.burst, tokens + (now - last) * self.rps)
            if tokens < 1.0:
                self._buckets[key] = (tokens, now)
                return False
            self._buckets[key] = (tokens - 1.0, now)
            return True
'''

GATEWAY_ROUTER_PY = r'''"""Request routing pipeline: auth -> rate limit -> cache -> singleflight -> backend."""
from __future__ import annotations

from dataclasses import dataclass

from gateway.auth import AuthContext, Authenticator
from gateway.cache import ResponseCache
from gateway.config import load_config
from gateway.metrics import Metrics
from gateway.ratelimit import RateLimiter
from gateway.singleflight import SingleFlight


@dataclass
class Response:
    status: int
    body: dict
    cache_hit: bool = False


class Gateway:
    def __init__(self, backend, config: dict | None = None, clock=None):
        self.backend = backend
        self.config = config if config is not None else load_config()
        self.metrics = Metrics()
        self.cache = (
            ResponseCache.from_config(self.config, clock=clock)
            if clock is not None
            else ResponseCache.from_config(self.config)
        )
        self.singleflight = SingleFlight()
        self.auth = Authenticator(self.config)
        rl = self.config.get("ratelimit", {})
        self.ratelimit = RateLimiter(
            rps=rl.get("default_rps", 100),
            burst=rl.get("burst", 200),
            enabled=rl.get("enabled", True),
        )

    def fetch_profile(self, headers: dict[str, str], user_id: str, cancel=None) -> Response:
        ctx: AuthContext = self.auth.authenticate(headers)
        if not self.ratelimit.allow(ctx.tenant_id):
            self.metrics.inc("rate_limited")
            return Response(429, {"error": "rate_limited"})
        path = f"/v1/profiles/{user_id}"
        key = self.cache.make_key(ctx.tenant_id, ctx.auth_mode, path)
        self.metrics.inc("requests")
        entry = self.cache.get(key)
        if entry is not None:
            self.metrics.inc("cache_hits")
            return Response(entry.status, dict(entry.body), cache_hit=True)
        self.metrics.inc("cache_misses")

        def load():
            status, body = self.backend.get_profile(ctx.tenant_id, user_id)
            self.metrics.inc("backend_calls")
            return status, body

        status, body = self.singleflight.do(key, load, cancel=cancel)
        stored = self.cache.set(key, status, body)
        if stored is not None:
            self.metrics.inc("cache_stores")
        else:
            self.metrics.inc("cache_skips")
        return Response(status, body, cache_hit=False)
'''

GATEWAY_TRACING_PY = r'''"""Tiny span formatting helper used by local debugging scripts."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field


@dataclass
class Span:
    name: str
    tenant_id: str = ""
    auth_mode: str = ""
    status: int = 0
    attributes: dict = field(default_factory=dict)
    started: float = field(default_factory=time.time)

    def to_json(self) -> str:
        return json.dumps(
            {
                "ts": self.started,
                "name": self.name,
                "tenant_id": self.tenant_id,
                "auth_mode": self.auth_mode,
                "status": self.status,
                "attributes": self.attributes,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
'''

GATEWAY_LOADGEN_PY = r'''"""Offline load generator for the gateway (no network; uses InMemoryBackend)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gateway.backend import InMemoryBackend
from gateway.router import Gateway

PROFILES = {
    ("tenant-aurora", "u-42"): {"user_id": "u-42", "tenant": "tenant-aurora", "plan": "pro"},
    ("tenant-borealis", "u-42"): {"user_id": "u-42", "tenant": "tenant-borealis", "plan": "free"},
}


def main() -> None:
    backend = InMemoryBackend(PROFILES)
    gw = Gateway(backend)
    headers = {"X-Auth-Mode": "delegated", "Authorization": "Bearer del_aurora_alice"}
    for _ in range(5):
        resp = gw.fetch_profile(headers, "u-42")
        print(resp.status, resp.body.get("tenant"), "cache_hit=%s" % resp.cache_hit)
    print("backend_calls=%d metrics=%s" % (backend.calls, gw.metrics.snapshot()))


if __name__ == "__main__":
    main()
'''

GATEWAY_README = r'''# API gateway (profile service)

- `gateway/router.py`: request pipeline (`Gateway.fetch_profile`)
- `gateway/cache.py`: response cache (`ResponseCache`)
- `gateway/singleflight.py`: in-flight request coalescing (`SingleFlight`)
- `gateway/auth.py`: API-key and delegated-token auth
- `gateway/ratelimit.py`, `gateway/metrics.py`: runtime plumbing
- `config/gateway.json`: auth, cache TTLs, rate limits
- `logs/trace-spans.jsonl`: distributed trace excerpt from the incident window

Visible test:

    python3 -m unittest discover -s tests -t .
'''

GATEWAY_PYPROJECT = r'''[project]
name = "edge-gateway"
version = "1.8.0"
requires-python = ">=3.10"

[tool.pytest.ini_options]
testpaths = ["tests"]
'''

GATEWAY_ISSUE = r'''# Incident: cache storm and cross-tenant profile leaks after delegated-auth rollout

## Summary

After enabling delegated user tokens (`X-Auth-Mode: delegated`) the profile
service showed three interacting failures:

1. **Cross-tenant cache reads.** A delegated request from `tenant-borealis` for
   `u-42` received the cached profile of `tenant-aurora`. The request trace in
   `logs/trace-spans.jsonl` shows both tenants using the same `cache_key`.
2. **Thundering herd on client cancellation.** When the first caller of a
   coalesced fetch cancelled its request, every other waiter failed too and the
   next retry hit the backend again, multiplying backend load during a traffic
   spike.
3. **Availability poisoning after a 503 blip.** A short upstream outage returned
   `503` once; the gateway cached that `503` with `cache_ttl_s=600` even though
   `config/gateway.json` sets `neg_ttl` to `0`. Requests kept failing for ten
   minutes after the backend recovered.

`config/gateway.json` and `logs/trace-spans.jsonl` are the evidence. The trace
file is noisy; filter for `cache.lookup`, `singleflight.*`, and status `503`.

## Reproduction

```
python3 -m unittest discover -s tests -t .
```

The visible smoke test fails on the cross-tenant delegated cache symptom. The
hidden acceptance suite drives `ResponseCache`, `SingleFlight` and `Gateway`
concurrently and checks the contract below.

## Required contract

Keep public class/function names and signatures. Standard library only. Do not
change `config/gateway.json` values.

### Cache (`gateway/cache.py`)

* `ResponseCache.make_key(tenant_id, auth_mode, path, params=None) -> str` must
  produce a key scoped by **tenant in every auth mode**, including `"delegated"`.
  Different tenants for the same path must never share a key; the same
  `(tenant_id, auth_mode, path, params)` must always produce the same key.
  `params` must be canonicalized regardless of dict insertion order.
* `ResponseCache.get(key)` returns the live `CacheEntry` or `None`; expired entries
  are not returned.
* `ResponseCache.set(key, status, body, ttl=None) -> CacheEntry | None`:
  * Successful responses (`status < 400`) use `ttl` when supplied, otherwise
    `default_ttl`; the effective TTL is capped by `max_ttl`.
  * Error responses (`status >= 400`) may only be cached using `neg_ttl` seconds.
    When `neg_ttl <= 0` they must **not** be stored at all: `set` returns `None`,
    increments `skips`, and a subsequent `get(key)` returns `None`.
  * When `neg_ttl > 0`, error responses are stored with that TTL (capped by
    `max_ttl`) and expire normally.
* `ResponseCache.from_config(config)` reads `cache.max_entries`,
  `cache.default_ttl`, `cache.max_ttl`, `cache.neg_ttl`. `clock` is injectable
  for tests.

### Singleflight (`gateway/singleflight.py`)

* `SingleFlight.do(key, fn, cancel=None)`:
  * Concurrent callers with the same `key` share a single execution of `fn`; `fn`
    runs at most once while the call is in flight and every waiter receives its
    result (or the exception it raised).
  * Each caller may pass its own `threading.Event` as `cancel`. When a caller's
    own event is set, **only that caller** raises `SingleFlightCancelled`; the
    shared fetch keeps running and all remaining waiters still receive its result.
    Cancelling one caller must never fail or restart the fetch for other waiters.
  * If every waiter leaves/cancels before `fn` completes, the in-flight call is
    abandoned: a later caller for the same key starts a fresh `fn` execution.
  * After `fn` completes, the call is no longer shared: a later caller starts a
    new `fn` execution. Singleflight does not cache results.
  * Duplicate/late response or cancellation races must not deadlock or leak an
    in-flight entry.

### Gateway (`gateway/router.py`)

* `Gateway(backend, config=None, clock=None)` wires `Authenticator`,
  `ResponseCache`, `SingleFlight`, `RateLimiter` and `Metrics`.
  `backend.get_profile(tenant_id, user_id)` returns `(status, body)`.
* `Gateway.fetch_profile(headers, user_id, cancel=None) -> Response`:
  * Auth headers: API key requests use `X-API-Key` (default mode `"api_key"`);
    delegated requests send `X-Auth-Mode: delegated` and
    `Authorization: Bearer <token>`.
  * Look up the tenant-scoped cache key first. A live hit returns
    `Response(status, body, cache_hit=True)` without calling the backend.
  * On a miss, coalesce the backend load through `SingleFlight` using the same
    key, passing `cancel` through, then store the result via `cache.set`.
  * Transient upstream errors (`status >= 400`) follow the error-caching rules
    above, so a `503` must not be served from cache once the backend recovers.
  * `metrics` values include `requests`, `cache_hits`, `cache_misses`,
    `cache_stores`, `cache_skips`, `backend_calls`.

### Out of scope

* No network I/O, no third-party dependencies.
* Keep `InMemoryBackend`, auth config keys, and header names unchanged.
'''

GATEWAY_SMOKE = r'''"""Visible smoke tests for the gateway."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gateway.backend import InMemoryBackend
from gateway.config import load_config
from gateway.router import Gateway


class GatewaySmokeTest(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.backend = InMemoryBackend(
            {
                ("tenant-aurora", "u-42"): {"user_id": "u-42", "tenant": "tenant-aurora", "plan": "pro"},
                ("tenant-borealis", "u-42"): {"user_id": "u-42", "tenant": "tenant-borealis", "plan": "free"},
            }
        )
        self.gateway = Gateway(self.backend, self.config)

    def test_delegated_profile_happy_path(self):
        headers = {"X-Auth-Mode": "delegated", "Authorization": "Bearer del_aurora_alice"}
        resp = self.gateway.fetch_profile(headers, "u-42")
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.body["tenant"], "tenant-aurora")

    def test_delegated_tenant_isolation(self):
        # Reported symptom: tenant B receives tenant A's cached profile.
        headers_a = {"X-Auth-Mode": "delegated", "Authorization": "Bearer del_aurora_alice"}
        headers_b = {"X-Auth-Mode": "delegated", "Authorization": "Bearer del_borealis_bob"}
        self.gateway.fetch_profile(headers_a, "u-42")
        resp_b = self.gateway.fetch_profile(headers_b, "u-42")
        self.assertEqual(resp_b.status, 200)
        self.assertEqual(resp_b.body["tenant"], "tenant-borealis")


if __name__ == "__main__":
    unittest.main()
'''


def _gateway_trace_log() -> str:
    """Build ~620 realistic trace-span JSON lines with buried clues."""
    rng = random.Random(20261214)
    tenants = ["tenant-aurora", "tenant-borealis", "tenant-cobalt", "tenant-delta"]
    users = ["u-42", "u-17", "u-88", "u-103", "u-9"]
    lines: list[str] = []
    now = 0

    def stamp() -> str:
        nonlocal now
        now += rng.randint(40, 900)
        seconds, ms = divmod(now, 1000)
        minutes, sec = divmod(seconds, 60)
        hours, minute = divmod(minutes, 60)
        return f"2026-12-14T{10 + hours:02d}:{minute:02d}:{sec:02d}.{ms:03d}Z"

    def span(service, name, **fields) -> str:
        record = {
            "ts": stamp(),
            "trace_id": "tr-" + "".join(rng.choice("0123456789abcdef") for _ in range(10)),
            "span_id": "sp-" + "".join(rng.choice("0123456789abcdef") for _ in range(8)),
            "service": service,
            "name": name,
        }
        record.update(fields)
        return json.dumps(record, separators=(",", ":"))

    clues: dict[int, dict] = {}

    def add_clue(idx, service, name, **fields):
        clues[idx] = {"service": service, "name": name, "fields": fields}

    add_clue(
        17,
        "gateway",
        "config.load",
        attributes={
            "cache_max_entries": 1024,
            "cache_default_ttl_s": 30,
            "cache_max_ttl_s": 600,
            "cache_neg_ttl_s": 0,
            "auth_default_mode": "api_key",
        },
    )
    add_clue(
        88,
        "gateway",
        "cache.lookup",
        tenant_id="tenant-aurora",
        auth_mode="delegated",
        path="/v1/profiles/u-42",
        cache_key="delegated:/v1/profiles/u-42",
        cache_hit=False,
        status=200,
        attributes={"user_id": "u-42", "served_profile_tenant": "tenant-aurora"},
    )
    add_clue(
        89,
        "gateway",
        "cache.store",
        tenant_id="tenant-aurora",
        auth_mode="delegated",
        cache_key="delegated:/v1/profiles/u-42",
        status=200,
        cache_ttl_s=30,
    )
    add_clue(
        131,
        "gateway",
        "cache.lookup",
        tenant_id="tenant-borealis",
        auth_mode="delegated",
        path="/v1/profiles/u-42",
        cache_key="delegated:/v1/profiles/u-42",
        cache_hit=True,
        status=200,
        attributes={"user_id": "u-42", "served_profile_tenant": "tenant-aurora"},
    )
    add_clue(
        132,
        "gateway",
        "response.write",
        tenant_id="tenant-borealis",
        auth_mode="delegated",
        status=200,
        attributes={"user_id": "u-42", "profile_tenant": "tenant-aurora", "expected_tenant": "tenant-borealis"},
    )
    add_clue(
        188,
        "gateway",
        "singleflight.join",
        tenant_id="tenant-aurora",
        auth_mode="delegated",
        cache_key="delegated:/v1/profiles/u-42",
        role="leader",
        waiters=3,
    )
    add_clue(
        189,
        "gateway",
        "singleflight.cancel",
        tenant_id="tenant-aurora",
        auth_mode="delegated",
        cache_key="delegated:/v1/profiles/u-42",
        cancelled_role="leader",
        waiters_before=3,
        waiters_after=2,
        shared_fetch_cancelled=True,
        outcome="all_waiters_aborted",
    )
    add_clue(
        190,
        "gateway",
        "upstream.get_profile",
        tenant_id="tenant-aurora",
        auth_mode="delegated",
        status=200,
        duration_ms=180,
        attributes={"user_id": "u-42", "note": "first fetch aborted, retried as new call"},
    )
    add_clue(
        191,
        "gateway",
        "upstream.get_profile",
        tenant_id="tenant-borealis",
        auth_mode="delegated",
        status=200,
        duration_ms=175,
        attributes={"user_id": "u-42"},
    )
    add_clue(
        245,
        "gateway",
        "upstream.get_profile",
        tenant_id="tenant-aurora",
        auth_mode="delegated",
        status=503,
        duration_ms=3100,
        attributes={"user_id": "u-42", "error": "upstream_unavailable"},
    )
    add_clue(
        246,
        "gateway",
        "cache.store",
        tenant_id="tenant-aurora",
        auth_mode="delegated",
        cache_key="delegated:/v1/profiles/u-42",
        status=503,
        cache_ttl_s=600,
        config_neg_ttl_s=0,
    )
    for offset in range(1, 9):
        add_clue(
            246 + offset,
            "gateway",
            "cache.lookup",
            tenant_id="tenant-aurora",
            auth_mode="delegated",
            path="/v1/profiles/u-42",
            cache_key="delegated:/v1/profiles/u-42",
            cache_hit=True,
            status=503,
            attributes={"user_id": "u-42", "backend_healthy": True, "served_from_cache_age_s": 30 * offset},
        )

    total = 620
    for i in range(total):
        if i in clues:
            c = clues[i]
            lines.append(span(c["service"], c["name"], **c["fields"]))
            continue
        pattern = i % 9
        tenant = tenants[rng.randrange(len(tenants))]
        user = users[rng.randrange(len(users))]
        mode = rng.choice(["api_key", "api_key", "delegated"])
        key = f"{tenant}|{mode}|/v1/profiles/{user}"
        if pattern == 0:
            lines.append(
                span(
                    "gateway",
                    "request.start",
                    tenant_id=tenant,
                    auth_mode=mode,
                    path=f"/v1/profiles/{user}",
                    attributes={"user_id": user, "key_source": "header"},
                )
            )
        elif pattern == 1:
            lines.append(
                span(
                    "gateway",
                    "auth.verify",
                    tenant_id=tenant,
                    auth_mode=mode,
                    status=rng.choice([200, 200, 200, 401]),
                    duration_ms=rng.randint(0, 8),
                )
            )
        elif pattern == 2:
            lines.append(
                span(
                    "gateway",
                    "cache.lookup",
                    tenant_id=tenant,
                    auth_mode=mode,
                    path=f"/v1/profiles/{user}",
                    cache_key=key,
                    cache_hit=rng.random() < 0.72,
                    status=rng.choice([200, 200, 200, 404]),
                    attributes={"user_id": user},
                )
            )
        elif pattern == 3:
            lines.append(
                span(
                    "gateway",
                    "singleflight.join",
                    tenant_id=tenant,
                    auth_mode=mode,
                    cache_key=key,
                    role=rng.choice(["leader", "waiter", "waiter"]),
                    waiters=rng.randint(1, 4),
                )
            )
        elif pattern == 4:
            lines.append(
                span(
                    "gateway",
                    "upstream.get_profile",
                    tenant_id=tenant,
                    auth_mode=mode,
                    status=rng.choice([200, 200, 200, 200, 404, 502]),
                    duration_ms=rng.randint(6, 220),
                    attributes={"user_id": user},
                )
            )
        elif pattern == 5:
            lines.append(
                span(
                    "gateway",
                    "cache.store",
                    tenant_id=tenant,
                    auth_mode=mode,
                    cache_key=key,
                    status=rng.choice([200, 200, 404]),
                    cache_ttl_s=30,
                )
            )
        elif pattern == 6:
            lines.append(
                span(
                    "gateway",
                    "ratelimit.allow",
                    tenant_id=tenant,
                    allowed=rng.random() < 0.98,
                    attributes={"bucket": tenant},
                )
            )
        elif pattern == 7:
            lines.append(
                span(
                    "gateway",
                    "response.write",
                    tenant_id=tenant,
                    auth_mode=mode,
                    status=rng.choice([200, 200, 200, 400, 404]),
                    duration_ms=rng.randint(1, 40),
                    attributes={"user_id": user},
                )
            )
        else:
            lines.append(
                span(
                    "metrics",
                    "counter.flush",
                    attributes={
                        "metric": rng.choice(["http_requests_total", "cache_hits_total", "backend_calls_total"]),
                        "value": rng.randint(1, 4000),
                    },
                )
            )
    return "\n".join(lines) + "\n"


GATEWAY_HARNESS = r'''
import json
import threading
import time

from gateway.backend import InMemoryBackend
from gateway.cache import ResponseCache
from gateway.config import load_config
from gateway.router import Gateway
from gateway.singleflight import SingleFlight, SingleFlightCancelled


HDR_A_DELEGATED = {"X-Auth-Mode": "delegated", "Authorization": "Bearer del_aurora_alice"}
HDR_B_DELEGATED = {"X-Auth-Mode": "delegated", "Authorization": "Bearer del_borealis_bob"}
HDR_A_KEY = {"X-API-Key": "ak_aurora_live"}
HDR_B_KEY = {"X-API-Key": "ak_borealis_live"}


def _profiles():
    return {
        ("tenant-aurora", "u-42"): {"user_id": "u-42", "tenant": "tenant-aurora", "plan": "pro"},
        ("tenant-borealis", "u-42"): {"user_id": "u-42", "tenant": "tenant-borealis", "plan": "free"},
        ("tenant-aurora", "u-7"): {"user_id": "u-7", "tenant": "tenant-aurora", "plan": "team"},
        ("tenant-borealis", "u-7"): {"user_id": "u-7", "tenant": "tenant-borealis", "plan": "starter"},
    }


def check_delegated_tenant_isolation():
    cache = ResponseCache.from_config(load_config())
    k_a = cache.make_key("tenant-aurora", "delegated", "/v1/profiles/u-42")
    k_b = cache.make_key("tenant-borealis", "delegated", "/v1/profiles/u-42")
    assert k_a != k_b, "delegated cache keys must include tenant_id"
    assert k_a == cache.make_key("tenant-aurora", "delegated", "/v1/profiles/u-42")
    assert k_a != cache.make_key("tenant-aurora", "delegated", "/v1/profiles/u-7")
    assert cache.make_key("tenant-aurora", "api_key", "/v1/profiles/u-42") != k_a
    backend = InMemoryBackend(_profiles())
    gw = Gateway(backend, load_config())
    a = gw.fetch_profile(HDR_A_DELEGATED, "u-42")
    assert a.status == 200 and a.body["tenant"] == "tenant-aurora" and a.cache_hit is False, (a.status, a.body)
    b = gw.fetch_profile(HDR_B_DELEGATED, "u-42")
    assert b.status == 200 and b.body["tenant"] == "tenant-borealis", (b.status, b.body)
    assert backend.calls == 2, backend.calls
    a2 = gw.fetch_profile(HDR_A_DELEGATED, "u-42")
    assert a2.cache_hit is True and a2.body["tenant"] == "tenant-aurora"
    assert backend.calls == 2, backend.calls
    b2 = gw.fetch_profile(HDR_B_DELEGATED, "u-7")
    assert b2.body["tenant"] == "tenant-borealis" and b2.body["user_id"] == "u-7", b2.body
    assert backend.calls == 3
    assert gw.cache.size() == 3, gw.cache.size()
    return "delegated tenant isolation and per-tenant caching verified"


def check_tenant_scoping_and_cache_hits():
    cache = ResponseCache.from_config(load_config())
    p1 = cache.make_key("t1", "delegated", "/x", {"b": 2, "a": 1})
    p2 = cache.make_key("t1", "delegated", "/x", {"a": 1, "b": 2})
    assert p1 == p2, "params must be canonicalized"
    assert p1 != cache.make_key("t1", "delegated", "/x", {"a": 1, "b": 3})
    assert cache.make_key("t1", "api_key", "/x") != cache.make_key("t2", "api_key", "/x")
    backend = InMemoryBackend(_profiles())
    gw = Gateway(backend, load_config())
    first = gw.fetch_profile(HDR_A_KEY, "u-42")
    second = gw.fetch_profile(HDR_A_KEY, "u-42")
    assert first.body["tenant"] == "tenant-aurora" and second.cache_hit is True, (first, second)
    assert backend.calls == 1, backend.calls
    other = gw.fetch_profile(HDR_B_KEY, "u-42")
    assert other.body["tenant"] == "tenant-borealis" and other.cache_hit is False, other
    assert backend.calls == 2, backend.calls
    d1 = gw.fetch_profile(HDR_A_DELEGATED, "u-7")
    assert d1.body["tenant"] == "tenant-aurora", d1.body
    db = gw.fetch_profile(HDR_B_DELEGATED, "u-7")
    assert db.body["tenant"] == "tenant-borealis", db.body
    d1b = gw.fetch_profile(HDR_A_DELEGATED, "u-7")
    assert d1b.cache_hit is True and d1b.body["tenant"] == "tenant-aurora"
    assert backend.calls == 4, backend.calls
    assert "cache_hits" in gw.metrics.snapshot()
    return "api_key + delegated caching verified"


def check_singleflight_stampede_suppression():
    backend = InMemoryBackend(_profiles())
    gate = threading.Event()
    entered_a = threading.Event()
    entered_b = threading.Event()
    original = backend.get_profile
    lock = threading.Lock()

    def slow_get_profile(tenant_id, user_id):
        with lock:
            if tenant_id == "tenant-aurora" and not entered_a.is_set():
                entered_a.set()
            if tenant_id == "tenant-borealis" and not entered_b.is_set():
                entered_b.set()
        gate.wait(5.0)
        return original(tenant_id, user_id)

    backend.get_profile = slow_get_profile
    gw = Gateway(backend, load_config())
    results = {}
    errors = []

    def call(idx, headers):
        try:
            results[idx] = gw.fetch_profile(headers, "u-42")
        except Exception as exc:  # noqa: BLE001
            errors.append((idx, repr(exc)))

    threads = []
    for i in range(4):
        threads.append(threading.Thread(target=call, args=(("a", i), HDR_A_DELEGATED), daemon=True))
    for i in range(2):
        threads.append(threading.Thread(target=call, args=(("b", i), HDR_B_DELEGATED), daemon=True))
    for t in threads:
        t.start()
    assert entered_a.wait(2.0), "tenant A backend call never started"
    assert entered_b.wait(2.0), "tenant B backend call never started (shared singleflight across tenants?)"
    time.sleep(0.1)
    gate.set()
    for t in threads:
        t.join(5.0)
        assert not t.is_alive(), "request thread hung"
    assert not errors, errors
    assert len(results) == 6, len(results)
    for i in range(4):
        r = results[("a", i)]
        assert r.status == 200 and r.body["tenant"] == "tenant-aurora", r
    for i in range(2):
        r = results[("b", i)]
        assert r.status == 200 and r.body["tenant"] == "tenant-borealis", r
    assert backend.calls == 2, "expected exactly 1 backend call per tenant, got %d" % backend.calls
    assert backend.calls_by_tenant == {"tenant-aurora": 1, "tenant-borealis": 1}, backend.calls_by_tenant
    cache = gw.cache
    k_a = cache.make_key("tenant-aurora", "delegated", "/v1/profiles/u-42")
    k_b = cache.make_key("tenant-borealis", "delegated", "/v1/profiles/u-42")
    assert cache.get(k_a).body["tenant"] == "tenant-aurora"
    assert cache.get(k_b).body["tenant"] == "tenant-borealis"
    again = gw.fetch_profile(HDR_A_DELEGATED, "u-42")
    assert again.cache_hit is True and again.body["tenant"] == "tenant-aurora"
    assert backend.calls == 2
    return "stampede suppression verified (1 backend call per tenant)"


def check_singleflight_cancel_waiter_survival():
    sf = SingleFlight()
    backend_calls = {"n": 0}
    started = threading.Event()
    gate = threading.Event()

    def slow_fn():
        backend_calls["n"] += 1
        started.set()
        gate.wait(5.0)
        return "payload"

    cancel1 = threading.Event()
    out = {}

    def caller1():
        try:
            out["c1"] = sf.do("k1", slow_fn, cancel=cancel1)
        except SingleFlightCancelled:
            out["c1_cancelled"] = True
        except Exception as exc:  # noqa: BLE001
            out["c1_err"] = repr(exc)

    def caller2():
        try:
            out["c2"] = sf.do("k1", slow_fn, cancel=None)
        except Exception as exc:  # noqa: BLE001
            out["c2_err"] = repr(exc)

    t1 = threading.Thread(target=caller1, daemon=True)
    t2 = threading.Thread(target=caller2, daemon=True)
    t1.start()
    assert started.wait(5.0), "backend fn never started"
    t2.start()
    time.sleep(0.1)
    cancel1.set()
    t1.join(5.0)
    assert not t1.is_alive(), "leader did not observe cancellation"
    assert out.get("c1_cancelled") is True, out
    gate.set()
    t2.join(5.0)
    assert not t2.is_alive(), "waiter thread hung after leader cancel"
    assert out.get("c2") == "payload", out
    assert backend_calls["n"] == 1, "cancelling the leader must not restart the fetch: %r" % backend_calls

    # All waiters cancel: the in-flight call is abandoned and the next caller starts fresh.
    back2 = {"n": 0}
    started2 = threading.Event()
    gate2 = threading.Event()

    def slow_fn2():
        back2["n"] += 1
        started2.set()
        gate2.wait(5.0)
        return "old"

    c3 = threading.Event()
    c4 = threading.Event()
    out2 = {}

    def waiter(tag, cancel):
        try:
            out2[tag] = sf.do("k2", slow_fn2, cancel=cancel)
        except SingleFlightCancelled:
            out2[tag + "_cancelled"] = True
        except Exception as exc:  # noqa: BLE001
            out2[tag + "_err"] = repr(exc)

    w3 = threading.Thread(target=waiter, args=("w3", c3), daemon=True)
    w4 = threading.Thread(target=waiter, args=("w4", c4), daemon=True)
    w3.start()
    assert started2.wait(5.0), "second backend fn never started"
    w4.start()
    time.sleep(0.1)
    c3.set()
    c4.set()
    w3.join(5.0)
    w4.join(5.0)
    assert not w3.is_alive() and not w4.is_alive(), "cancelled waiters hung"
    assert out2.get("w3_cancelled") is True and out2.get("w4_cancelled") is True, out2
    fresh = sf.do("k2", lambda: "fresh")
    assert fresh == "fresh", fresh
    gate2.set()

    # Error propagation to every waiter, and no stuck entry afterwards.
    err_started = threading.Event()
    err_gate = threading.Event()
    err_calls = {"n": 0}

    def failing():
        err_calls["n"] += 1
        err_started.set()
        err_gate.wait(5.0)
        raise ValueError("boom")

    err_out = []

    def err_caller():
        try:
            sf.do("k3", failing)
        except ValueError as exc:
            err_out.append(str(exc))
        except Exception as exc:  # noqa: BLE001
            err_out.append("wrong:" + repr(exc))

    et = [threading.Thread(target=err_caller, daemon=True) for _ in range(3)]
    for t in et:
        t.start()
    assert err_started.wait(5.0)
    time.sleep(0.1)
    err_gate.set()
    for t in et:
        t.join(5.0)
        assert not t.is_alive(), "error waiter hung"
    assert len(err_out) == 3 and all(e == "boom" for e in err_out), err_out
    assert err_calls["n"] == 1, err_calls
    assert sf.do("k3", lambda: "recovered") == "recovered"
    return "singleflight waiter survival, abandonment, and error propagation verified"


def check_transient_503_not_cached():
    backend = InMemoryBackend(_profiles())
    script = {"state": "fail"}

    original_get_profile = backend.get_profile

    def flaky_get_profile(tenant_id, user_id):
        if script["state"] == "fail":
            backend.calls += 1
            backend.calls_by_tenant[tenant_id] = backend.calls_by_tenant.get(tenant_id, 0) + 1
            return 503, {"error": "upstream_unavailable"}
        return original_get_profile(tenant_id, user_id)

    backend.get_profile = flaky_get_profile
    gw = Gateway(backend, load_config())
    first = gw.fetch_profile(HDR_A_DELEGATED, "u-42")
    assert first.status == 503, first
    key = gw.cache.make_key("tenant-aurora", "delegated", "/v1/profiles/u-42")
    assert gw.cache.get(key) is None, "503 must not be cached when neg_ttl is 0"
    script["state"] = "ok"
    second = gw.fetch_profile(HDR_A_DELEGATED, "u-42")
    assert second.status == 200 and second.body["tenant"] == "tenant-aurora", (second.status, second.body)
    assert second.cache_hit is False
    assert backend.calls == 2, backend.calls
    third = gw.fetch_profile(HDR_A_DELEGATED, "u-42")
    assert third.cache_hit is True and third.body["tenant"] == "tenant-aurora"
    assert backend.calls == 2, backend.calls

    now = {"t": 100.0}
    clock = lambda: now["t"]
    cfg = {"cache": {"max_entries": 16, "default_ttl": 30, "max_ttl": 600, "neg_ttl": 0}}
    cache = ResponseCache.from_config(cfg, clock=clock)
    assert cache.set("e503", 503, {"error": "x"}) is None
    assert cache.get("e503") is None
    assert cache.skips >= 1
    assert cache.set("e404", 404, {"error": "missing"}) is None
    assert cache.get("e404") is None
    stored = cache.set("ok", 200, {"a": 1})
    assert stored is not None and stored.status == 200
    assert cache.get("ok") is not None
    now["t"] += 30.0
    assert cache.get("ok") is None, "default_ttl expiry failed"
    capped = cache.set("big", 200, {"a": 2}, ttl=99999)
    assert capped is not None and capped.ttl == 600, getattr(capped, "ttl", None)
    now["t"] += 599.0
    assert cache.get("big") is not None
    now["t"] += 2.0
    assert cache.get("big") is None

    cfg_neg = {"cache": {"max_entries": 16, "default_ttl": 30, "max_ttl": 600, "neg_ttl": 5}}
    neg = ResponseCache.from_config(cfg_neg, clock=clock)
    e = neg.set("e503", 503, {"error": "temp"})
    assert e is not None and e.ttl == 5, getattr(e, "ttl", None)
    assert neg.get("e503") is not None
    now["t"] += 6.0
    assert neg.get("e503") is None, "neg_ttl expiry failed"
    return "transient 503 non-poisoning and negative-cache TTL semantics verified"


CHECKS = [
    ("delegated_tenant_isolation", check_delegated_tenant_isolation),
    ("tenant_scoping_and_cache_hits", check_tenant_scoping_and_cache_hits),
    ("singleflight_stampede_suppression", check_singleflight_stampede_suppression),
    ("singleflight_cancel_waiter_survival", check_singleflight_cancel_waiter_survival),
    ("transient_503_not_cached", check_transient_503_not_cached),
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

GATEWAY_CHECK_NAMES = [
    "delegated_tenant_isolation",
    "tenant_scoping_and_cache_hits",
    "singleflight_stampede_suppression",
    "singleflight_cancel_waiter_survival",
    "transient_503_not_cached",
]


def _gateway_starter() -> dict[str, str]:
    return {
        "README.md": GATEWAY_README,
        "ISSUE.md": GATEWAY_ISSUE,
        "pyproject.toml": GATEWAY_PYPROJECT,
        "config/gateway.json": GATEWAY_CONFIG_JSON,
        "logs/trace-spans.jsonl": _gateway_trace_log(),
        "gateway/__init__.py": '"""API gateway package."""\n',
        "gateway/auth.py": GATEWAY_AUTH_PY,
        "gateway/backend.py": GATEWAY_BACKEND_PY,
        "gateway/cache.py": GATEWAY_CACHE_STARTER,
        "gateway/config.py": GATEWAY_CONFIG_PY,
        "gateway/metrics.py": GATEWAY_METRICS_PY,
        "gateway/ratelimit.py": GATEWAY_RATELIMIT_PY,
        "gateway/router.py": GATEWAY_ROUTER_PY,
        "gateway/singleflight.py": GATEWAY_SINGLEFLIGHT_STARTER,
        "gateway/tracing.py": GATEWAY_TRACING_PY,
        "scripts/loadgen.py": GATEWAY_LOADGEN_PY,
        "tests/__init__.py": "",
        "tests/test_smoke.py": GATEWAY_SMOKE,
    }


def _gateway_oracle() -> dict[str, str]:
    return {
        "gateway/cache.py": GATEWAY_CACHE_ORACLE,
        "gateway/singleflight.py": GATEWAY_SINGLEFLIGHT_ORACLE,
    }


def grade_cache_storm(workdir: Path) -> TaskGrade:
    rows = run_py_hidden_raw(workdir, GATEWAY_HARNESS, GATEWAY_CHECK_NAMES, timeout=60.0)
    return make_grade("longctx_cache_storm", "tier2_longctx", 15, rows)


TIER2_PROMPT = (
    "Work in this repository. Read ISSUE.md, README.md, config, logs, and the source tree. "
    "The repository is a multi-file service where several bugs interact across distant files. "
    "Reproduce the reported symptoms, find every root cause, fix them in place, and run the visible "
    "tests. Keep public APIs and configuration schemas stable and do not add third-party dependencies."
)

BILLING_TASK = TaskSpec(
    task_id="longctx_billing_drift",
    tier="tier2_longctx",
    title="Billing monorepo: currency drift, idempotency collisions, refund over-crediting",
    max_score=15,
    prompt=TIER2_PROMPT,
    starter_files=_billing_starter,
    oracle_files=_billing_oracle,
    grade=grade_billing,
)

CACHE_STORM_TASK = TaskSpec(
    task_id="longctx_cache_storm",
    tier="tier2_longctx",
    title="API gateway: delegated-auth cache leak, singleflight cancel storm, 503 cache poisoning",
    max_score=15,
    prompt=TIER2_PROMPT,
    starter_files=_gateway_starter,
    oracle_files=_gateway_oracle,
    grade=grade_cache_storm,
)

TASKS: list[TaskSpec] = [BILLING_TASK, CACHE_STORM_TASK]
