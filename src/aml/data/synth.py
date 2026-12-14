"""Generate a SMALL synthetic sample in the exact IBM AML file format.

Purpose: tests, CI and offline development only. It is NOT the IBM dataset and
must never be used to report results. Real results come from HI-Small.

    python -m aml.data.synth --out data/sample --accounts 3000 --days 10

Writes <out>/SAMPLE_Trans.csv and <out>/SAMPLE_Patterns.txt.
"""

import argparse
import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

HEADER = (
    "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
    "Amount Paid,Payment Currency,Payment Format,Is Laundering"
)
FORMATS = ["ACH", "Cheque", "Credit Card", "Cash", "Wire", "Reinvestment", "Bitcoin"]
FORMAT_W = [0.35, 0.2, 0.25, 0.1, 0.06, 0.03, 0.01]
CURRENCIES = ["US Dollar", "Euro", "Rupee", "Yuan", "UK Pound"]
CURRENCY_W = [0.5, 0.2, 0.15, 0.1, 0.05]
START = datetime(2022, 9, 1)


@dataclass
class Txn:
    ts: datetime
    src: tuple[str, str]
    dst: tuple[str, str]
    amount: float
    currency: str
    fmt: str
    laundering: bool

    def line(self) -> str:
        a = f"{self.amount:.2f}"
        return (
            f"{self.ts:%Y/%m/%d %H:%M},{self.src[0]},{self.src[1]},{self.dst[0]},{self.dst[1]},"
            f"{a},{self.currency},{a},{self.currency},{self.fmt},{int(self.laundering)}"
        )


def _accounts(rng: random.Random, n: int, n_banks: int) -> list[tuple[str, str]]:
    banks = [f"{rng.randint(1, 99999):05d}" for _ in range(n_banks)]
    return [(rng.choice(banks), f"{rng.getrandbits(36):09X}") for _ in range(n)]


def _normal(rng, accounts, days, per_account) -> list[Txn]:
    out = []
    # each account has a few habitual counterparties -> realistic repeat behaviour
    habits = {a: rng.sample(accounts, k=3) for a in accounts}
    for a in accounts:
        for _ in range(rng.randint(max(1, per_account // 2), per_account * 2)):
            dst = rng.choice(habits[a]) if rng.random() < 0.8 else rng.choice(accounts)
            ts = START + timedelta(minutes=rng.randint(0, days * 1440 - 1))
            amt = round(rng.lognormvariate(6, 1.6), 2)
            out.append(Txn(ts, a, dst, amt, rng.choices(CURRENCIES, CURRENCY_W)[0],
                           rng.choices(FORMATS, FORMAT_W)[0], False))
    return out


def _pattern(rng, kind, accounts, days) -> tuple[str, list[Txn]]:
    """Build one laundering attempt of the given typology."""
    cur = rng.choice(CURRENCIES)
    fmt = rng.choice(["ACH", "Wire", "Cash", "Bitcoin"])
    t0 = START + timedelta(minutes=rng.randint(0, (days - 2) * 1440))
    amt = round(rng.uniform(2_000, 20_000), 2)
    k = rng.randint(4, 12)
    nodes = rng.sample(accounts, k + 2)

    def tx(i, s, d, a):
        return Txn(t0 + timedelta(minutes=37 * i + rng.randint(0, 30)), s, d,
                   round(a, 2), cur, fmt, True)

    hub, other, leaves = nodes[0], nodes[1], nodes[2:]
    if kind == "FAN-OUT":
        txns = [tx(i, hub, leaf, amt / k * rng.uniform(.9, 1.1)) for i, leaf in enumerate(leaves)]
        desc = f"Max {k}-degree Fan-Out"
    elif kind == "FAN-IN":
        txns = [tx(i, leaf, hub, amt / k * rng.uniform(.9, 1.1)) for i, leaf in enumerate(leaves)]
        desc = f"Max {k}-degree Fan-In"
    elif kind == "CYCLE":
        ring = [hub, *leaves]
        txns = [tx(i, ring[i], ring[(i + 1) % len(ring)], amt * (0.97 ** i))
                for i in range(len(ring))]
        desc = f"Max {len(ring)} hops"
    elif kind == "SCATTER-GATHER":
        txns = [tx(i, hub, m, amt / k) for i, m in enumerate(leaves)]
        txns += [tx(k + i, m, other, amt / k * 0.95) for i, m in enumerate(leaves)]
        desc = f"Max {k}-degree Fan-Out"
    elif kind == "GATHER-SCATTER":
        txns = [tx(i, m, hub, amt / k) for i, m in enumerate(leaves[: k // 2])]
        txns += [tx(k + i, hub, m, amt / k * 0.95) for i, m in enumerate(leaves[k // 2:])]
        desc = f"Max {k // 2}-degree Fan-In"
    else:  # RANDOM walk of hops
        path = [hub, *leaves[:5]]
        txns = [tx(i, path[i], path[i + 1], amt * (0.98 ** i)) for i in range(len(path) - 1)]
        desc = f"Max {len(path) - 1} hops"
    return desc, txns


def generate(out: Path, n_accounts=3000, days=10, per_account=8, n_patterns=120, seed=7):
    rng = random.Random(seed)
    accounts = _accounts(rng, n_accounts, n_banks=30)
    txns = _normal(rng, accounts, days, per_account)
    kinds = ["FAN-OUT", "FAN-IN", "CYCLE", "SCATTER-GATHER", "GATHER-SCATTER", "RANDOM"]
    # a small pool of "mule" accounts gets reused across attempts, like real networks
    mules = rng.sample(accounts, max(50, n_accounts // 20))
    blocks = []
    for i in range(n_patterns):
        kind = kinds[i % len(kinds)]
        desc, p = _pattern(rng, kind, mules + rng.sample(accounts, 20), days)
        txns += p
        blocks.append((kind, desc, p))
    txns.sort(key=lambda t: t.ts)

    out.mkdir(parents=True, exist_ok=True)
    trans_path, pat_path = out / "SAMPLE_Trans.csv", out / "SAMPLE_Patterns.txt"
    trans_path.write_text(HEADER + "\n" + "\n".join(t.line() for t in txns) + "\n")
    lines = []
    for kind, desc, p in blocks:
        lines.append(f"BEGIN LAUNDERING ATTEMPT - {kind}:  {desc}")
        lines += [t.line() for t in p]
        lines.append(f"END LAUNDERING ATTEMPT - {kind}")
        lines.append("")
    pat_path.write_text("\n".join(lines))
    return trans_path, pat_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/sample"))
    ap.add_argument("--accounts", type=int, default=3000)
    ap.add_argument("--days", type=int, default=10)
    ap.add_argument("--patterns", type=int, default=120)
    args = ap.parse_args()
    t, p = generate(args.out, args.accounts, args.days, n_patterns=args.patterns)
    print(f"Wrote {t} and {p} (SYNTHETIC test sample, not for reporting results)")


if __name__ == "__main__":
    main()
