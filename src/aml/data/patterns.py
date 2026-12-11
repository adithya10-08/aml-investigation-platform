"""Parse <dataset>_Patterns.txt, the ground-truth laundering typologies.

File format (one block per laundering attempt):

    BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 16-degree Fan-Out
    2022/09/01 00:06,021174,800737690,012,80011F990,2848.96,Euro,2848.96,Euro,ACH,1
    ...
    END LAUNDERING ATTEMPT - FAN-OUT

Transaction lines have the same 11 columns as the transactions CSV.
"""

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

BEGIN_RE = re.compile(r"^BEGIN LAUNDERING ATTEMPT - ([A-Z\- ]+?)(?::\s*(.*))?$")


@dataclass
class PatternTxn:
    ts: datetime
    from_account: str
    to_account: str
    amount_paid: float


@dataclass
class LaunderingPattern:
    pattern_id: int
    pattern_type: str
    description: str
    transactions: list[PatternTxn] = field(default_factory=list)


def parse_patterns(path: Path) -> list[LaunderingPattern]:
    patterns: list[LaunderingPattern] = []
    current: LaunderingPattern | None = None
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        if m := BEGIN_RE.match(line):
            ptype = m.group(1).strip()
            current = LaunderingPattern(len(patterns), ptype, (m.group(2) or ptype).strip())
            continue
        if line.startswith("END LAUNDERING ATTEMPT"):
            if current is not None:
                patterns.append(current)
            current = None
            continue
        if current is None:
            continue
        cols = line.split(",")
        current.transactions.append(
            PatternTxn(
                ts=datetime.strptime(cols[0], "%Y/%m/%d %H:%M"),
                from_account=f"{cols[1]}_{cols[2]}",
                to_account=f"{cols[3]}_{cols[4]}",
                amount_paid=float(cols[7]),
            )
        )
    return patterns
