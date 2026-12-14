# Fan-in (aggregation) typology

**Pattern:** many accounts send funds to a single account within a short period.

**Why launderers use it:** proceeds collected through many small deposits or mule accounts are consolidated into one account before being moved on or withdrawn.

**Red flags:**
- Receiver has many distinct senders that rarely transacted with it before.
- Incoming amounts are similar in size or just below round thresholds.
- Consolidated funds leave the account soon afterwards (see gather-scatter).

**Legitimate explanations to rule out:** merchant accounts, charities, collection agencies, rent collection.

**Relevant features:** `dst_distinct_src_before`, `dst_in_cnt_1d`, `dst_g_in_degree`, `dst_g_fan_ratio` (low value means many incoming relative to outgoing counterparties).
