# Fan-out (dispersal) typology

**Pattern:** one account sends funds to many different accounts within a short period, often in similar or slightly varied amounts.

**Why launderers use it:** splitting a large sum into many smaller transfers (sometimes called *smurfing* or *structuring* when amounts are kept below reporting thresholds) makes each individual payment look ordinary and spreads the money across accounts that are harder to link.

**Red flags:**
- Sudden increase in the number of distinct recipients compared with the account's history.
- Many first-time counterparties in a single day.
- Amounts that add up to a recent large incoming deposit (pass-through).
- Recipients that themselves forward the money quickly.

**Legitimate explanations to rule out:** payroll, supplier payments, refunds, marketplace payouts. Check whether the account's past behaviour and business type explain the pattern.

**Relevant features in this system:** `src_distinct_dst_before`, `src_out_cnt_1d`, `src_g_out_degree`, `src_g_fan_ratio`, `is_new_counterparty`, `src_in_1d_vs_amount`.
