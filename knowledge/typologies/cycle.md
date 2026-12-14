# Cycle (round-tripping) typology

**Pattern:** funds travel through a chain of accounts and return to the originating account, e.g. A -> B -> C -> A, often with small amounts deducted at each hop.

**Why launderers use it:** round-tripping creates a paper trail of apparently independent transactions, can disguise the origin of funds as business income or loans, and can inflate turnover.

**Red flags:**
- The account belongs to a strongly connected group of accounts (money can flow from it back to itself).
- Amounts decrease slightly at each hop (fees taken by intermediaries).
- Hops happen within hours of each other.

**Relevant features:** `src_g_in_cycle`, `dst_g_in_cycle`, `src_g_scc_size`. The investigation tools also search for short directed cycles around an account.
