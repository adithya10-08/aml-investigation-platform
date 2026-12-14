# Scatter-gather typology

**Pattern:** a source account fans out to several intermediary accounts, which then each forward funds to the same destination account. Combines fan-out followed by fan-in.

**Why launderers use it:** the intermediaries (often money mules) break the direct link between source and destination; each intermediary only sees a small part of the flow.

**Red flags:**
- Intermediaries receive and forward similar amounts within a short time (high flow-through).
- Several otherwise unrelated accounts pay the same beneficiary shortly after receiving from the same sender.

**Relevant features:** `src_g_flow_through`, `dst_g_flow_through`, `src_in_1d_vs_amount`, fan-in and fan-out features.
