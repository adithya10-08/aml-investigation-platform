# Gather-scatter typology

**Pattern:** many accounts send funds to one hub account (fan-in), and the hub then distributes funds to many other accounts (fan-out).

**Why launderers use it:** the hub acts as a collection-and-redistribution point, mixing funds from different sources so individual flows cannot be traced end to end.

**Red flags:**
- An account with both a high number of distinct senders and a high number of distinct receivers in a short window.
- Outgoing total close to incoming total (flow-through near 1).

**Relevant features:** `src_g_in_degree` together with `src_g_out_degree`, `src_g_flow_through`, `src_in_1d_vs_amount`.
