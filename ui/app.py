"""Streamlit investigation dashboard.  Run:  streamlit run ui/app.py"""

import os

import altair as alt
import httpx
import pandas as pd
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
SERIES = "#257de0"  # one series -> one hue
RISK_RAMP = ["#84b9f3", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"]  # sequential, light->dark
TAG_HELP = {
    "RECORD": "dataset transaction records (facts)",
    "PREDICTION": "model output (estimate, can be wrong)",
    "ANALYSIS": "computed from records",
    "DOCUMENT": "reference guidance / model card",
    "SYNTHETIC": "generated example case note (not real)",
}

st.set_page_config(page_title="AML Investigation Workbench", layout="wide")


def api(method: str, path: str, **kw):
    try:
        r = httpx.request(method, f"{API}{path}", timeout=180, **kw)
    except httpx.HTTPError:
        st.error(f"Cannot reach the API at {API}. Start it with `uvicorn api.main:app`.")
        st.stop()
    if r.status_code >= 400:
        return None, r.json().get("detail", r.text) if r.headers.get(
            "content-type", "").startswith("application/json") else r.text
    return (r.json() if r.headers.get("content-type", "").startswith("application/json")
            else r.text), None


def bar(df: pd.DataFrame, x: str, y: str, x_title: str, y_title: str, horizontal=False):
    enc_x = alt.X(x, title=x_title)
    enc_y = alt.Y(y, title=y_title, sort="-x" if horizontal else None,
                  axis=alt.Axis(labelLimit=380 if horizontal else 200))
    chart = (alt.Chart(df).mark_bar(color=SERIES, cornerRadiusEnd=4)
             .encode(x=enc_x, y=enc_y, tooltip=list(df.columns))
             .properties(height=max(180, 28 * len(df)) if horizontal else 240))
    st.altair_chart(chart.configure_axis(grid=False, labelColor="#666666",
                                         titleColor="#666666"), width="stretch")


def risk_color(score):
    if score is None:
        return "#9c9c9c"
    return RISK_RAMP[min(len(RISK_RAMP) - 1, int(score * len(RISK_RAMP)))]


def network_html(net: dict, subject: str) -> str:
    from pyvis.network import Network

    g = Network(height="520px", width="100%", directed=True, bgcolor="#ffffff",
                font_color="#191919")
    g.barnes_hut(spring_length=120)
    nodes = {e["src"] for e in net["edges"]} | {e["dst"] for e in net["edges"]}
    for n in nodes:
        g.add_node(n, label=n, title=n, shape="dot",
                   color="#0e3d7e" if n == subject else "#6aabf1",
                   size=28 if n == subject else 14, font={"size": 12})
    for e in net["edges"]:
        risk = e["max_risk"]
        g.add_edge(e["src"], e["dst"], value=max(1, e["n"]), color=risk_color(risk),
                   arrows="to",
                   title=(f"{e['n']} txns, {e['amount']:,.2f} total, "
                          f"max risk {risk if risk is not None else 'not scored'}"))
    return g.generate_html()


def show_evidence(evidence: list[dict], cited: list[str]):
    for e in evidence:
        mark = "cited" if e["id"] in cited else "not cited"
        with st.expander(f"[{e['id']}] {e['source_type']} | {e['title']} ({mark})"):
            st.caption(f"{TAG_HELP[e['source_type']]} | source: `{e['source_ref']}`")
            st.text(e["content"])


# ------------------------------------------------------------------ pages

def page_overview():
    s, err = api("GET", "/stats")
    if err:
        st.error(err)
        return
    c = st.columns(3)
    c[0].metric("Transactions", f"{s['transactions']:,}")
    c[1].metric("Alerts", f"{s['alerts']:,}")
    c[2].metric("Open cases", f"{s['open_cases']:,}")
    st.caption(f"Data period {str(s['first_ts'])[:10]} to {str(s['last_ts'])[:10]}. "
               "All data is synthetic (IBM AMLworld).")

    if m := s["model"]:
        st.subheader("Model performance on the held-out test period")
        rows = []
        b = m["alert_budget"]
        for name, r in m["results"].items():
            t = r["test"]
            rows.append({"model": name + (" (deployed)" if name == m["chosen_model"] else ""),
                         "PR-AUC": t["pr_auc"], "ROC-AUC": t["roc_auc"],
                         "precision": t["precision"], "recall": t["recall"], "F1": t["f1"],
                         f"precision @ top {b:.1%}": t[f"precision_at_{b:g}"],
                         f"recall @ top {b:.1%}": t[f"recall_at_{b:g}"]})
        st.dataframe(pd.DataFrame(rows).round(4), hide_index=True, width="stretch")
        st.caption(f"Base rate in test: {m['results'][m['chosen_model']]['test']['base_rate']:.4%}."
                   " A random model's PR-AUC equals the base rate.")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Alerts per day")
        if s["alerts_by_day"]:
            df = pd.DataFrame(s["alerts_by_day"])
            df["day"] = pd.to_datetime(df["day"]).dt.strftime("%Y-%m-%d")
            bar(df, "day:O", "n:Q", "Day", "Alerts")
    with col2:
        st.subheader("Alerts by payment format")
        if s["alerts_by_format"]:
            bar(pd.DataFrame(s["alerts_by_format"]), "n:Q", "payment_format:N", "Alerts",
                "Payment format", horizontal=True)


def page_alerts():
    st.subheader("Alert queue")
    c = st.columns(3)
    min_score = c[0].slider("Minimum risk score", 0.0, 1.0, 0.5, 0.05)
    unassigned = c[1].checkbox("Only alerts not in a case", value=True)
    limit = c[2].number_input("Show", 10, 500, 100, 10)
    alerts, err = api("GET", "/alerts", params={"min_score": min_score, "limit": limit,
                                                "unassigned": unassigned})
    if err or not alerts:
        st.info(err or "No alerts match.")
        return
    df = pd.DataFrame(alerts)
    st.dataframe(df[["alert_id", "risk_score", "ts", "from_account", "to_account", "amount_paid",
                     "payment_currency", "payment_format"]].round({"risk_score": 4}),
                 hide_index=True, width="stretch")

    alert_id = st.selectbox("Open alert", df["alert_id"].tolist())
    a = next(x for x in alerts if x["alert_id"] == alert_id)
    st.markdown(f"**Alert {alert_id}**: transaction {a['txn_id']} at {a['ts']}, "
                f"`{a['from_account']}` paid {a['amount_paid']:,.2f} {a['payment_currency']} to "
                f"`{a['to_account']}` via {a['payment_format']}. "
                f"Risk score **{a['risk_score']:.3f}** (model `{a['model_version']}`).")
    st.caption("The score is a model estimate that warrants review, not a finding.")
    if a["reasons"]:
        st.markdown("**Why the model flagged it** (SHAP contribution to the score)")
        rdf = pd.DataFrame(a["reasons"])[["description", "value", "contribution"]]
        bar(rdf, "contribution:Q", "description:N", "Contribution to risk (log-odds)", "",
            horizontal=True)
    c1, c2 = st.columns(2)
    if c1.button("Investigate sender account"):
        st.session_state.account = a["from_account"]
        st.session_state.page = "Account investigation"
        st.rerun()
    with c2.popover("Open a case"):
        title = st.text_input("Case title", f"Review of alert {alert_id}")
        if st.button("Create case"):
            case, err = api("POST", "/cases", json={"title": title,
                                                     "account_id": a["from_account"],
                                                     "alert_ids": [alert_id]})
            st.success(f"Case {case['case_id']} created.") if case else st.error(err)


def page_account():
    st.subheader("Account investigation")
    acct = st.text_input("Account id (<bank>_<account>)", st.session_state.get("account", ""))
    if not acct:
        return
    st.session_state.account = acct
    info, err = api("GET", f"/accounts/{acct}")
    if err:
        st.warning(err)
        return
    c = st.columns(3)
    c[0].metric("Highest risk score", "n/a" if info["max_risk"] is None
                else f"{info['max_risk']:.3f}")
    c[1].metric("Mean risk score", "n/a" if info["mean_risk"] is None
                else f"{info['mean_risk']:.3f}")
    c[2].metric("Scored transactions", info["n_scored"])
    st.markdown(f"**Records:** {info['summary']}")
    if info["risk_summary"]:
        st.markdown(f"**Model:** {info['risk_summary']}")

    st.markdown("**Transaction network.** Edge colour = highest risk score on that link "
                "(darker blue = higher, grey = not scored); edge width = number of transactions.")
    c1, c2 = st.columns(2)
    hops = c1.radio("Hops", [1, 2], horizontal=True)
    max_edges = c2.slider("Max links", 20, 300, 80, 20)
    net, err = api("GET", f"/accounts/{acct}/network",
                   params={"hops": hops, "max_edges": max_edges})
    if net:
        st.iframe(network_html(net, acct), height=540)
        an = net["analysis"]
        st.markdown(f"Pays **{an['out_degree']}** accounts, receives from **{an['in_degree']}**; "
                    f"pass-through ratio **{an['pass_through_ratio']}**.")
        if an["cycles"]:
            st.markdown("**Payment cycles through this account:**")
            for cyc in an["cycles"]:
                st.code(" -> ".join(cyc))

    txns, _ = api("GET", f"/accounts/{acct}/transactions", params={"limit": 100})
    if txns:
        st.markdown("**Recent transactions (dataset records)**")
        st.dataframe(pd.DataFrame(txns), hide_index=True, width="stretch")

    with st.expander("Ground truth (evaluation only: not visible to the assistant)"):
        gt, _ = api("GET", f"/accounts/{acct}/ground-truth")
        if gt:
            st.write(f"{gt['labelled_laundering_txns']} of {gt['total_txns']} transactions are "
                     "labelled laundering in the synthetic dataset.")
            if gt["patterns"]:
                st.dataframe(pd.DataFrame(gt["patterns"]), hide_index=True)

    if st.button("Ask the assistant about this account"):
        st.session_state.page = "Assistant"
        st.rerun()


def page_assistant():
    st.subheader("Investigation assistant")
    st.caption("Answers use only retrieved evidence and cite it as [E#]. Evidence types: "
               + "; ".join(f"**{k}** = {v}" for k, v in TAG_HELP.items()))
    c = st.columns(2)
    acct = c[0].text_input("Account in scope (optional)", st.session_state.get("account", ""))
    alert = c[1].text_input("Alert id in scope (optional)", "")
    st.session_state.setdefault("chat", [])
    for turn in st.session_state.chat:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            if turn.get("result"):
                r = turn["result"]
                for w in r["warnings"]:
                    st.warning(w)
                show_evidence(r["evidence"], r["citations"])

    examples = ["Why was this transaction flagged?",
                "What suspicious activity is associated with this account?",
                "Are there recurring suspicious transaction patterns?",
                "Summarise the available evidence for this investigation."]
    st.caption("Try: " + " | ".join(examples))
    if q := st.chat_input("Ask about an account, alert or transaction"):
        st.session_state.chat.append({"role": "user", "content": q})
        body = {"question": q, "account_id": acct or None,
                "alert_id": int(alert) if alert.strip().isdigit() else None}
        with st.spinner("Gathering evidence and asking the local model..."):
            r, err = api("POST", "/assistant", json=body)
        st.session_state.chat.append({"role": "assistant", "content": r["answer"] if r else err,
                                      "result": r})
        st.rerun()
    if st.session_state.chat and st.button("Clear conversation"):
        st.session_state.chat = []
        st.rerun()


def page_cases():
    st.subheader("Cases")
    with st.expander("New case"):
        title = st.text_input("Title")
        acct = st.text_input("Subject account", st.session_state.get("account", ""))
        ids = st.text_input("Alert ids (comma separated)")
        if st.button("Create"):
            alert_ids = [int(x) for x in ids.split(",") if x.strip().isdigit()]
            case, err = api("POST", "/cases", json={"title": title, "account_id": acct or None,
                                                     "alert_ids": alert_ids})
            st.success(f"Case {case['case_id']} created.") if case else st.error(err)
    cases, _ = api("GET", "/cases")
    if not cases:
        st.info("No cases yet. Open one from the alert queue.")
        return
    st.dataframe(pd.DataFrame(cases)[["case_id", "title", "account_id", "status", "n_alerts",
                                      "updated_at"]], hide_index=True, width="stretch")
    case_id = st.selectbox("Open case", [c["case_id"] for c in cases])
    case, _ = api("GET", f"/cases/{case_id}")
    statuses = ["open", "under_review", "escalated", "closed_no_action", "closed_reported"]
    status = st.selectbox("Status", statuses, index=statuses.index(case["status"]))
    notes = st.text_area("Investigator notes", case["notes"] or "")
    if st.button("Save"):
        api("PATCH", f"/cases/{case_id}", json={"status": status, "notes": notes})
        st.success("Saved.")
    if case["alerts"]:
        st.dataframe(pd.DataFrame(case["alerts"])[["alert_id", "risk_score", "ts", "from_account",
                                                   "to_account", "amount_paid"]],
                     hide_index=True)
    ai = st.checkbox("Include AI summary (needs Ollama)", value=True)
    if st.button("Generate report"):
        with st.spinner("Building report..."):
            report, err = api("GET", f"/cases/{case_id}/report", params={"ai_summary": ai})
        if report:
            st.download_button("Download report (.md)", report,
                               file_name=f"case_{case_id}_report.md")
            st.markdown(report)
        else:
            st.error(err)


PAGES = {"Overview": page_overview, "Alert queue": page_alerts,
         "Account investigation": page_account, "Assistant": page_assistant, "Cases": page_cases}

st.sidebar.title("AML Workbench")
st.session_state.setdefault("page", "Overview")
choice = st.sidebar.radio("Go to", list(PAGES), index=list(PAGES).index(st.session_state.page))
st.session_state.page = choice
st.sidebar.caption("Synthetic data only. Risk scores are not evidence of wrongdoing.")
PAGES[choice]()
