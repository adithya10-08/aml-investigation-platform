# Alert investigation procedure

## What a risk score means
A risk score is the output of a machine-learning model trained on historical labelled data. It estimates how similar a transaction is to past laundering examples. **A high score is a reason to review, not evidence that laundering occurred.** Models make false positives (legitimate activity flagged) and false negatives (laundering missed). Reason codes (SHAP values) show which features pushed the score up; they explain the model, not the customer's intent.

## Steps for reviewing an alert
1. Read the alerted transaction record: amount, currency, payment format, banks, time.
2. Read the reason codes and check each against the raw records.
3. Review the sender's and receiver's recent activity: volume, counterparties, timing.
4. Look at the local transaction network for fan-in, fan-out, cycles or pass-through.
5. Look for similar past cases.
6. Consider legitimate explanations.
7. Record a conclusion: close with no action, escalate, or recommend filing a suspicious activity report. Only a human investigator makes this decision.

## Writing conclusions
- Separate facts (transaction records) from model output (scores, reason codes) and from interpretation.
- Use wording such as "consistent with", "indicative of" or "warrants further review". Avoid "proven" or "guilty".
- Cite the records you relied on.

## Data in this system
All transactions come from the IBM AMLworld synthetic dataset. No real customers are involved. Case notes marked SYNTHETIC were generated from templates for demonstration.
