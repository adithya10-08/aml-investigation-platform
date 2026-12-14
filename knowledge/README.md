# Knowledge base

Text documents the investigation assistant retrieves from. Every chunk is tagged with a source type:

| Folder / file | Source type | What it is |
|---|---|---|
| `typologies/` | `DOCUMENT` | Explanations of laundering typologies, written for this project from public AML guidance (FATF, FinCEN, Egmont Group publications). Educational, not legal advice. |
| `procedures.md` | `DOCUMENT` | How alerts should be investigated and what a risk score does and doesn't mean. |
| model card (generated) | `DOCUMENT` | Built from `artifacts/metrics.json` at ingest time, so the assistant can quote real model performance. |
| case notes (generated) | `SYNTHETIC` | Template-generated notes for historical (training-period) laundering attempts. Clearly fake; they simulate an institution's past case files. |
