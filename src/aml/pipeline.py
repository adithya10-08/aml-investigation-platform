"""Run the whole pipeline end to end.

    python -m aml.pipeline                 # real data in data/raw (HI-Small by default)
    python -m aml.pipeline --sample        # tiny synthetic sample, for a smoke test

Steps: create schema -> load data -> build features -> train & compare models ->
score + SHAP alerts -> index knowledge base -> evaluate retrieval.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


def step(name: str, module: str, *args: str) -> None:
    print(f"\n=== {name} ===", flush=True)
    t = time.time()
    subprocess.run([sys.executable, "-m", module, *args], check=True)
    print(f"--- {name} finished in {time.time() - t:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true", help="generate and use a synthetic sample")
    ap.add_argument("--tune", default="6", help="XGBoost tuning iterations")
    ap.add_argument("--from-step", default="init",
                    choices=["init", "load", "features", "train", "score", "ingest", "eval"])
    args = ap.parse_args()

    if args.sample:
        os.environ["AML_DATASET"] = "SAMPLE"
        os.environ["AML_RAW_DIR"] = "data/sample"
        if not Path("data/sample/SAMPLE_Trans.csv").exists():
            step("generate synthetic sample", "aml.data.synth", "--out", "data/sample")

    steps = [
        ("init", "create database schema", "aml.db.init", []),
        ("load", "load transactions into Postgres", "aml.data.load", []),
        ("features", "build features", "aml.features.run", []),
        ("train", "train and compare models", "aml.models.train", ["--tune", args.tune]),
        ("score", "score transactions and write alerts", "aml.models.score", []),
        ("ingest", "index knowledge base", "aml.rag.ingest", []),
        ("eval", "evaluate retrieval", "aml.rag.evaluate", []),
    ]
    names = [s[0] for s in steps]
    for _key, name, module, extra in steps[names.index(args.from_step):]:
        step(name, module, *extra)
    print("\nDone. Start the API (uvicorn api.main:app) and UI (streamlit run ui/app.py).")


if __name__ == "__main__":
    main()
