"""CLI entrypoint (bank-ops) with 8 subcommands."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from bank_regime_ai.config import LEDGER_FILENAME, METRICS_FILENAME, RESULTS_DIR, SERVING_MODEL_FILENAME
from bank_regime_ai.governance.ledger import AuditLedger
from bank_regime_ai.pipeline import run_pipeline


def main() -> None:
    p = argparse.ArgumentParser(prog="bank-ops")
    sub = p.add_subparsers(dest="cmd", required=True)
    for c in ("run", "verify-saved", "summary", "leakage", "shift-2010", "equity", "economics"):
        sub.add_parser(c)
    ps = sub.add_parser("score")
    ps.add_argument("json_path", type=Path)
    args = p.parse_args()
    root = Path.cwd()

    if args.cmd == "run":
        m = run_pipeline(root)
        ch = m["benchmark"]["models"][m["benchmark"]["champion_model"]]
        print(json.dumps({"status": "ok", "raw_rows": m["dataset"]["raw_rows"], "champion": m["benchmark"]["champion_model"], "roc": ch["roc_auc"], "pr": ch["pr_auc"], "ledger_rows": m["ledger"]["rows"]}, indent=2))
        return

    m = json.loads((root / RESULTS_DIR / METRICS_FILENAME).read_text(encoding="utf-8"))
    if args.cmd == "verify-saved":
        led = AuditLedger(root / RESULTS_DIR / LEDGER_FILENAME).verify()
        assert m["dataset"]["synthetic_rows"] == 0 and m["dataset"]["raw_rows"] == 41188
        assert all(a["passed"] for a in m["sql_assertions"]) and led["valid"] and led["rows"] >= 60
        for ch in m["charts"]:
            assert (root / "assets" / ch).exists()
        assert (root / "docs" / "index.html").exists()
        print(json.dumps({"verified": True, "ledger": led}, indent=2))
    elif args.cmd == "summary":
        print(json.dumps(m["benchmark"]["models"][m["benchmark"]["champion_model"]], indent=2))
    elif args.cmd == "leakage":
        print(json.dumps({"gap": m["benchmark"]["leakage_gap"], "random_mirage": m["benchmark"]["models"]["random_split_leaked_duration_gbt"], "chrono_with_macro_irls": m["benchmark"]["models"]["chrono_with_macro_irls"]}, indent=2))
    elif args.cmd == "shift-2010":
        print(json.dumps(m["benchmark"]["regime_shift_2010"], indent=2))
    elif args.cmd == "equity":
        print(json.dumps(m["equity"], indent=2))
    elif args.cmd == "economics":
        print(json.dumps(m["economics"], indent=2))
    elif args.cmd == "score":
        art = json.loads((root / RESULTS_DIR / SERVING_MODEL_FILENAME).read_text(encoding="utf-8"))
        feats = json.loads(args.json_path.read_text(encoding="utf-8"))["features"]
        x = np.asarray([float(feats.get(n, art["train_medians"][i])) for i, n in enumerate(art["feature_names"])])
        z = np.clip((np.sign(x) * np.log1p(np.abs(x)) - np.asarray(art["scaler"]["median"])) / np.asarray(art["scaler"]["scale"]), -float(art["scaler"]["clip"]), float(art["scaler"]["clip"]))
        rl = float(art["irls"]["intercept"] + z @ np.asarray(art["irls"]["coef"]))
        print(json.dumps({"subscription_prob": round(1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, rl)))), 4)}, indent=2))


if __name__ == "__main__":
    main()
