"""Run a reproducible APS alert benchmark using operational Scania truck data."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

URL = "https://archive.ics.uci.edu/static/public/421/aps%2Bfailure%2Bat%2Bscania%2Btrucks.zip"
SEED, FP_COST, FN_COST = 42, 10, 500
ROOT = Path(__file__).resolve().parent


def load_data(archive):
    """Find the CSV header rather than relying on a fixed number of license lines."""
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        partial = archive.with_suffix(".part")
        urlretrieve(URL, partial)
        partial.replace(archive)
    frames = []
    with ZipFile(archive) as z:
        for split in ("training", "test"):
            member, = [n for n in z.namelist() if Path(n).name == f"aps_failure_{split}_set.csv"]
            with z.open(member) as f:
                for count, line in enumerate(f):
                    if line.startswith(b"class,"):
                        break
                else:
                    raise ValueError(f"No CSV header in {member}")
            with z.open(member) as f:
                df = pd.read_csv(f, skiprows=count, na_values=["na"])
            if set(df["class"]) != {"neg", "pos"}:
                raise ValueError(f"Unexpected labels in {member}")
            frames.append(df)
    if [len(f) for f in frames] != [60000, 16000]:
        raise ValueError("Unexpected official split sizes")
    if list(frames[0].columns) != list(frames[1].columns):
        raise ValueError("Train/test schema mismatch")
    return frames


def operating_curve(y, scores):
    """All achievable validation decisions; tied scores always move together."""
    y = np.array(y, dtype=int)
    p = np.array(scores, dtype=float)
    rank = np.argsort(-p, kind="stable")
    y, p = y[rank], p[rank]
    ends = np.r_[np.flatnonzero(p[:-1] != p[1:]), len(p)-1]
    alerts = np.r_[0, ends + 1]
    tp = np.r_[0, np.cumsum(y)[ends]]
    fp = alerts - tp
    fn = y.sum() - tp
    return pd.DataFrame({
        "threshold": np.r_[np.nextafter(1., 2.), p[ends]],
        "alerts": alerts, "detected": tp, "false_alerts": fp, "missed": fn,
        "challenge_cost": FP_COST * fp + FN_COST * fn,
    })


def choose_policy(curve, n):
    """Pick the lowest-cost threshold, preferring fewer alerts on a tie."""
    order = ["challenge_cost", "alerts"]
    return {
        "minimum_challenge_cost": curve.sort_values(order).iloc[0],
        "validation_budget_2pct": curve[curve.alerts <= n // 50].sort_values(order).iloc[0],
    }


def measure(y, scores, threshold):
    y = np.array(y, dtype=bool)
    p = np.array(scores) >= threshold
    tp, fp = int((y & p).sum()), int((~y & p).sum())
    fn, tn = int((y & ~p).sum()), int((~y & ~p).sum())
    return dict(threshold=float(threshold), rows=len(y), alerts=tp+fp,
                detected=tp, false_alerts=fp, missed=fn, true_negatives=tn,
                recall=tp/(tp+fn), precision=tp/(tp+fp) if tp+fp else None,
                alert_rate=(tp+fp)/len(y), challenge_cost=FP_COST*fp+FN_COST*fn)


def run(archive, out):
    train, test = load_data(archive)
    features = train.columns.drop("class")
    x, y = train[features], train["class"].eq("pos").astype(int)
    xt, yt = test[features], test["class"].eq("pos").astype(int)
    xf, xv, yf, yv = train_test_split(x, y, test_size=.2, stratify=y, random_state=SEED)
    models = {
        "Logistic regression": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(), LogisticRegression(max_iter=1200, random_state=SEED)),
        "Gradient boosting": HistGradientBoostingClassifier(
            max_iter=150, max_leaf_nodes=31, l2_regularization=1,
            early_stopping=False, random_state=SEED),
    }
    records = [{"model": "No alerts", "policy": "reference", "validation": None,
                "test": measure(yt, np.zeros(len(yt)), 1.), "test_average_precision": None}]
    fig, ax = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
    for name, model in models.items():
        model.fit(xf, yf)
        pval, ptest = model.predict_proba(xv)[:, 1], model.predict_proba(xt)[:, 1]
        curve = operating_curve(yv, pval)
        policies = choose_policy(curve, len(yv))
        ax.step(curve.false_alerts, curve.detected, where="post", label=name, alpha=.8)
        for rule, row in policies.items():
            threshold = float(row.threshold)
            records.append({"model": name, "policy": rule,
                            "validation": measure(yv, pval, threshold),
                            "test": measure(yt, ptest, threshold),
                            "test_average_precision": float(average_precision_score(yt, ptest))})
            ax.scatter(row.false_alerts, row.detected, marker="o" if rule.startswith("minimum") else "s", s=45)
    ax.set(xlabel="False alerts on validation records", ylabel="APS failures detected on validation records",
           title="More inspections can catch more APS failures")
    ax.text(.98, .04, "Circle: lowest benchmark cost. Square: 2% validation alert budget.",
            transform=ax.transAxes, ha="right", fontsize=8)
    ax.set_xlim(0, 750)
    ax.legend(loc="lower right", bbox_to_anchor=(1, .10))
    ax.grid(alpha=.18)
    out.mkdir(exist_ok=True, parents=True)
    fig.savefig(out/"validation_tradeoff.png", dpi=145)
    plt.close(fig)
    ah = pd.util.hash_pandas_object(x, index=False)
    th = pd.util.hash_pandas_object(xt, index=False)
    results = {
        "data_url": URL, "data_archive_sha256": sha256(archive.read_bytes()).hexdigest(),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                     "matplotlib": matplotlib.__version__},
        "seed": SEED, "feature_count": len(features),
        "counts": {part: {"rows": len(v), "positives": int(v.sum())}
                   for part, v in (("fit", yf), ("validation", yv), ("test", yt))},
        "potential_exact_feature_overlap_rows": int(th.isin(ah).sum()),
        "challenge_cost_weights": {"false_alert": FP_COST, "missed_failure": FN_COST},
        "policies": records,
    }
    (out/"metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    rows = [{"model": r["model"], "policy": r["policy"], **r["test"]} for r in records]
    pd.DataFrame(rows).to_csv(out/"test_summary.csv", index=False)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT/".cache/scania.zip")
    parser.add_argument("--out", type=Path, default=ROOT/"results")
    args = parser.parse_args()
    results = run(args.data, args.out)
    print(pd.read_csv(args.out/"test_summary.csv").to_string(index=False))
