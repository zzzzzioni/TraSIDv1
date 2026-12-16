"""Pick the trigger-guidance weight w of each trained run on the VALIDATION set and report its test metrics.

Rule (the one used for every reported number): among the rows of <run>/guidance.json with lam = 0 (no hand-set count
prior) that are either the trained score ('model', i.e. w = 0) or trigger CFG ('trigcfg_w<w>',
w in {-0.5, 0.25, 0.5, 0.75, 1, 2}), take the row with the highest val Recall@10, ties broken by val NDCG@10.
Test metrics are only printed; they never enter the choice.

usage: python scripts/select_w.py runs/toys_s7 [runs/toys_s8 runs/toys_s9 ...]
       (several runs -> also mean +- sample std over them; "w/o guidance" = the w = 0 row)
"""
import json
import statistics as st
import sys

MET = ("recall@5", "ndcg@5", "recall@10", "ndcg@10")


def load_rows(run_dir):
    g = json.load(open(f"{run_dir}/guidance.json"))
    rows = [r for r in g["rows"] if r["lam"] == 0.0 and (r["dec"] == "model" or r["dec"].startswith("trigcfg_w"))]
    return rows, g["ckpt_step"]


def pick(rows):
    return max(rows, key=lambda r: (round(r["val_recall@10"], 6), round(r["val_ndcg@10"], 6)))


def w_of(dec):
    return 0.0 if dec == "model" else float(dec.split("_w")[1])


def main(runs):
    sel, w0 = [], []
    for run in runs:
        rows, step = load_rows(run)
        s = pick(rows)
        z = next(r for r in rows if r["dec"] == "model")
        sel.append(s); w0.append(z)
        print(f"{run}: best step {step}, selected w = {w_of(s['dec']):g} (val R@10 {s['val_recall@10']:.4f} N@10 {s['val_ndcg@10']:.4f})")
        print("   test (selected w) " + "  ".join(f"{m} {s['test_' + m]:.4f}" for m in MET))
        print("   test (w = 0)      " + "  ".join(f"{m} {z['test_' + m]:.4f}" for m in MET))
    if len(runs) > 1:
        for name, rs in (("selected w", sel), ("w = 0 (w/o guidance)", w0)):
            print(f"mean +- std over {len(runs)} runs, {name}: " + "  ".join(
                f"{m} {st.mean(r['test_' + m] for r in rs):.4f} +- {st.stdev(r['test_' + m] for r in rs):.4f}" for m in MET))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
