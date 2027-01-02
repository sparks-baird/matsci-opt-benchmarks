"""Surrogate MAE against real training runs that were not used to fit it (supplementary S-1.4).

``data/processed/crabnet_v2_dummy/results_v2.csv`` holds 100 hyperparameter sets drawn
under the sum constraint (block ``simplex``) and 100 drawn from the full ranges (block
``sobol``), each trained twice. The A100 runs of each set are averaged and compared with
the surrogate at noise rank 0.5.

Usage, from the repository root:
    CRABNET_SURROGATE=surrogate_models_hgbr_mono.pkl python surrogate_vs_real_runs.py
"""
import os

import joblib
import pandas as pd
from scipy.stats import spearmanr

m = joblib.load(os.environ["CRABNET_SURROGATE"])["mae"]
d = pd.read_csv("data/processed/crabnet_v2_dummy/results_v2.csv")
d = d[d.gpu == "NVIDIA A100-SXM4-80GB"]
d["use_RobustL1"] = (d.criterion == "RobustL1").astype(int)
d["bias"] = d.bias.astype(int)
for e in ("magpie", "mat2vec", "onehot"):
    d["elem_prop_" + e] = (d.elem_prop == e).astype(int)
d["mae_rank"] = 0.5
d["pred"] = m.predict(d[list(m.feature_names_in_)])
s = d.groupby(["block", "set_id"])[["mae", "pred"]].mean()
s["err"] = s.pred - s.mae
out = s.groupby("block").apply(
    lambda g: pd.Series(
        {
            "sets": len(g),
            "mean_abs_error": g.err.abs().mean(),
            "bias": g.err.mean(),
            "spearman": spearmanr(g.mae, g.pred)[0],
            "real_min": g.mae.min(),
            "real_median": g.mae.median(),
        }
    )
)
print(out.round(3).to_string())
