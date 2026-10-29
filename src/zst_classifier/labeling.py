"""Rule-engine weak labelling of I/S/A-type granites (Stage 1 of the pipeline).

Where literature ground-truth labels are unavailable, this module proposes
provisional I/S/A labels from classical geochemical discriminants. Every rule
label carries a confidence weight so it can be down-weighted relative to
literature-classified 'gold' labels during training.

Discriminants used
-------------------
* A-type : high Zr+Nb+Ce+Y (>~350 ppm), high 10000*Ga/Al (>~2.6), high FeOt/MgO.
* S-type : strongly peraluminous (ASI > 1.1) and low Na2O.
* I-type : metaluminous to weakly peraluminous (ASI < 1.1), higher Na2O.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .indices import compute_indices
from .features import trace_ratios


A_TYPE_HFSE_SUM = 350.0  # ppm, Whalen et al. (1987)
A_TYPE_GA_AL = 2.6       # 10000*Ga/Al
ASI_SI_BOUNDARY = 1.1    # I/S boundary


def assign_rule_based_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame with ``label_rule`` (I/S/A) and ``label_weight`` in [0,1].

    The weight reflects how cleanly a sample satisfies its class rule; borderline
    (transitional) compositions receive lower weights so the classifier is not
    over-confident on ambiguous training rows.
    """
    idx = compute_indices(df)
    ratios = trace_ratios(df)

    asi = idx["ASI"]
    na2o = pd.to_numeric(df.get("Na2O", np.nan), errors="coerce")
    feot_mgo = idx["FeOt_MgO"]
    hfse = ratios["Zr_Nb_Ce_Y"]
    ga_al = ratios["Ga_Al_x1e4"]

    # A-type: satisfy at least two of the three canonical A-type signals.
    a_signals = (
        (hfse > A_TYPE_HFSE_SUM).astype(int)
        + (ga_al > A_TYPE_GA_AL).astype(int)
        + (feot_mgo > 5.0).astype(int)
    )
    is_a = a_signals >= 2

    # S-type: peraluminous and sodium-poor.
    is_s = (asi > ASI_SI_BOUNDARY) & (na2o < 3.2)

    # I-type: the metaluminous / weakly peraluminous remainder.
    label = np.full(len(df), "I", dtype=object)
    label[is_s.fillna(False).to_numpy()] = "S"
    label[is_a.fillna(False).to_numpy()] = "A"  # A takes precedence (HFSE-driven)

    # Confidence weights: distance from decision boundaries.
    w_a = (a_signals / 3.0).clip(0.0, 1.0)
    w_s = ((asi - ASI_SI_BOUNDARY) / 0.2).clip(0.0, 1.0)
    w_i = ((ASI_SI_BOUNDARY - asi) / 0.2).clip(0.0, 1.0)

    weight = pd.Series(0.5, index=df.index)
    weight[label == "A"] = w_a[label == "A"]
    weight[label == "S"] = w_s[label == "S"]
    weight[label == "I"] = w_i[label == "I"]
    weight = weight.clip(0.2, 1.0).fillna(0.3)

    return pd.DataFrame(
        {"label_rule": label, "label_weight": weight}, index=df.index
    )
