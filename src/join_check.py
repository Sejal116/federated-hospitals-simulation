"""A quick check a hospital can run before joining a shared model.

The question: will my hospital probably do worse in a shared model than on its
own? This looks at how different my patients are from everyone else's, using
only simple summaries, and does not train anything.

Three numbers are reported for one hospital compared with the others:

  size              number of patients at this hospital
  prevalence_gap    difference in how common the outcome is, in percentage
                    points (this hospital minus all the others combined)
  feature_shift     average difference in the measurements, in units of the
                    spread of each measurement across all patients

The advice is a rule of thumb. The cut-offs below were chosen from the
experiment in src/run_join_check.py on synthetic hospitals, so they are not
proven for real hospitals.
"""
import numpy as np

PREVALENCE_CUTOFF = 15.0   # percentage points (chosen on even seeds, see run_join_check.py)
SHIFT_CUTOFF = 1.0         # standard-deviation units


def join_check(table, hospital, hospital_col, label_col, feature_cols,
               prevalence_cutoff=None, shift_cutoff=None):
    """Return a dict of the three numbers plus a plain-language advice string."""
    pc = PREVALENCE_CUTOFF if prevalence_cutoff is None else prevalence_cutoff
    sc = SHIFT_CUTOFF if shift_cutoff is None else shift_cutoff

    mine = table[table[hospital_col] == hospital]
    others = table[table[hospital_col] != hospital]
    if len(mine) == 0 or len(others) == 0:
        raise ValueError("Need this hospital and at least one other hospital.")

    prevalence_gap = 100 * (mine[label_col].mean() - others[label_col].mean())

    shifts = []
    for col in feature_cols:
        spread = table[col].std()
        if not spread or np.isnan(spread):
            continue
        shifts.append(abs(mine[col].mean() - others[col].mean()) / spread)
    feature_shift = float(np.nanmean(shifts)) if shifts else 0.0

    different = abs(prevalence_gap) >= pc or feature_shift >= sc
    if different:
        advice = ("Your patients look quite different from the others. Test "
                  "before joining, and consider the shared model with a local "
                  "bias fix.")
    else:
        advice = "Your patients look similar to the others. Joining looks low risk."
    return {"hospital": hospital, "size": int(len(mine)),
            "prevalence_gap": float(prevalence_gap),
            "feature_shift": feature_shift, "looks_different": bool(different),
            "advice": advice}
