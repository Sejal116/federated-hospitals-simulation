"""Interactive app: would a hospital gain from sharing a model?

Run from the main folder:
    pip install -r requirements.txt -r requirements-app.txt
    streamlit run app/app.py

A research prototype built on public and synthetic data. It is not a
diagnostic tool and must not be used on patients.
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from join_check import join_check  # noqa: E402
from impact import describe, estimate_impact, load_size_results  # noqa: E402
from network_eval import evaluate_network, summarise  # noqa: E402
from synthetic import (HOSPITAL_COLUMN, LABEL_COLUMN,  # noqa: E402
                       make_synthetic_hospitals)

st.set_page_config(page_title="Should my hospital share a model?",
                   page_icon=None, layout="wide")

st.title("Should my hospital share a model?")
st.caption("Research prototype built on public and synthetic data. "
           "Not a diagnostic tool. Do not use it on patients.")

PAGE = st.sidebar.radio(
    "Pages",
    ["How it works", "Small hospitals: real results",
     "Try it with synthetic hospitals",
     "Check before you join", "Use your own data", "Estimate the impact"])

METHOD_LABELS = {"local": "Own model only", "federated": "Shared model",
                 "fed+bias": "Shared model with local fix",
                 "majority": "Always guess the common outcome"}


def show_results(results, usable, notes):
    for note in notes:
        st.warning(note)
    table = summarise(results)
    st.subheader("Result")
    st.caption("Wrong results per 100 patients, tested on each hospital's own "
               "held-out patients. Lower is better.")
    for _, row in table.iterrows():
        st.markdown(
            f"**{row['hospital']}: {row['verdict']}.** Own model "
            f"{row['local']:.1f}, shared model {row['federated']:.1f} "
            f"(worse than the own model in {row['share_worse']:.0%} of repeats, "
            f"better in {row['share_better']:.0%}). With the local fix: "
            f"{row['fed+bias']:.1f}.")
    chart = table.set_index("hospital")[list(METHOD_LABELS)].rename(
        columns=METHOD_LABELS)
    st.bar_chart(chart, stack=False)
    st.caption(
        "A hospital counts as clearly helped or hurt when the gap is at least "
        "1 wrong result per 100 patients and points the same way in at least "
        "70% of the repeats. This is a rule of thumb, not a statistical test, "
        "and the local fix is an exploratory idea that needs checking on more "
        "data.")
    with st.expander("Show the numbers"):
        st.dataframe(table.round(2), width="stretch")


if PAGE == "How it works":
    st.header("How it works")
    st.write(
        "Training one AI model normally means moving every hospital's patient "
        "records to one place, which raises privacy problems. In federated "
        "learning each hospital trains on its own patients and only sends the "
        "model's numbers (its weights) to a coordinator, which averages them "
        "and sends the result back. This repeats for 20 rounds.")
    st.write(
        "A shared model can help a hospital with few patients. But it can "
        "also hurt a hospital whose patients are quite different from the "
        "others, for example one where the disease is much more or less "
        "common. In this project's tests on four real hospitals, sharing did "
        "not clearly help any of them and made two of them worse.")
    st.write(
        "The picture changes for a small hospital. When a real hospital was "
        "given only 20 to 80 training patients, the shared model with a small "
        "local fix gave clearly fewer wrong results than training alone. The "
        "page \"Small hospitals: real results\" shows this hospital by "
        "hospital.")
    st.info(
        "This app answers one question: for your hospitals, does the shared "
        "model beat each hospital's own model? Test before you share.")
    st.write(
        "**Pages.** Try the synthetic hospitals first. Then, on your own "
        "computer, upload a table of your own hospitals' data. The last page "
        "turns the project's simulation into yearly numbers for a hospital of "
        "your size.")

elif PAGE == "Small hospitals: real results":
    st.header("Small hospitals: real results")
    st.write(
        "Each of four real hospitals (UCI heart disease data) took a turn as a "
        "\"small hospital\": its training patients were cut to 20, 40, 60 or "
        "80, while the other hospitals kept all of theirs. It was then tested "
        "on its own held-out patients, 10 times with different random folds. "
        "These are saved results from the project, not a new run.")
    which = st.radio("Network", ["All four hospitals",
                                 "US hospitals only (Cleveland and VA Long Beach)"],
                     horizontal=True)
    tag = "" if which.startswith("All") else "_cleveland_va"
    try:
        gap = pd.read_csv(ROOT / "results" / f"small_hospital{tag}_gap.csv",
                          dtype={"train_size": str})
        summary = pd.read_csv(ROOT / "results" / f"small_hospital{tag}_summary.csv",
                              dtype={"train_size": str})
    except FileNotFoundError:
        st.error("Results not found. Run python src/run_small_hospital.py first.")
        st.stop()
    c1, c2 = st.columns(2)
    hospital = c1.selectbox("Hospital", list(dict.fromkeys(gap["hospital"])))
    size = c2.select_slider("Training patients at this hospital",
                            ["20", "40", "60", "80", "all"], value="20")
    names = {"federated": "Shared model", "fed+bias": "Shared model with local fix",
             "adaptive": "Adaptive mix"}
    rows = gap[(gap["hospital"] == hospital) & (gap["train_size"] == size)]
    fix = rows[rows["method"] == "fed+bias"].iloc[0]
    if fix["gap_mean"] < 0:
        st.success(
            f"With {size} training patients, the shared model with a local fix "
            f"gave about {abs(fix['gap_mean']):.1f} fewer wrong results per 100 "
            f"patients than training alone (worse than training alone in "
            f"{fix['worse_than_local_in']} repeats).")
    else:
        st.warning(
            f"With {size} training patients, the shared model with a local fix "
            f"did not beat training alone ({fix['gap_mean']:+.1f} wrong per 100).")
    table = pd.DataFrame({
        "Method": [names[m] for m in rows["method"]],
        "Extra wrong per 100 vs training alone": rows["gap_mean"].to_numpy(),
        "Middle 95% of repeats": [f"{lo:+.1f} to {hi:+.1f}" for lo, hi in
                                  zip(rows["gap_low"], rows["gap_high"])],
        "Worse than training alone in": rows["worse_than_local_in"].to_numpy(),
    })
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("Negative numbers mean fewer wrong results than training alone.")
    detail = summary[(summary["hospital"] == hospital) &
                     (summary["train_size"] == size)]
    detail = pd.DataFrame({
        "Method": detail["method"].map({**names, "local": "Own model only"}),
        "Wrong per 100": detail["errors_per_100"].round(1),
        "Sick patients caught": (100 * detail["sensitivity"]).round(0).astype(int).astype(str) + "%",
        "Healthy patients cleared": (100 * detail["specificity"]).round(0).astype(int).astype(str) + "%",
    })
    with st.expander("Missed cases and false alarms"):
        st.dataframe(detail, hide_index=True, width="stretch")
        st.caption(
            "Fewer wrong results is not the whole story. At Switzerland, 93% "
            "of patients have heart disease and only 8 do not, so the models "
            "with the local fix mostly predict disease for everyone. Missing a "
            "sick patient and alarming a healthy one have different costs.")
    st.image(str(ROOT / "results" / f"small_hospital{tag}.png"))
    st.caption(
        "The adaptive mix decides how much to trust the hospital's own model "
        "from its size, how different its disease rate is, and how unstable "
        "its own model is. It did no better than the simpler local fix. "
        "These are four older public datasets from the USA and Europe, not "
        "Indian hospitals, and the \"small hospital\" is a real hospital with "
        "most of its patients held back.")

elif PAGE == "Try it with synthetic hospitals":
    st.header("Try it with synthetic hospitals")
    st.warning("All patients on this page are synthetic: they are generated "
               "from simple statistical rules and are not real people.")
    c1, c2, c3 = st.columns(3)
    difference = c1.slider("How different are the hospitals?", 0.0, 1.0, 0.5,
                           0.1,
                           help="0 means identical hospitals. 1 means very "
                                "different measurements and very different "
                                "disease rates.")
    n_hospitals = c2.slider("Number of hospitals", 2, 5, 3)
    seed = c3.number_input("Random seed", 0, 9999, 1)
    base_sizes = [300, 200, 120, 80, 60]
    sizes = base_sizes[:n_hospitals]
    st.caption("Patients per hospital: " + ", ".join(map(str, sizes)))
    data = make_synthetic_hospitals(sizes=sizes, difference=difference,
                                    seed=int(seed))
    rates = (data.groupby(HOSPITAL_COLUMN)[LABEL_COLUMN].mean() * 100).round(0)
    st.write("Share of patients with the outcome: " +
             ", ".join(f"{h} {r:.0f}%" for h, r in rates.items()))
    if st.button("Run the comparison", type="primary"):
        bar = st.progress(0.0)
        features = [c for c in data.columns if c.startswith("measurement_")]
        results, usable, notes = evaluate_network(
            data, HOSPITAL_COLUMN, LABEL_COLUMN, features, repeats=5,
            progress=bar.progress)
        show_results(results, usable, notes)
    with st.expander("Look at the synthetic table"):
        st.dataframe(data.head(30), width="stretch")

elif PAGE == "Check before you join":
    st.header("Check before you join")
    st.warning("Synthetic patients only. The cut-offs for this check were chosen "
               "on synthetic hospitals and are not proven for real ones.")
    st.write(
        "Before a hospital joins a shared model, a quick look at how different "
        "its patients are from everyone else's can warn it that sharing may "
        "hurt. This page computes three simple numbers per hospital and then "
        "lets you compare the warning with what really happens.")
    c1, c2 = st.columns(2)
    diff = c1.slider("How different are the hospitals?", 0.0, 1.0, 0.5, 0.1,
                     key="jc_diff")
    seed = c2.number_input("Random seed", 0, 9999, 1, key="jc_seed")
    sizes = [300, 200, 120]
    data = make_synthetic_hospitals(sizes=sizes, difference=diff, seed=int(seed))
    feats = [c for c in data.columns if c.startswith("measurement_")]
    checks = pd.DataFrame([
        join_check(data, h, HOSPITAL_COLUMN, LABEL_COLUMN, feats)
        for h in sorted(data[HOSPITAL_COLUMN].unique())])
    st.subheader("The warning")
    for _, row in checks.iterrows():
        st.markdown(f"**{row['hospital']}** ({row['size']} patients): outcome "
                    f"rate gap {row['prevalence_gap']:+.0f} points, "
                    f"measurement shift {row['feature_shift']:.2f}. "
                    f"{row['advice']}")
    if st.button("Now compare with what really happens", type="primary"):
        bar = st.progress(0.0)
        results, usable, notes = evaluate_network(
            data, HOSPITAL_COLUMN, LABEL_COLUMN, feats, repeats=5,
            progress=bar.progress)
        show_results(results, usable, notes)
    st.caption("In this project's experiment on 120 synthetic networks the "
               "check caught most hospitals that were harmed but also raised "
               "false alarms. It has not been tested on real hospital data "
               "beyond four hospitals.")

elif PAGE == "Use your own data":
    st.header("Use your own data")
    st.info(
        "For real patient data, run this app on your own computer so the "
        "file never leaves it, and remove names, IDs and dates first. If this "
        "page is running on a public website, use only synthetic or public "
        "data. Using real patient data usually needs approval from the "
        "hospital's ethics and data protection teams.")
    st.write(
        "Upload a CSV with one row per patient: a hospital column, an outcome "
        "column that contains only 0 and 1, and numeric measurement columns. "
        "Each hospital needs at least 20 patients and 5 of each outcome.")
    upload = st.file_uploader("CSV file", type="csv")
    if upload is not None:
        try:
            table = pd.read_csv(upload)
        except Exception as error:  # noqa: BLE001
            st.error(f"Could not read this file as a CSV: {error}")
            st.stop()
        st.write(f"{len(table):,} rows and {len(table.columns)} columns.")
        st.dataframe(table.head(10), width="stretch")
        columns = list(table.columns)
        hospital_col = st.selectbox("Hospital column", columns)
        label_col = st.selectbox(
            "Outcome column (0 or 1)",
            [c for c in columns if c != hospital_col])
        numeric = [c for c in table.select_dtypes("number").columns
                   if c not in (hospital_col, label_col)]
        features = st.multiselect("Measurement columns", numeric,
                                  default=numeric)
        if st.button("Run the comparison", type="primary"):
            try:
                bar = st.progress(0.0)
                results, usable, notes = evaluate_network(
                    table, hospital_col, label_col, features, repeats=5,
                    progress=bar.progress)
            except ValueError as error:
                st.error(str(error))
            else:
                show_results(results, usable, notes)

else:
    st.header("Estimate the impact")
    st.write(
        "This turns the project's simulation into yearly numbers for a hospital "
        "of a given size. It comes from one small public dataset and is an "
        "illustration, not a forecast for any real hospital.")
    c1, c2 = st.columns(2)
    training = c1.number_input("Patients with known outcomes to train on", 1,
                               5000, 80)
    per_year = c2.number_input("Patients the model would screen per year", 0,
                               200000, 5000, step=500)
    try:
        sizes_table = load_size_results(str(ROOT / "results" / "size_results.csv"))
        estimate = estimate_impact(sizes_table, int(training), int(per_year))
    except (ValueError, FileNotFoundError) as error:
        st.error(f"{error} Run python src/run_size_analysis.py first.")
    else:
        st.text(describe(estimate, int(per_year)))
