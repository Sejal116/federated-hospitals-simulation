# Federated Hospitals Simulation
 
A small experiment on how hospitals can train a shared medical AI model without sharing patient data, with a focus on small hospitals that have too few patient records to train a reliable model on their own. It compares training at one hospital alone, training on pooled data, and federated learning, tests what happens when a hospital has only 20 to 80 patients, and tests two privacy questions: what privacy noise costs in accuracy, and whether an attacker can tell who was in the training data.

**Main finding so far:** on four real hospitals, a hospital with only a few dozen patients made clearly fewer wrong predictions by joining a shared model and re-fitting one number (the model's starting point) on its own patients. Using the shared model without that adjustment could make a hospital worse off. A more complex adaptive method added nothing over the simple adjustment. Details are in "Small hospitals" below.

**Live Interactive App:** https://federated-hospitals-simulation.streamlit.app/

The online version is for public or synthetic data only. To use real patient data, run the app on your own computer (see "Interactive app" below).

![Small hospitals page](images/app-small-hospitals.png)
![Synthetic hospitals page](images/app-synthetic.png)
![Check before you join page](images/app-join-check.png)
![Impact estimator page](images/app-impact.png)

A small made-up example table for the own-data page is in `data/sample/example.csv`.
 
## Background
 
This project follows my published literature review:
 
Gupta, S. (2026). "AI for Healthcare: How Can Hospitals Share Data to Build Better Models?" International Journal of Innovative Research in Computer and Communication Engineering (IJIRCCE), 14(8). https://ijircce.com/article/ai-for-healthcare-how-can-hospitals-share-data-to-build-better-models-19595

The review surveyed federated learning, synthetic data, differential privacy and homomorphic encryption, and noted that it did not test any method experimentally. This repository is a small experiment in that direction, covering federated learning and differential privacy. It does not test synthetic data or homomorphic encryption.
 
## Why this matters
 
My review found that a single hospital often has too few patient records to train a reliable AI model, and that privacy rules make it hard to pool records with other hospitals. This suggests that patients at smaller hospitals could be affected most, because a screening or diagnosis tool trained on fewer records may be less accurate. The review did not test this, so the simulation below does.
 
This simulation tests the idea that hospitals can share what they learn without sharing patients. In plain terms:
 
- A hospital using only its own data got about 4 to 5 wrong results in every 100 patients.
- Hospitals training one shared model, with no patient records leaving any building, got about 2 in every 100. This matched what pooling all the records into one place achieved.
- The smallest hospitals gained the most. Hospitals with under 100 training patients went from about 5.4 wrong in 100 to about 2.0 wrong in 100.
For a hospital that screens 5,000 patients a year, that is roughly 170 fewer wrong results a year in this simulation. This is an illustration from one public dataset, not a measured outcome in a real hospital. Real hospitals would need to test it on their own data.
 
The simulated hospitals are random slices of one dataset, so they are very similar to each other. A second test on four hospitals’ public data gave a less clear picture, described in the section “Second dataset: four hospitals (UCI Heart Disease)” below.
 
## For hospitals and doctors
 
The estimator below turns the simulation results into numbers for a hospital of a given size. Run it from the main folder after running the experiments:
 
```
python src/run_size_analysis.py
python src/impact.py --patients-in-training 80 --screened-per-year 5000
```
 
Example output:
 
```
Out of 5,000 patients a year:
  Own model only:  about 272 wrong results (5.4%)
  Shared model:    about 102 wrong results (2.0%)
  Difference:      about 170 fewer wrong results
In the simulation, 93% of similar hospitals did better in the shared model and 0% did worse (15 simulated hospitals).
This is based on one small public dataset. Test on your own data first.
```
 
What a hospital would need to try this for real: a labelled dataset of its own, agreement from at least two other hospitals, a shared agreed list of measurements, and approval from its data protection and ethics team. The shared model is trained by sending model updates, not patient records, but updates can still leak a little, which is why the privacy experiments below matter.
 
## What it does
 
- Uses scikit-learn's built-in Wisconsin breast cancer dataset (569 patients, 30 measurements each).
- Holds out 20% of patients as a test set (114 patients), and splits the other 455 between 3 simulated hospitals with deliberately different patient mixes.
- Implements logistic regression, federated averaging, and differential-privacy-style training (per-patient gradient clipping plus Gaussian noise) from scratch in NumPy.
- Repeats every experiment on many random splits and reports averages and spread.
## Results
 
All numbers are averages over 20 random splits, shown as mean ± standard deviation. Of 30 splits tried, 20 were usable: a split was skipped if any hospital had fewer than 5 patients of either class.
 
### 1. Hospital alone vs pooled vs federated
 
| Method | Accuracy | AUC |
|---|---|---|
| Hospital alone (average of 3) | 0.957 ± 0.016 | 0.992 ± 0.006 |
| All data pooled | 0.978 ± 0.013 | 0.994 ± 0.005 |
| Federated averaging | 0.978 ± 0.013 | 0.994 ± 0.005 |
 
![Accuracy comparison](results/accuracy.png)
 
Federated training matched pooled training, without any patient data leaving a hospital. Pooled training beat the hospital-alone models on all 20 splits, by 2.1 percentage points on average. The error bars overlap because the spread between splits is similar in size to the gap.
 
### 2. Cost of privacy noise (federated)
 
| Noise level | Accuracy |
|---|---|
| No clipping, no noise | 0.978 |
| 0 (clipping only) | 0.971 |
| 10 | 0.970 |
| 25 | 0.967 |
| 50 | 0.957 |
| 100 | 0.944 |
| 200 | 0.907 |
| 400 | 0.825 |
| 800 | 0.731 |
 
![Accuracy vs noise](results/privacy.png)
 
Clipping alone cost about 0.7 percentage points. Accuracy only starts to drop clearly from a noise level of about 50. My first attempt tested noise levels up to 16 and showed no effect at all, so I widened the range. Each hospital has only 100 to 200 patients, and the noise is divided by that number.
 
### 3. Can an attacker tell who was in the training data?
 
A loss-based membership inference attack: guess "member" for patients the model is least surprised by. Attack AUC of 0.5 means the attacker is guessing.
 
| Setting | Attack AUC |
|---|---|
| A: federated model, no noise | 0.488 ± 0.028 |
| A: federated model, noise 50 | 0.489 ± 0.026 |
| A: federated model, noise 200 | 0.495 ± 0.026 |
| B: overfit hospital model, no noise | 0.576 ± 0.071 |
| B: overfit hospital model, noise 50 | 0.564 ± 0.063 |
| B: overfit hospital model, noise 200 | 0.548 ± 0.055 |
 
![Attack results](results/attack.png)
 
- **Experiment A** uses the simple model from the other experiments. The attack does no better than guessing, so this model leaks almost nothing and the noise has nothing to improve.
- **Experiment B** uses a model I deliberately made prone to overfitting (squared features, 495 inputs, long training, one small hospital) to check that the attack works when there is something to find. It leaks a little, and more noise lowers the attack's success. The spread is large, so this is suggestive, not proven.
### 4. Who gains most from sharing?
 
Hospitals were grouped by how many training patients they had. Smaller hospitals gained the most, which is the group my review said is hurt most by limited data.
 
| Training patients | Wrong alone | Wrong in shared model | Hospitals better off | Hospitals worse off |
|---|---|---|---|---|
| Under 100 | 5.4% | 2.0% | 93% | 0% |
| 100 to 149 | 4.2% | 2.3% | 81% | 6% |
| 150 to 199 | 4.2% | 2.4% | 67% | 7% |
| 200 or more | 3.2% | 2.0% | 57% | 7% |
 
![Error by hospital size](results/size.png)
 
Each row has only 14 to 16 simulated hospitals, so these are rough estimates. The pattern is consistent across the rows, but the exact percentages should not be over-read. A small share of hospitals did slightly worse in the shared model, so sharing is not a guaranteed win for every hospital.
 
## Second dataset: four hospitals (UCI Heart Disease)
 
The breast cancer experiment above slices one dataset into pretend hospitals. This experiment uses the UCI Heart Disease dataset, which was collected at four separate hospitals: Cleveland and VA Long Beach (USA), Hungary, and Switzerland (920 patients in total). It is public data from four hospitals, not a test run inside real hospitals. The question is the one my first experiment could not ask: does a model shared across hospitals help or hurt each individual hospital?
 
What was done:
 
- The outcome is "any heart disease" versus none.
- Each hospital prepares its own data (filling gaps and scaling) using only its own training patients, so nothing is shared before training. This also removes the scaler problem noted under Limitations for the breast cancer experiment.
- Five methods are compared at every hospital: a model trained on that hospital alone (local), one shared model from federated averaging (federated), the shared model adjusted on the hospital's own patients (fed+finetune), the shared model with only its starting point re-fitted on the hospital's own patients (fed+bias), and always guessing the hospital's most common outcome (majority).
- Every patient is tested with 5-fold cross-validation inside their own hospital, repeated 20 times with different random folds.
- Slope, ca and thal are left out because they are missing for most patients at three of the four hospitals.
Wrong results per 100 patients (mean over 20 repeats, lower is better):
 
| Hospital | Patients | Have heart disease | Local | Federated | Fed+finetune | Fed+bias | Always guess majority |
|---|---|---|---|---|---|---|---|
| Cleveland | 303 | 46% | 21.8 | 22.4 | 21.4 | 21.0 | 45.9 |
| Hungary | 294 | 36% | 18.2 | 20.5 | 19.4 | 17.3 | 36.1 |
| Switzerland | 123 | 93% | 6.5 | 20.5 | 11.4 | 6.0 | 6.5 |
| VA Long Beach | 200 | 74% | 24.3 | 25.2 | 25.4 | 24.4 | 25.5 |
 
![Heart disease results](results/heart.png)
 
What this shows:
 
- Sharing did not help every hospital. The shared model was worse than the local model at Hungary (2.3 more wrong per 100, worse in 20 of 20 repeats) and at Switzerland (14.0 more wrong per 100, worse in 20 of 20 repeats). At Cleveland and VA Long Beach the two were about equal.
- Switzerland is a special case. 93% of its patients have heart disease, so simply guessing "disease" for everyone gives 6.5 wrong per 100, and the local model does exactly that (balanced accuracy 0.50). The shared model separates patients a little better (AUC 0.76 against 0.71, balanced accuracy 0.72) but flags too many Swiss patients as healthy, which is why its error count is higher. Which model is "better" depends on which of these a clinic cares about.
- Scaling the measurements with shared summary numbers (counts and sums from every hospital) instead of each hospital's own (federated_shared_scaling) removed the harm at Hungary (0.5 fewer wrong per 100 than local, worse in only 3 of 20 repeats) but not at Switzerland (14.3 more wrong per 100, worse in 20 of 20). Switzerland never recorded cholesterol; an earlier version of this method filled that gap with 0, which made every Swiss patient look about four standard deviations below normal. That bug is now fixed and tested, and the numbers above are from the re-run.
- Re-fitting only the starting point (bias) of the shared model on each hospital's own patients removed the harm in this experiment. Fed+bias was never meaningfully worse than the local model at any hospital (the largest gap was 0.1 more wrong per 100, at VA Long Beach). This suggests that much of the harm comes from hospitals having different disease rates, which a very small local adjustment can fix.
Caveats specific to this experiment:
 
- Fed+bias was added after the first run showed the Switzerland result, so it is an exploratory idea, not a pre-planned test. It needs to be checked on other datasets.
- The ranges in the results files describe variation from random folds on the same 920 patients. They do not measure uncertainty about a new hospital.
- Cholesterol is missing for every Swiss patient, and 26 to 28 percent of VA Long Beach patients are missing several measurements. Gaps are filled using each hospital's own training patients, or with zeros if a measurement is missing everywhere.
- Switzerland has only 123 patients and 8 without heart disease, so any metric that needs both groups is unstable there.
- The patients are from an older public dataset, not from Indian hospitals. Nothing here shows how the methods would behave in India.
Run it with:
 
```
python src/run_heart.py
```
 
On the first run this downloads the four data files from the UCI archive into `data/heart/`. Results are saved to `results/heart_summary.csv`, `results/heart_gap.csv`, `results/heart_results.csv` and `results/heart.png`.
 
## Small hospitals: what if a hospital has very few patients?

This is the main question of the project. A small hospital may have too few patient records to train a reliable model alone, and it cannot send its records to other hospitals. Federated learning lets it learn from other hospitals without moving records, but the shared model may suit the other hospitals better than it suits this one.

What was done:

- Each of the four UCI hospitals takes a turn as the "small hospital". Its training patients are cut to 20, 40, 60 or 80 (or all), while the other hospitals keep all of theirs.
- It is always tested on its own held-out patients (5-fold cross-validation, repeated 10 times).
- Four methods are compared: local, federated, fed+bias, and an adaptive mix of the local and fed+bias models. The adaptive mix decides how much to trust the local model from three things the hospital can measure itself: how many patients it has, how different its disease rate is from the other hospitals (from counts only), and how unstable its local model is when retrained on resampled patients. Its three settings were fixed before the real data was run.

Extra wrong results per 100 patients compared with training alone (negative is better), mean over 10 repeats:

| Hospital | Training patients | Shared model | Shared model + local fix (fed+bias) | Adaptive mix |
|---|---|---|---|---|
| Cleveland | 20 | -4.8 | -7.6 | -7.4 |
| Cleveland | 80 | +0.8 | -2.5 | -1.9 |
| Hungary | 20 | -1.4 | -5.4 | -5.4 |
| Hungary | 80 | +2.0 | -2.3 | -1.6 |
| Switzerland | 20 | +22.7 | -1.1 | -1.2 |
| Switzerland | 80 | +15.4 | -0.3 | 0.0 |
| VA Long Beach | 20 | -2.2 | -3.4 | -2.8 |
| VA Long Beach | 80 | -0.2 | -1.2 | -1.2 |

All sizes, with the middle 95% of repeats and how often each method was worse than local, are in `results/small_hospital_gap.csv`.

![Small hospital results](results/small_hospital.png)

The app's "Small hospitals: real results" page shows the same results hospital by hospital, with missed cases and false alarms.

What this shows:

- With the local fix, the smaller the hospital, the bigger the gain. At 20 patients, fed+bias was never worse than training alone in any of the 10 repeats at Cleveland, Hungary or Switzerland, and once at VA Long Beach.
- The shared model without the fix is unreliable. It helped some hospitals at 20 patients, then became worse than training alone as they grew, and at Switzerland it was worse at every size in all 10 repeats.
- The adaptive mix was about equal to fed+bias, and slightly worse at most sizes. With few patients it trusts the shared model and behaves like fed+bias; with more patients it mixes in the local model and gains nothing. The simpler method is the better choice here.

US hospitals only. The same experiment on just Cleveland and VA Long Beach (both in the USA) checks that the result is not only caused by mixing countries. Plain sharing was worse than local in 10 of 10 repeats at both hospitals at 60 patients, because their disease rates differ (46% and 74%). With the local fix, Cleveland at 20 patients was 5.5 fewer wrong per 100 and VA Long Beach at 40 patients 2.2 fewer, both never worse than local in 10 repeats. Gains were smaller than with four hospitals, since there was only one partner to learn from. Results are in `results/small_hospital_cleveland_va_gap.csv`. Two hospitals is a small check, not proof.

Caveats specific to this experiment:

- The "small hospital" is a real hospital with most of its patients held back, not an actual small hospital.
- Errors per 100 treat a missed disease and a false alarm as equal. At Switzerland, fed+bias and the adaptive mix clear very few of the 8 healthy patients (specificity 0.00 to 0.14), so their low error count mostly comes from predicting "disease". At Cleveland and Hungary the plain shared model catches more sick patients (sensitivity about 0.85 to 0.90 against about 0.70) but clears fewer healthy ones. Sensitivity, specificity and balanced accuracy for every setting are in `results/small_hospital_summary.csv`. A cut-off chosen for each hospital, instead of 0.5, is the next thing to test.
- The ranges describe variation from random folds and random patient subsets on the same 920 patients, not uncertainty about a new hospital.

Run it with:

```
python src/run_small_hospital.py
python src/run_small_hospital.py --hospitals cleveland va
```

## Interactive app

A small web app lets a hospital ask the question this project is about: would my hospital do better with a shared model than with its own? It has six pages: how it works, the small-hospital results, a synthetic-hospitals demo with a "how different are the hospitals?" slider, a check-before-you-join page, a page for your own CSV, and the impact estimator.

```
pip install -r requirements.txt -r requirements-app.txt
streamlit run app/app.py
```

- The synthetic page uses made-up patients generated from simple statistical rules (`src/synthetic.py`). They are not real people, and the page says so.
- The own-data page runs the same comparison as the heart disease experiment on any table with a hospital column, a 0/1 outcome and numeric measurements (`src/network_eval.py`). It compares each hospital's own model, the shared model, the shared model with a local bias fix, and always guessing the common outcome.
- For real patient data, run the app on your own computer so the file never leaves it, remove names, IDs and dates first, and get approval from the hospital's ethics and data protection teams. If the app is hosted on a public website, use only public or synthetic data.
- The verdict is a rule of thumb: a gap of at least 1 wrong result per 100 patients that points the same way in at least 70% of repeats. It is not a statistical test.
- This is a research prototype. It is not a diagnostic tool and has not been tested on real hospital data from India or anywhere else.

## Check before you join

`src/join_check.py` is a quick warning a hospital can run before joining a shared model. It does not train anything. It compares one hospital with the others using three numbers: the number of patients, the gap in how common the outcome is (percentage points), and how far the measurements differ (in standard-deviation units). If the outcome gap is at least 15 points or the measurement shift is at least 1.0, it says the patients look different and suggests testing first.

`src/run_join_check.py` tests this on 120 random synthetic networks (378 hospital cases). The cut-offs were chosen on half the networks and scored on the other half.

- Outcome gap correlated with how much sharing hurt (Spearman 0.68), measurement shift less (0.47), hospital size hardly at all (-0.05).
- On the held-out half (184 hospitals), the check was right for 79% of them. (always saying "fine" would be right for 46%). It caught 83 of the 99 harmed hospitals and raised 23 false alarms.
- On the four real heart disease hospitals, using only the outcome gap computed from `results/heart_summary.csv` (the cut-off was not tuned on them): it correctly marked Cleveland as fine and Hungary and Switzerland as at risk, and raised a false alarm for VA Long Beach (sharing was 0.9 wrong per 100 worse, just under the 1.0 threshold). That is 3 of 4 hospitals, which is too few to prove anything.
- The synthetic data builds a link between how different hospitals are and how common the outcome is, so part of this result is built in. It needs testing on more real hospital networks before it can be trusted.
- On the same synthetic networks, the shared model with a local bias fix averaged 1.3 wrong per 100 better than the hospital's own model, while plain sharing averaged 4.1 worse.

Run it with `python src/run_join_check.py` (about a minute). It writes `results/join_check_results.csv`.

## Limitations
 
- The breast cancer dataset is small and easy. Hospital-alone models already score about 96%, so the possible gain from sharing data is small.
- In the breast cancer experiment the "hospitals" are random slices of one public dataset. The heart disease data comes from four hospitals, but it is public data, not a test run inside real hospitals.
- Simple model (logistic regression). Results may not carry over to deep learning or medical images.
- Noise levels are not privacy budgets. No formal privacy accounting (epsilon) is computed, so none of these results is a formal privacy guarantee.
- In the breast cancer experiment the feature scaler is fitted on all training data, which pools some statistics across hospitals. Real hospitals could not do this. The heart disease experiment avoids this.
- In experiment B, each hospital is scored separately, so its 60 results come from 20 splits and are not fully independent.
- Splits where a hospital lacks a class were skipped, which slightly favours more even splits.
- All patient data is from four hospitals in the USA, Hungary and Switzerland, collected decades ago. None is from Indian hospitals, so nothing here shows how the methods would behave in India.
- The impact numbers in the estimator are averages over simulated hospitals of similar size. They are not a forecast for any real hospital, and they cover accuracy only, not cost, time or clinical outcomes.
## Run it yourself
 
Tested with Python 3.10.
 
```
git clone https://github.com/Sejal116/federated-hospitals-simulation.git
cd federated-hospitals-simulation
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest   # 32 passed
python src/baselines.py
python src/run_experiments.py
python src/run_privacy.py
python src/run_attack.py
python src/run_size_analysis.py
python src/run_heart.py
python src/run_small_hospital.py
python src/impact.py --patients-in-training 80 --screened-per-year 5000
```
 
Run the scripts from the main folder, since they save results to `results/`. Random seeds are fixed, so the results are reproducible. Small differences in the last digit can appear with different library versions.
 
## How to reproduce

Run these from the main folder, with the virtual environment switched on. Random seeds are fixed, so the numbers repeat.

| Result | Command | Saved to |
|---|---|---|
| Tests (32 pass) | `pytest` | on screen |
| Alone vs pooled vs federated | `python src/run_experiments.py` | `results/results.csv`, `results/accuracy.png` |
| Cost of privacy noise | `python src/run_privacy.py` | `results/privacy_results.csv`, `results/privacy.png` |
| Membership inference attack | `python src/run_attack.py` | `results/attack_results.csv`, `results/attack.png` |
| Gain by hospital size | `python src/run_size_analysis.py` | `results/size_results.csv`, `results/size.png` |
| Four real hospitals | `python src/run_heart.py` | `results/heart_summary.csv`, `results/heart_gap.csv`, `results/heart_results.csv`, `results/heart.png` |
| Small hospitals (20 to 80 patients) | `python src/run_small_hospital.py` | `results/small_hospital_summary.csv`, `results/small_hospital_gap.csv`, `results/small_hospital_results.csv`, `results/small_hospital.png` |
| Small hospitals, US only | `python src/run_small_hospital.py --hospitals cleveland va` | `results/small_hospital_cleveland_va_*` |
| Join check on synthetic networks | `python src/run_join_check.py` | `results/join_check_results.csv` |
| Impact example | `python src/impact.py --patients-in-training 80 --screened-per-year 5000` | on screen |
| Web app | `streamlit run app/app.py` | opens at `http://localhost:8501` |

## Project structure
 
```
src/split.py            load data, train/test split, split into hospitals
src/models.py           logistic regression and evaluation
src/federated.py        federated averaging
src/privacy.py          clipped and noised training
src/attack.py           membership inference attack
src/baselines.py        single-run comparison
src/run_experiments.py  repeated comparison, results table and chart
src/run_privacy.py      privacy noise experiment
src/run_attack.py       attack experiments
src/run_size_analysis.py  gain by hospital size, saves size table and chart
src/impact.py           hospital impact estimator
src/heart_data.py       load the four hospitals, fill gaps and scale per hospital
src/run_heart.py        heart disease experiment, six methods, results and chart
src/adaptive.py         adaptive mix of local and shared models
src/run_small_hospital.py  small-hospital experiment, results and chart
src/synthetic.py        synthetic hospitals with a difference setting
src/network_eval.py     compare own vs shared model on any hospital table
src/join_check.py       quick check before joining a shared model
src/run_join_check.py   test the check on synthetic networks
app/app.py              interactive web app
requirements-app.txt    extra requirement for the app
tests/                  automatic tests
results/                saved tables and charts
data/sample/example.csv   made-up example table for the own-data page of the app
images/                 app screenshots used in this README
```
 
## Author
 
Sejal Gupta. Licensed under the MIT License.

