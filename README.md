# Bearing anomaly detection across motor loads

**Can we stop false alarms at 0 hp without missing bearing damage?** On the original benchmark, a robust vibration threshold eliminated all 65 false positives from Isolation Forest while retaining all 480 detections. On 880 additional fault windows, it missed one. With healthy calibration at each load, a separate experiment caught every tested fault and produced no false alarms. Its healthy test data came from the same runs used for calibration.

[Phase 2 executed notebook](notebooks/02_false_alarm_optimisation.ipynb) · [Before and after](results/optimisation/performance_comparison.csv) · [Larger defects](results/optimisation/stress_recall.csv) · [Phase 1 notebook](notebooks/bearing_anomaly_detection.ipynb)

## Phase 2 · Alarm optimisation

### A. Generalising to a load absent from training

The primary comparison reuses the same 160 healthy and 480 faulty windows as Phase 1. Each fold withholds an entire load, including all its recordings. All rows below caught **480/480 original faults**. The last column reports a separate challenge using larger defects. Phase 1 predictions are frozen and only cover the original data.

| Detector | False alarms | Overall FPR | 0 hp FPR | Extra faults caught |
|---|---:|---:|---:|---:|
| Original Isolation Forest | 65/160 | 40.63% | 100% | — |
| Tuned Isolation Forest (IF) | 43/160 | 26.88% | 87.5% | 877/880 |
| Original One-Class SVM | 132/160 | 82.50% | 100% | — |
| Tuned One-Class SVM | 36/160 | 22.50% | 90% | 878/880 |
| Healthy RMS maximum | 40/160 | 25% | 100% | 880/880 |
| RMS midpoint | 0/160 | 0% | 0% | 866/880 |
| MAD 5 | 27/160 | 16.88% | 67.5% | 880/880 |
| MAD 8 | 0/160 | 0% | 0% | 879/880 |
| Tuned IF AND midpoint | 0/160 | 0% | 0% | 863/880 |
| Tuned IF OR midpoint | 43/160 | 26.88% | 87.5% | 880/880 |

![Before and after optimisation](results/optimisation/figures/comparison.png)

**How the threshold works.** Let $r$ be window RMS and $m$ the median healthy training RMS. Estimate dispersion with the scaled median absolute deviation and trigger an alarm above the limit

$$d=1.4826\,\mathrm{median}(|r-m|),\qquad \tau=m+kd,\qquad \hat y=\mathbf{1}[r>\tau].$$

We compared multipliers 3, 5, 8 and 12. A larger multiplier allows more healthy variation but can suppress weak faults. The 8-MAD rule missed window 36 of recording 191, a 0.014-inch ball fault at 2 hp. Among unseen-load candidates detecting every original and additional fault window, 5 MAD had the lowest false alarm rate. It still exceeded the 5% target. A fixed percentile or maximum also failed at 0 hp because all healthy windows there exceeded the training range.

**Model selection.** The [search](results/optimisation/search.csv) compares 15 candidates per outer fold, combining three feature sets with two forest and three SVM configurations. Inner folds fit healthy windows at two loads and score a third. Thresholds use labelled development faults, prioritising zero missed faults then fewer false alarms. The midpoint splits the maximum healthy and minimum faulty scores when separated. With overlapping scores we place the threshold immediately below the smallest fault score. The final model refits on healthy data from all three development loads. MAD and percentile rules only use healthy values to calculate limits. Comparing winners on the previously inspected benchmark remains exploratory.

[Load effects](results/optimisation/figures/load_shift.png) · [ROC and precision–recall](results/optimisation/figures/ranking.png) · [Confusion matrices](results/optimisation/figures/confusion.png) · [Threshold sensitivity](results/optimisation/figures/sensitivity.png)

### B. Calibrating at a known load

Use the first two seconds of healthy vibration at each load to compute a local 5-MAD limit. Skip 0.5 seconds and evaluate the last 20 windows of each five-second segment. Compare the original forest on precisely those same windows.

| Same late windows | Healthy alarms | Healthy alarms at 0 hp | Original faults caught |
|---|---:|---:|---:|
| Original forest | 34/80 | 20/20 | 240/240 |
| Local MAD 5 | 0/80 | 0/20 | 240/240 |

Local MAD 5 also detected 880/880 additional fault windows. **This result assumes a verified healthy commissioning period and known load.** The time gap prevents overlap, but the calibration and evaluation windows share a healthy recording. The additional files contain faults only. They add no independent healthy evidence. The local stress check extended the experiment after examining the unseen-load results.

**Recommendation.** Trial local MAD 5 using fresh healthy runs at each load. Freeze the rule before collecting independent test data. Check different machines, changing loads, alarm episodes per hour and delay to detection. No evaluated unseen-load rule combined 100% recall across both fault sets with at most 5% false alarms overall and at 0 hp.

[Known-load metrics](results/optimisation/known_by_load.csv) · [Window decisions](results/optimisation/scores.csv) · [Data exclusions](data/README.md)

### Reproduce Phase 2

After the environment setup below, run these commands from the repository root. The first reads frozen Phase 1 predictions and checks both data manifests. The notebook uses saved scores by default and regenerates figures and the threshold sweep. Set REBUILD to True in the notebook to run all Phase 2 fits there instead.

```powershell
python -m src.optimise
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=240 notebooks/02_false_alarm_optimisation.ipynb
python -m unittest -v
```

The [pipeline](src/optimise.py) uses [spectral features](src/feature_selection.py), [threshold calculations](src/threshold_optimisation.py) and [grouped model tuning](src/model_tuning.py). All new outputs live under [results/optimisation](results/optimisation).

## Phase 1 · Original benchmark

**Can a detector learn healthy vibration at three motor loads and recognize damage at a fourth?** Both machine learning models flagged every faulty window in this CWRU sample. Healthy operation proved harder to recognize. Isolation Forest raised 65 false alarms in 160 healthy windows, compared with 132 for One-Class SVM. A simple RMS threshold reduced the count to 40, all at 0 hp.

[Read the executed notebook](notebooks/bearing_anomaly_detection.ipynb) · [Inspect data sources](data/README.md) · [View predictions](results/predictions.csv)

![False alarm rates by held-out load](results/figures/false_alarms.png)

## Results

| Detector | Accuracy | Precision | Recall | F1 | False positive rate | Mean fold ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 89.84% | 88.07% | 100% | 93.66% | 40.63% | 0.99969 |
| One-Class SVM | 79.38% | 78.43% | 100% | 87.91% | 82.50% | 1.00000 |

Each model made 640 held-out decisions. Both caught 160/160 inner race, 160/160 ball and 160/160 outer race windows. These are repeated observations from **12 fault recordings** and four healthy recordings. The equal detection rates leave no basis for ranking fault types by recall.

![Confusion matrices](results/figures/confusion.png)

### Why do nearly perfect rankings produce so many alarms?

ROC-AUC measures whether a faulty window scores above a healthy one. A fixed threshold can fall below both groups. At 0 hp, One-Class SVM ranked all fault windows above healthy windows and still flagged every healthy window. Compare [per-load metrics](results/by_load.csv) and [pooled counts](results/model_comparison.csv).

| Held-out load | Healthy RMS range | Isolation Forest false alarms | SVM false alarms | RMS rule false alarms |
|---|---:|---:|---:|---:|
| 0 hp | 0.07043–0.07677 | 40/40 | 40/40 | 40/40 |
| 1 hp | 0.06391–0.06883 | 16/40 | 40/40 | 0/40 |
| 2 hp | 0.06234–0.06615 | 9/40 | 16/40 | 0/40 |
| 3 hp | 0.06308–0.06768 | 0/40 | 36/40 | 0/40 |

**Exploratory baseline.** After examining the amplitude ranges, I compared each test RMS against the largest healthy training RMS in its fold. This caught 480/480 faulty windows with a 25% false positive rate. The entire 0 hp healthy range sits above the other healthy ranges. Because the baseline was chosen after inspecting the data, its advantage needs confirmation on new runs. The notebook includes the calculation.

## Reproduce the analysis

Tested with Python 3.14 on Windows. These commands use PowerShell. On macOS or Linux use `source .venv/bin/activate` for activation.

```powershell
git clone https://github.com/GeosTk/bearing-anomaly-detection.git
cd bearing-anomaly-detection
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.evaluate
python -m unittest -v
```

The evaluation downloads missing MATLAB files from CWRU, verifies SHA-256 checksums, and regenerates the five CSV files in results. To regenerate figures and notebook outputs, open the notebook in VS Code with the virtual environment selected and run all cells, or run

```powershell
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=240 notebooks/bearing_anomaly_detection.ipynb
```

## Experiment design

The [CWRU baseline table](https://engineering.case.edu/bearingdatacenter/normal-baseline-data) lists 0–3 hp (approximately 1797–1730 rpm). We pair those recordings with [drive-end faults](https://engineering.case.edu/bearingdatacenter/48k-drive-end-bearing-fault-data) of diameter 0.007 inches. Outer race defects are at six o'clock. We assume 48 kHz for all selected drive-end channels, comparable sensor scaling, and constant condition over each file. Load comes from the source tables because several files lack RPM metadata.

The loader reads only the exact channel ID. File 99 also contains channel 98, so taking the first drive-end array would duplicate a healthy input. All values must be finite. No gaps are imputed.

Each record contributes its first 240,000 samples. This balances the longer records against the shortest one, at the cost of ignoring later behavior. With $N=6000$ and $f_s=48000$ Hz we get $T=N/f_s=0.125$ s, about 3.6–3.7 revolutions, and $40$ non-overlapping windows per record. Adjacent windows can still be correlated.


![Time and frequency comparison at 1 hp](results/figures/signals.png)

The left axes use individual scales for waveform visibility. The right axes share a logarithmic power density scale. Measurements retain the numerical units supplied by CWRU.

## Feature engineering
For samples $x_i$, define $\bar x=\sum_i x_i/N$ and central moments $m_r=\sum_i(x_i-\bar x)^r/N$. We use population moments, with no bias correction.

| Feature | Definition | Interpretation |
|---|---|---|
| RMS | $\sqrt{\sum_i x_i^2/N}$ | Overall level including DC |
| Standard deviation | $\sqrt{m_2}$ | Fluctuation around the mean |
| Excess kurtosis | $m_4/m_2^2-3$ | Heavy tails relative to a Gaussian |
| Skewness | $m_3/m_2^{3/2}$ | Asymmetry |
| Peak to peak | $\max x_i-\min x_i$ | Full excursion |
| Crest factor | $\max_i\lvert x_i\rvert/\mathrm{RMS}$ | Peak relative to overall level |

For spectra we remove the mean and apply the periodic Hann window $w_n=(1-\cos(2\pi n/N))/2$. With $X_k=\sum_{n=0}^{N-1}w_n(x_n-\bar x)e^{-2\pi i kn/N}$, the one-sided power density is

$$P_k=\frac{c_k |X_k|^2}{f_s\sum_n w_n^2},\quad f_k=kf_s/N.$$

Here $c_k=2$ except at DC and Nyquist, where it is one. Dominant frequency is the strongest non-DC bin. Band power is $\Delta f\sum_{f_k\in B}P_k$ with $\Delta f=8$ Hz. The bands in kHz are $[0,1),[1,5),[5,24]$. They summarize broad spectral changes without claiming specific bearing defect frequencies. Multiplying power by window duration gives the corresponding energy estimate.


![Window distributions by condition](results/figures/distributions.png)

Outer race windows have the highest median RMS (1.0353), followed by inner race (0.2815), ball (0.1434) and healthy (0.0662). Ball faults have excess kurtosis near zero despite elevated RMS. A detector looking only for sharp impacts could overlook them. RMS and standard deviation track each other because $\mathrm{RMS}^2=m_2+\bar x^2$. Repeated information can overweight amplitude in a distance-based model. These pooled associations include between-condition differences.

## Fit and evaluate without recording leakage
For each held-out load, fit on 120 healthy windows from the three other loads. Test on 40 healthy and 120 faulty windows from the held-out load. Faults from the other loads are excluded. Fit $z_j=(x_j-\mu_j)/\sigma_j$ on training windows alone.

* **Isolation Forest** averages isolation paths over 300 randomized trees (seed 42). Short paths indicate unusual points. The conventional score is $2^{-E[h(x)]/c(n)}$ with $c(n)$ the expected reference path length. Contamination 0.05 sets a training score cutoff.
* **One-Class SVM** uses $K(u,v)=\exp(-\gamma\|u-v\|^2)$ with gamma set to scale, $1/(d\,\mathrm{Var}(Z))$, and $\nu=0.05$. The decision is $\sum_i \alpha_i K(z_i,z)-\rho$. Nu bounds the training error fraction in the ideal optimization and lower-bounds the support vector fraction.

For both models we store the negative scikit-learn decision function, so **positive means alarm**. Neither setting guarantees a 5% false alarm rate on a new load. No test outcomes are used to choose cutoffs.

[Explore correlations](results/figures/correlations.png) · [Inspect features](results/features.csv)

## Metrics and operational significance

With faults as positives, TP and TN count correct decisions, FP counts healthy windows flagged and FN counts missed faults.

* Accuracy = (TP + TN) / total windows
* Precision = TP / (TP + FP)
* Recall = TP / (TP + FN)
* F1 = 2TP / (2TP + FP + FN)
* False positive rate = FP / (FP + TN)

We pool decisions but average four within-load AUCs because separately trained models can have different score scales. The test mix contains 75% faulty windows. If faults instead occurred in 1% of windows and the measured conditional rates held, only 2.43% of Isolation Forest alarms and 1.21% of SVM alarms would correspond to faults. This illustration uses $pR/[pR+(1-p)F]$ for prevalence $p$, recall $R$ and false positive rate $F$. Consecutive windows can belong to the same physical event.

**Next experiment.** Compare RMS and Isolation Forest on repeated runs from multiple bearings. Reserve separate healthy recordings for threshold calibration at each load, then evaluate on unseen machines. Track sustained alarms per operating hour and time to detection. One recording per condition and load makes load effects inseparable from recording differences. Seeded defects cannot establish early warning time, remaining useful life or field reliability.

## Project guide

| Path | Purpose |
|---|---|
| [Notebook](notebooks/bearing_anomaly_detection.ipynb) | Guided calculations, plots, evaluation and exploratory baseline |
| [Download](src/download_data.py) and [preprocessing](src/preprocessing.py) | Check inputs, select channels and form windows |
| [Feature extraction](src/feature_extraction.py) | Compute ten statistics with NumPy and SciPy and assemble a pandas table |
| [Training](src/train_model.py) | Fit scikit-learn pipelines separately for each fold |
| [Evaluation](src/evaluate.py) | Save recording audit, features, scores and metrics |
| [Tests](test_project.py) | Check sine wave features, constant input rejection and saved results |

Models are refitted in memory for each fold. No single deployment model is selected. The [MIT license](LICENSE) covers project code. Original recordings are hosted by the [Case Western Reserve University Bearing Data Center](https://engineering.case.edu/bearingdatacenter) and excluded from this repository.
