# Mouse V1 motion-direction decoding

An undergraduate computational neuroscience project investigating how accurately visual motion direction can be decoded from the spiking activity of neurons recorded in mouse primary visual cortex (VISp).

## Dataset and neural population

The recording is from the Allen Institute Visual Coding Neuropixels dataset, session **757216464** (NWB format). The analysis joins NWB units to channel metadata using `peak_channel_id` and selects VISp-associated units. Of 261 VISp-associated units, 87 pass all four filters: quality label `good`, amplitude cutoff < 0.1, ISI violations < 0.5, and presence ratio > 0.9.

The stimulus table contains 630 drifting-grating presentations. After excluding 30 blank presentations with missing direction and temporal frequency, 600 remain:

- Eight motion directions (0° to 315° in 45° steps), 75 presentations each.
- Five temporal frequencies: 1, 2, 4, 8 and 15 Hz.
- Three stimulus blocks (2, 5 and 7), containing 188, 188 and 224 valid presentations.
- Constant recorded spatial frequency (0.04) and contrast (0.8); presentation duration is approximately 2 seconds.

The NWB field `orientation` is used as the eight-class motion-direction label. The 600 × 87 spike-count matrix uses the half-open interval `[start_time, stop_time)`. Presentation IDs and original NWB unit IDs are preserved. An independent `searchsorted` calculation verifies every spike count.

## Analysis pipeline

| Notebook | Analysis |
| --- | --- |
| [Step 1](notebooks/step1.ipynb) | Recording inspection and unit quality |
| [Step 2](notebooks/step2.ipynb) | Example spike train, firing rates and count verification |
| [Step 3](notebooks/step3.ipynb) | Stimulus conditions, timing and blocks |
| [Step 4](notebooks/step4.ipynb) | Stimulus-aligned spike counts, labels and metadata |
| [Step 5](notebooks/step5.ipynb) | Exploratory tuning, response ranges, correlations, Welch test, stratified permutation and ANOVA/BH |
| [Step 6](notebooks/step6.ipynb) | Controlled tuning, vector DSI/OSI and conditional permutation tests |
| [Step 7](notebooks/step7.ipynb) | Direction decoding, cross-condition evaluation, null references and collapsed orientation |
| [Step 8](notebooks/step8.ipynb) | Repeated population-size decoding |

### Statistical methods

Step 5 examines mean spike counts across directions, an example neuron's 0° versus 180° responses, and exploratory one-way ANOVA across eight direction groups. The example stratified test averages the 15 block-frequency differences and uses 10,000 within-stratum label permutations (seed 42). Manual Benjamini–Hochberg (BH) correction is checked against SciPy.

Step 6 uses firing rates and equally weighted means from all 15 complete block-frequency strata. Its omnibus statistic averages squared deviations across directions; its opposite-direction statistic averages squared differences between opposite directions. Omnibus permutations shuffle directions within strata; opposite-direction permutations shuffle within each orientation pair and stratum. There are 4,999 permutations per test, plus the observed statistic for Monte Carlo p-values (seed 42). Benjamini–Yekutieli (BY) correction is applied jointly to the 174 p-values. Vector DSI and OSI summarize direction and orientation tuning, respectively.

### Machine-learning methods

The decoder uses regularized logistic regression (`C=1`, `max_iter=3000`, `random_state=42`) with standardization fitted only on training observations. Evaluations use stratified five-fold CV (seed 42), leave-one-block-out, and leave-one-temporal-frequency-out. Every presentation receives one out-of-fold prediction per evaluation. Majority-class and metadata-only baselines, 199 conditional shuffles and 199 circular shifts (seed 43), and fixed feature/regularization sensitivity checks are retained. No sensitivity setting is selected using held-out results.

Population-size analysis uses the same held-block folds, 30 random neuron orders (seed 44), nested prefix subsets of sizes 1, 2, 5, 10, 20, 40 and 60, and one full-population evaluation at 87 neurons. Error bars describe sample SD across subsets, not independent biological confidence intervals.

## Main findings

| Evaluation | Pooled direction accuracy (8 classes) | Collapsed orientation accuracy (4 classes) |
| --- | ---: | ---: |
| Random stratified CV | 81.17% (487/600) | 98.50% (591/600) |
| Held-out block | 71.50% (429/600) | 93.67% (562/600) |
| Held-out temporal frequency | 76.83% (461/600) | 97.00% (582/600) |

Uniform guessing across eight balanced direction classes has expected accuracy 12.5%. The pooled held-block balanced accuracy is also 71.50%; the **unweighted mean of the three block-fold balanced accuracies is 69.99%**, not 71.50%. The conditional held-block shuffle reference has Monte Carlo p = 0.005; exchangeability is not established.

Collapsed orientation accuracy is calculated by mapping the true and predicted direction labels modulo 180. It is **not** the accuracy of a separately trained orientation classifier. Of 171 held-block direction errors, 133 (77.78%) were opposite-direction errors. This is consistent with stronger orientation discrimination in these predictions, not proof of a particular neural mechanism.

Exploratory ANOVA/BH identified 76 of 87 units; controlled BY identified 28 omnibus and 5 opposite-direction discoveries at q ≤ 0.05. These are different tests and correction procedures, not interchangeable counts of direction-selective neurons. Average pooled held-block balanced accuracy increased from 14.93% for one neuron to 67.16% for 60 neurons and 71.50% for all 87.

![Direction and collapsed orientation accuracy](results/figures/orientation_decoding_accuracy.png)

![Held-out block confusion matrix, normalized by true class](results/figures/block_confusion.png)

![Population-size decoding, mean and subset SD](results/figures/population_size.png)

Full numerical results are in [results/tables](results/tables/), including all 1,800 predictions, fold scores, confusion matrices, null distributions, controlled tuning, sensitivity results and neuron subset selections.

## Repository structure

```text
notebooks/             Steps 1–8, in execution order
results/
  intermediate/       X, Y, frequencies, blocks, unit IDs and presentation metadata
  tables/             Scientific results and reproducibility tables
  figures/            Saved scientific figures
requirements.txt      Recorded Python package versions
README.md
```

Raw NWB data and local development files are not included in the public research repository.

## Installation and reproduction

The verified research environment used Python 3.11.9 on Windows. From the repository root, create a virtual environment only if you do not already have the project environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name mouse-v1-research --display-name mouse-v1-research
```

For full reproduction, obtain the matching Allen Institute session NWB and channel metadata table locally. The notebooks expect:

```text
data/session_757216464/session_757216464.nwb
data/channels.csv
```

The channel table must contain the matching channel IDs (`id`) and `ecephys_structure_acronym`. The exact channel-table download procedure is not recorded in the supplied notebooks; use the matching Allen metadata rather than substituting a different session or arbitrary table. Do not commit or upload the raw recording.

Open the notebooks in VS Code or Jupyter using the `mouse-v1-research` kernel. Execute Steps 1–8 in order, with `notebooks/` as the working directory. Step 4 verifies existing intermediate arrays and metadata before writing missing files. Steps 6–8 regenerate their result tables and figures. To reproduce the downstream analysis without the raw recording, use the supplied `results/intermediate/` files and execute Steps 5–8. For an independent rerun, work in a separate copy of the repository; preserve the original outputs.

## Limitations

This is an exploratory analysis of one recording, not an independent animal-level replication. Neurons and repeated trials are not assumed to be independent biological replicates. The conditional permutation references require exchangeability that has not been established; circular shifts are sensitivity references rather than exact randomization tests. Random CV may overestimate generalization. Frequency holdout shares blocks, and block holdout does not establish transfer to new animals, sessions or jointly unseen blocks and frequencies. Session-wide quality filtering and earlier exploratory analysis mean there is no pristine confirmatory test set. Decoding and tuning associations do not establish causal mechanisms or research novelty.

## Acknowledgment

The researcher developed the original exploratory notebooks and project direction with AI assistance. ChatGPT assisted scientific implementation, code simplification, verification design and repository documentation; GitHub Copilot assisted local application and execution. The results are generated from the recorded data and checked against saved numerical references. AI-assisted code is not represented as independently authored work.
