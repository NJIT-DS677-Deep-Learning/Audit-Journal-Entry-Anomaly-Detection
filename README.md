# AI enabled journal entry testing

**Approved claim (Milestone 2 meeting with Professor Akshay, November 8, 2026):**

> We claim that an autoencoder with learned account and user embeddings places more labeled anomalous journal entries among the first 1,000 entries an auditor reviews (P@1000, mean over 5 seeds) than a rule based journal entry test, and we will test it against the four rule JET baseline on the DIB General Ledger Data (Gronewald et al., 2026).

DS 677 Deep Learning, Industry Application track. Individual project (approved by the instructor).

**Perturbation study:** robustness probe under distribution shift over time: train on fiscal year 2023, score fiscal year 2024, and measure how the review budget metrics degrade compared with training on fiscal year 2024 itself.

## Links

* **Report (PDF):** [report/report.pdf](report/report.pdf)
* **Video presentation:** https://drive.google.com/file/d/1IpDsMo6MkBMpBlV-O8sSRZDftQNf2Fxj/view?usp=drive_link
* **Demo notebook:** [demo/demo.ipynb](demo/demo.ipynb)
* **Wulver batch job and logs:** [experiments/wulver/](experiments/wulver/)

## The problem

Journal entry testing (JET) is a required audit procedure: auditors examine general ledger entries for fraud or error. In practice it runs on fixed rules (high amounts, high cash, late entries, weekend or after hours postings). The rules produce long exception lists in which most items are normal, and reviewer time is the real constraint. This project asks whether a deep learning model puts more real problems into the slice of entries an auditor can actually review.

## Data

Public proxy, because work data cannot be shared: the DIB General Ledger Data, a labeled synthetic ledger of a fictional trading company over two fiscal years, about 256,000 posting lines in about 102,000 journal entries, 850 anomalous entries (0.83 percent) in eight markings. CC BY 4.0. Download step: [data/raw/README.md](data/raw/README.md).

## Methods

| Role | Method | Code |
|---|---|---|
| Model | Autoencoder with entity embeddings (AE-emb), scored by reconstruction loss | `src/jet/model.py` |
| Baseline (current system) | Four JET rules; entries ranked by rules tripped, ties by amount | `src/jet/rules.py` |
| Reference detector | kNN distance to the 5th neighbour | `src/jet/knn.py` |
| Metrics | P@k, per marking recall, type coverage, fair share type recall, first hit rank, AP | `src/jet/metrics.py` |

The ledger's precomputed rule columns (`promptly`, `weekend`, `nwh`, `top_n`, `high_cash`) are excluded from model features, as the data paper recommends, because six of the eight anomaly types were injected into exactly those rule populations. The rule baseline uses them; the model does not.

## Results (Milestone 3)

**Verdict: the claim fails.** At a review budget of 1,000 entries the rule based test finds 245 labeled anomalies; the embedding autoencoder finds 137.4 ± 9.7 (five seeds, range 125 to 149).

| Method | P@100 | Hits in first 1,000 | P@1000 | FSR@1000 | Types reached (of 8) |
|---|---|---|---|---|---|
| Rules, ties by amount (baseline) | 0.47 | 245 | 0.245 | 0.263 | 7 |
| Rules, ties in file order | 0.49 | 110 | 0.110 | 0.114 | 7 |
| Embedding autoencoder (5 seeds) | 0.162 ± 0.075 | 137.4 ± 9.7 | 0.137 ± 0.010 | 0.207 ± 0.010 | 6.0 ± 1.2 |
| kNN, benchmark encoding (replication) | 0.22 | 237 | 0.237 | 0.302 | 7 |

* The autoencoder finds 92% of payments rerouted to a rarely used bank account (M7); the rules find 3%.
* Replication anchor: kNN FSR@1000 0.302 against 0.301 published once the benchmark encoding is used; AE-emb P@100 (0.16 against 0.40) is reported as not reproduced.
* Perturbation (robustness probe, train on FY2023, score FY2024): P@100 falls from 0.298 to 0.200, types covered in the first 500 from 6.0 to 4.4.

Full report: `report/report.pdf`. Tables: `experiments/results/summary_*.csv`. Figures: `report/figures/`.

## How to run

```bash
pip install -r requirements.txt
# put journal_entries_4203.csv in data/raw/ first (see data/raw/README.md)
python experiments/explore_data.py                        # sizes, anomaly counts, rule precision
python experiments/run.py --method rules_amount            # baseline
python experiments/run.py --method rules_count             # baseline with file order ties
python experiments/run.py --method ae_emb --seed 0         # model, one seed (about 80 s on a laptop CPU)
python experiments/run.py --method knn_paper               # replication anchor (kNN, benchmark encoding)
python experiments/perturb_fy.py --condition shifted --seed 0   # perturbation study, one run
python experiments/rerank_within_rules.py                  # ranking inside each rule population
python experiments/summarize_all.py                        # every table in the report
python experiments/make_figures.py                         # every figure in the report
```

Demo: open `demo/demo.ipynb` (self contained, about 2 minutes on a CPU).

**Wulver (batch mode):** `sbatch experiments/wulver/perturb_fy.sbatch` runs the perturbation study as a 10 task job array; `sbatch experiments/wulver/ae_seeds.sbatch` runs the 5 seed claim experiment. Logs land in `experiments/wulver/logs/`.

## Repository layout

```
README.md            claim, links, how to run
report/              final report (report.pdf, build_report.py, figures/), milestone notes
src/jet/             data loading, features, rules, model, metrics
experiments/         run scripts, results (results/), figures script
  wulver/            Wulver job scripts, logs, environment kit
demo/                self contained demo notebook
data/raw/            dataset goes here (not committed)
tests/               metric checks and a mock data generator
```

## References

* Gronewald, Stephan, Rombach, Fettke (2026). Generating synthetic journal entries for audit analytics: method and dataset. Data in Brief. https://doi.org/10.1016/j.dib.2026.113257
* Gronewald, Scherer, Mehdiyev (2026). Machine learning for journal entry testing: a type aware evaluation of anomaly detectors under a review budget. https://arxiv.org/abs/2610.06133
* Schreyer et al. (2017). Detection of anomalies in large scale accounting data using deep autoencoder networks. https://arxiv.org/abs/1709.05254
