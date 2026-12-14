# Milestone 2 meeting brief: AI enabled journal entry testing

Muhammad Abdullah Riaz, DS 677, Industry Application track

## 1. One line pitch

Audit teams test journal entries with fixed rules that flag long lists of mostly normal entries. I want to test whether a deep autoencoder puts more real problems into the small slice of entries an auditor can actually review.

## 2. Draft claim

> We claim that an autoencoder with learned account and user embeddings places more labeled anomalous journal entries among the first 1,000 entries an auditor reviews (P@1000, mean over 5 seeds) than a rule based journal entry test, and we will test it against the four rule JET baseline on the DIB General Ledger Data (Gronewald et al., 2026).

| Claim part | Value |
|---|---|
| Measurable X | P@1000: anomalous entries among the top 1,000 reviewed (about 1 percent of the ledger) |
| Baseline Z | Four classic JET rules (high amount, high cash, delayed entry, weekend or after hours), ranked by rules tripped, ties by amount |
| Dataset D | DIB General Ledger Data, Zenodo, CC BY 4.0, about 102,000 entries, 850 labeled anomalies |
| Feasibility | Model trains in minutes on a CPU; 5 seed runs as a Wulver job array |

Fallback if the instructor wants a narrower claim: within the entries the rules already flag, the autoencoder ranks true anomalies higher than the rules' own ordering (P@100 inside each rule population).

## 3. The five components

| Component | Plan |
|---|---|
| A. Model and claim | Autoencoder with entity embeddings for account, contra account, user, debit/credit side and tax code, plus numeric features (amount, entry lag, document lag, hour and weekday, line count). Prior work: Schreyer et al. 2017 (autoencoders on ERP journal entries); Gronewald et al. 2026 (benchmark on this exact ledger). |
| B. Baseline | The rule based JET the ledger was built around, given a fair chance: two orderings of its exception list (file order, and largest amount first), claim tested against the stronger. kNN added as a strong non deep reference. |
| C. Replication anchor | Reproduce the benchmark's published numbers on the same ledger: AE-emb P@100 about 0.40 (seed range 0.19 to 0.64) and kNN P@1000 of 0.215. Any gap gets investigated and reported. |
| D. Perturbation study | Robustness probe (the guide's typical Industry fit): distribution shift over time. Train on fiscal year 1, score fiscal year 2, as a model built last year would be used this year. Backup option: sensitivity sweep of latent size (2, 4, 8, 16, 32). |
| E. Analysis and outlook | Recall per anomaly type, type coverage, fair share type recall and first hit rank, so a high hit count cannot hide types that are never found. Expected weak spots from the benchmark: delayed entries, weekend postings, cross linked clearings. |

## 4. Proxy fit (my original question to the class)

| Aspect | Real setting (insurance and financial control testing) | Proxy ledger | Match |
|---|---|---|---|
| Procedure | Rule based test procedures, human review of exceptions | Built for journal entry testing under ISA 240, with the four standard JET rules | Strong |
| Data structure | Double entry postings with accounts, users, dates, amounts | Same, 19 fields per posting line | Strong |
| Anomaly rate | Rare | 0.83 percent of entries | Strong |
| Constraint | Reviewer time | Evaluated at a fixed review budget | Strong |
| Industry | Insurance and financial services | Fictional trading company (gardening tools) | Weak |
| Realism | Real postings | Synthetic, generator conventions (for example a user change marks some anomalies) | Weak |

Position: the claim is about the test procedure (rules versus a learned ranking on journal entries), not about insurance specifically, and the procedure is what transfers. The weak rows go into the report as limitations.

## 5. What is ready today

* Repository skeleton in the required layout (README with claim, report, src, experiments with wulver, demo).
* Working code for the data loader and features, the rule baseline, the autoencoder, the kNN reference, all metrics, and a summary table.
* Metric code checked against the worked example in the benchmark paper.
* Wulver job array script (5 seeds), to be finalized with the course account.
* Whole pipeline tested end to end on a small mock file with the real schema.
* Next step: run on the real ledger (download in progress) and bring first baseline numbers.

## 6. Timeline (adjust to the Milestone 3 due date)

| Week of | Work | Component |
|---|---|---|
| Nov 9 | Data exploration, rule baseline numbers, push repo | B |
| Nov 16 | Single seed autoencoder, replication against benchmark numbers | A, C |
| Nov 23 | Wulver 5 seed array, kNN reference | A, C |
| Nov 30 | Fiscal year shift probe on Wulver | D |
| Dec 7 | Per type analysis, demo notebook, report and video | E |

## 7. Risks and how I handle them

* **Seed instability.** The benchmark saw AE-emb P@100 range from 0.19 to 0.64 across seeds. I run 5 seeds and report mean and spread.
* **The claim may fail.** The guide says a carefully established "no" is a good outcome; I report it as found.
* **Some anomaly types are out of reach for row level models.** I report them per type rather than hide them in an average.
* **Label leakage.** The rule columns are kept out of model features; the baseline uses them, the model does not.

## 8. Questions for Professor Akshay

1. Is this synthetic public ledger acceptable as the proxy for my work setting, given the fit table above?
2. Is the rule based JET with an amount tiebreak a fair stand in for "the system currently in use"?
3. For component C, should I reproduce the benchmark's numbers on this ledger, or use the Industry substitution "match or beat the current system"?
4. For component D, fiscal year shift probe or latent size sensitivity sweep?
5. Is a budget of 1,000 entries (about 1 percent) a reasonable X, or would you prefer 100?
6. Individual project or should I join a group? (Happy to team up with anyone in finance, audit or anomaly detection.)
