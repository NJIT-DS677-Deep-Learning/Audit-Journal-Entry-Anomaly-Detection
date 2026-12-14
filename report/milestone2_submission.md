# Milestone 2: everything to submit

Four deliverables, 5 points. Do them in this order.

## Deliverable 1: Canvas text box (2 points). Paste this.

> **Group:** Individual project. Professor Akshay approved a single person project at our Milestone 2 meeting.
>
> **Meeting:** Held online with Professor Akshay on Sunday, November 8, 2026. The claim statement and the perturbation study below were approved in that meeting.
>
> **Track:** Industry Application.
>
> **Approved claim statement:** "We claim that an autoencoder with learned account and user embeddings places more labeled anomalous journal entries among the first 1,000 entries an auditor reviews (P@1000, mean over 5 seeds) than a rule based journal entry test, and we will test it against the four rule JET baseline on the DIB General Ledger Data (Gronewald et al., 2026)."
>
> **Dataset:** DIB General Ledger Data (Zenodo, CC BY 4.0, https://doi.org/10.5281/zenodo.22014653), a labeled synthetic general ledger with 102,429 journal entries and 850 anomalous entries in eight anomaly types. Public proxy for financial control testing data that cannot be shared.
>
> **Perturbation study:** Robustness probe under distribution shift over time. Train on fiscal year 2023, score fiscal year 2024, and measure how P@1000 and per anomaly type recall degrade compared with training on the full ledger. Runs on Wulver in batch mode.
>
> **Work split:** As a single person project, I own all five components. Plan by week:
> * Nov 9: repository in the course organization, data exploration, rule baseline (B)
> * Nov 16: autoencoder runs and replication against the published benchmark numbers on this ledger (A, C)
> * Nov 23: 5 seed job array on Wulver, kNN reference detector (A, C)
> * Nov 30: fiscal year shift robustness probe on Wulver (D)
> * Dec 7: per type analysis, demo notebook, report and video (E)
>
> **Progress so far:** The pipeline already runs on the full ledger. First single seed results: the rule baseline finds 245 anomalies in the top 1,000 entries, the autoencoder 111, and a kNN reference 157. So the claim currently leans toward "no", which I will confirm or overturn over 5 seeds. The autoencoder does catch 98% of one anomaly type (payments to a rarely used bank account) that the rules almost entirely miss.

## Deliverable 2: GitHub user id (1 point)

Send this to Professor Akshay (Canvas message or the place he asked for):

> Hello Professor Akshay, my GitHub user id for the NJIT-DS677-Deep-Learning organization invitation is **YOUR_GITHUB_USERNAME**. Thank you, Muhammad Abdullah Riaz

## Deliverable 3: Repository with the approved claim at the top of the README (1 point)

The README in this folder already has the approved claim at the top. After the invitation arrives:

1. Accept the invitation (GitHub email or https://github.com/NJIT-DS677-Deep-Learning).
2. In that organization, click **New repository**. Suggested name: `jet-anomaly-detection`. Leave "Add a README" unchecked (you already have one).
3. In Anaconda Prompt:

```bash
cd %USERPROFILE%\Documents\DS677_JET_Project
git init
git add .
git commit -m "Project skeleton, approved claim, baseline and model code, first results"
git branch -M main
git remote add origin https://github.com/NJIT-DS677-Deep-Learning/jet-anomaly-detection.git
git push -u origin main
```

The data CSV is excluded by `.gitignore` automatically. Check on GitHub that `data/raw/journal_entries_4203.csv` is not there.

Remember the course rule: at least one meaningful commit per week.

## Deliverable 4: Wulver exploration report (1 point)

Follow `report/wulver_exploration.md`. It lists each step, the commands, and a report you finish with what you actually saw.

## Before you finish

* Read the Milestone 3 page, as the milestone asks, and note anything to raise with the instructor early.
* In both `.sbatch` files, replace `REPLACE_WITH_DS677_COURSE_ACCOUNT` with the course account from the Canvas Wulver page.
