"""Builds the Milestone 3 report: report/report.html and report/report.pdf.

    python report/build_report.py --repo https://github.com/<user>/<repo> --video <video link>

Needs: pip install playwright && python -m playwright install chromium (for the PDF step).
"""
from __future__ import annotations

import argparse
import base64
from pathlib import Path

HERE = Path(__file__).resolve().parent


def img(name):
    data = base64.b64encode((HERE / "figures" / name).read_bytes()).decode()
    return f'<img src="data:image/png;base64,{data}" alt="{name}">'


def build(repo: str, video: str) -> str:
    repo_html = f'<a href="{repo}">{repo}</a>' if repo else '<span class="todo">add repository link</span>'
    video_html = f'<a href="{video}">{video}</a>' if video else '<span class="todo">add video link</span>'
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>AI enabled journal entry testing</title>
<style>
@page {{ size: Letter; margin: 0.8in 0.85in; }}
body {{ font-family: "DejaVu Serif", Georgia, serif; font-size: 10.5pt; line-height: 1.42; color: #191919; }}
h1 {{ font-size: 18pt; margin: 0 0 4pt; line-height: 1.2; }}
h2 {{ font-size: 13pt; margin: 18pt 0 6pt; border-bottom: 1px solid #ccc; padding-bottom: 2pt; break-after: avoid; }}
h3 {{ font-size: 11pt; margin: 12pt 0 4pt; break-after: avoid; }}
p {{ margin: 0 0 7pt; text-align: justify; }}
.meta {{ font-family: "DejaVu Sans", Arial, sans-serif; font-size: 9.5pt; color: #444; margin-bottom: 10pt; }}
.links {{ font-family: "DejaVu Sans", Arial, sans-serif; font-size: 9.5pt; border: 1px solid #ccc; padding: 7pt 9pt; margin: 8pt 0 12pt; background: #f7f7f7; }}
.claim {{ border-left: 3px solid #257de0; padding: 5pt 10pt; margin: 8pt 0 10pt; background: #f3f7fd; font-style: italic; }}
.verdict {{ border-left: 3px solid #f47230; padding: 5pt 10pt; margin: 8pt 0 10pt; background: #fdf5f0; }}
table {{ border-collapse: collapse; width: 100%; margin: 6pt 0 10pt; font-family: "DejaVu Sans", Arial, sans-serif; font-size: 8.6pt; break-inside: avoid; }}
th, td {{ border-bottom: 1px solid #ddd; padding: 3pt 5pt; text-align: right; vertical-align: top; }}
th:first-child, td:first-child {{ text-align: left; }}
th {{ border-bottom: 1.5px solid #888; background: #fafafa; }}
.cap {{ font-family: "DejaVu Sans", Arial, sans-serif; font-size: 8.4pt; color: #555; margin: -4pt 0 10pt; }}
figure {{ margin: 8pt 0 4pt; break-inside: avoid; text-align: center; }}
figure img {{ max-width: 100%; }}
figure.small img {{ max-width: 88%; }}
code {{ font-family: "DejaVu Sans Mono", monospace; font-size: 8.8pt; }}
ul {{ margin: 0 0 7pt 16pt; padding: 0; }} li {{ margin-bottom: 3pt; }}
.todo {{ color: #b00; font-weight: bold; }}
.refs p {{ font-size: 9pt; text-align: left; margin-bottom: 4pt; }}
.b {{ font-weight: bold; }}
</style></head><body>

<h1>AI enabled journal entry testing: does a deep autoencoder beat the rules?</h1>
<div class="meta">Muhammad Abdullah Riaz (mr2262) · DS 677 Deep Learning, Fall 2026, NJIT · Industry Application track · Individual project · Milestone 3 report</div>
<div class="links"><b>Repository:</b> {repo_html}<br><b>Video presentation:</b> {video_html}</div>

<p><b>Summary.</b> Auditors are required to test journal entries for fraud and error, and in practice they do it
with fixed rules that return long exception lists. I tested whether an autoencoder with learned embeddings for
accounts and users, trained without labels, puts more real anomalies into the slice of entries an auditor can
review than a rule based journal entry test. On a labeled public ledger of 102,429 journal entries, it does not:
at a budget of 1,000 entries the rules find 245 anomalies and the autoencoder 137 on average over five seeds
(range 125 to 149). The claim fails. The autoencoder is still useful in specific places: it finds 92% of the
payments rerouted to a rarely used bank account, a scheme the rules catch 3% of, and inside the high amount and
high cash rule lists it orders entries better than the rules do. A robustness probe shows that a model trained
on the previous fiscal year loses a further third of its top 100 precision.</p>

<h2>A. Model and Claim</h2>

<h3>The industry problem</h3>
<p>Journal entry testing (JET) is a required audit procedure (ISA 240 asks auditors to test journal entries for
management override). In my work with insurance and financial data, control tests like this are written as fixed
rules, and every flagged item is reviewed by a person. Typical JET rules flag entries with very high amounts,
large cash postings, late entry, or posting on weekends and outside working hours. The rules catch known
patterns, but most flagged entries are normal, and reviewer time is the real constraint.</p>

<h3>Data</h3>
<p>Work data cannot be shared, so I use the DIB General Ledger Data (Gronewald, Stephan, Rombach and Fettke,
2026; CC BY 4.0), a synthetic general ledger of a fictional trading company: 256,232 posting lines in 102,429
journal entries across fiscal years 2023 and 2024, 25 accounts and 6 users. 850 entries (0.83%) are labeled
anomalies of eight types: M1 high amount (120), M2 high cash disbursement (60), M3 delayed entry (120), M4 very
delayed entry (120), M5 non working hours (100), M6 weekend (250), M7 shadow bank account (60) and M8 cross linked
clearing (20). The ledger also ships precomputed JET rule columns. Six of the eight anomaly types were injected
into exactly those rule populations, so, following the data paper, the rule columns are <b>excluded from the model
inputs</b> and used only by the baseline. Labels are never used for training; they only score the rankings.</p>

<h3>Architecture</h3>
<p>The model is an autoencoder with entity embeddings (AE-emb), following the detector of the same name in the
benchmark by Gronewald, Scherer and Mehdiyev (2026, Table 4). Each posting line is encoded as:</p>
<ul>
<li><b>10 standardized numeric inputs:</b> log absolute amount, tax rate, entry lag (entry date minus posting date, days),
document lag, hour of entry and weekday as sine and cosine pairs, a flag for a cleared reference, and the number of lines in the entry.</li>
<li><b>5 categorical inputs with learned embeddings:</b> account (22 values after grouping values seen fewer than 5 times, dimension 10),
contra account (the account of the largest opposite side line, 19 values, dimension 10), user (dimension 4), debit or credit (2) and tax code (2).</li>
</ul>
<p>The concatenated input passes through an encoder of 64, 32 and 8 units with LeakyReLU (slope 0.01) and a
symmetric decoder. Two kinds of output heads rebuild the input: one squared error head for the numeric block and
one softmax cross entropy head per categorical field. Training uses Adam (learning rate 10<sup>&minus;3</sup>),
batch size 256 and 30 epochs, the setting the benchmark uses on this ledger. The anomaly score of a line is its
total reconstruction loss; an entry is scored by its worst line. Because the loss is a sum over fields, the field
with the largest loss gives a <b>reason</b> for each flag, which the demo shows. Training takes about 80 seconds
on a laptop CPU.</p>

<h3>Relation to prior work</h3>
<p>Schreyer et al. (2017) introduced deep autoencoders for anomaly detection in large scale ERP journal entries,
using one hot encoded categorical attributes and reconstruction error as the score. Entity embeddings (Guo and
Berkhahn, 2016) replace wide one hot vectors with small learned dense vectors, which suits high cardinality
fields such as accounts and users. Gronewald, Scherer and Mehdiyev (2026) benchmarked classical detectors (IF,
LOF, kNN, HBOS, ECOD, PCA) and autoencoders on this ledger under a fixed review budget, and argued that a
detector should be judged by how many anomaly types it reaches within that budget, not by hit counts alone. They
also observed that plain autoencoders mostly score rarity, and that adding embeddings helped. This project takes
that model into the industry question that matters to an audit team: does it beat the rules they already run?</p>

<h3>Approved claim (Milestone 2 meeting, November 8, 2026)</h3>
<div class="claim">"We claim that an autoencoder with learned account and user embeddings places more labeled
anomalous journal entries among the first 1,000 entries an auditor reviews (P@1000, mean over 5 seeds) than a
rule based journal entry test, and we will test it against the four rule JET baseline on the DIB General Ledger
Data (Gronewald et al., 2026)."</div>
<p><b>Metrics.</b> P@k is the share of the first k reviewed entries that are labeled anomalies. FSR@k (fair share
type recall, from the benchmark) credits each anomaly type only up to its fair share of the budget, so a list
that piles all its hits onto one type cannot score well. TC@k counts how many of the 8 types appear at least once
in the first k entries. Ties in score are broken by file order, as in the benchmark.</p>

<h2>B. Baseline</h2>
<p>The baseline is the system an audit team runs today: four classic JET rules, using the ledger's own rule
definitions. J1 flags the 1,000 highest amount postings of each fiscal year, J2 cash postings above EUR 1,500,
J3 delayed entries (entered 10 or more days after the posting date) and J4 weekend or non working hour postings.
Table 1 shows each rule on its own.</p>
<table>
<tr><th>Rule</th><th>Entries flagged</th><th>Anomalies among them</th><th>Precision</th></tr>
<tr><td>J1 top amounts per fiscal year</td><td>2,000</td><td>196</td><td>0.098</td></tr>
<tr><td>J2 high cash</td><td>402</td><td>190</td><td>0.473</td></tr>
<tr><td>J3 delayed entry</td><td>8,207</td><td>310</td><td>0.038</td></tr>
<tr><td>J4 weekend or non working hours</td><td>16,493</td><td>415</td><td>0.025</td></tr>
<tr><td>Any rule</td><td>24,183</td><td>798</td><td>0.033</td></tr>
</table>
<div class="cap">Table 1. The four JET rules on the 102,429 entries. 798 of the 850 anomalies sit inside some rule population; 52 sit outside all of them.</div>
<p><b>Giving the baseline a fair chance.</b> An exception list of 24,183 entries has no natural order, so I rank
entries by the number of rules they trip and test two tie breaks: file order (what an unsorted exception report
gives) and largest absolute amount first (what a sensible auditor would do). The claim is tested against the
<b>stronger</b> of the two. This baseline is strong on purpose: it is what the model has to beat to be worth
deploying.</p>
<table>
<tr><th>Method</th><th>P@100</th><th>Hits in first 1,000</th><th>P@1000</th><th>FSR@1000</th><th>TC@1000</th><th>AP</th></tr>
<tr><td class="b">Rules, ties by amount (baseline)</td><td>0.47</td><td class="b">245</td><td class="b">0.245</td><td>0.263</td><td>7</td><td>0.150</td></tr>
<tr><td>Rules, ties in file order</td><td>0.49</td><td>110</td><td>0.110</td><td>0.114</td><td>7</td><td>0.092</td></tr>
<tr><td class="b">Embedding autoencoder, 5 seeds (mean ± SD)</td><td>0.162 ± 0.075</td><td class="b">137.4 ± 9.7</td><td class="b">0.137 ± 0.010</td><td>0.207 ± 0.010</td><td>6.0 ± 1.2</td><td>0.067 ± 0.011</td></tr>
<tr><td>kNN, project features (reference)</td><td>0.12</td><td>157</td><td>0.157</td><td>0.182</td><td>5</td><td>0.097</td></tr>
<tr><td>kNN, benchmark encoding (reference)</td><td>0.22</td><td>237</td><td>0.237</td><td>0.302</td><td>7</td><td>0.146</td></tr>
<tr><td>Random order (expected)</td><td>0.008</td><td>8.3</td><td>0.008</td><td></td><td></td><td>0.008</td></tr>
</table>
<div class="cap">Table 2. Claim experiment on the whole ledger. The autoencoder's five seeds gave 138, 131, 125, 149 and 144 hits in the first 1,000 entries. kNN is deterministic (one run).</div>
<figure>{img("fig1_hits_vs_budget.png")}</figure>
<div class="cap">Figure 1. Anomalies found as an auditor works down each ranked list. The rule list with the amount tie break leads up to about 1,000 entries and then flattens, because its 24,183 flagged entries contain only 798 anomalies and the remaining ones sit far down the list.</div>

<h2>C. Replication Anchor</h2>
<p>The Industry track allows the anchor to become "match or beat the current system"; I did both that (Section B)
and a replication against the published benchmark on the same ledger, which gives a stricter check of my
pipeline.</p>
<table>
<tr><th>Quantity</th><th>Published</th><th>This project</th><th>Status</th></tr>
<tr><td>Entries, anomalies, counts per type (data paper)</td><td>102,429 · 850 · 120/60/120/120/100/250/60/20</td><td>identical</td><td>Exact</td></tr>
<tr><td>Precision of the J4 weekend or non working hour population (benchmark, Sec. 5.3)</td><td>0.025</td><td>0.025</td><td>Exact</td></tr>
<tr><td>kNN P@1000 (benchmark Table 6)</td><td>0.215</td><td>0.157 (project features) · 0.237 (benchmark encoding)</td><td>Close with benchmark encoding</td></tr>
<tr><td>kNN FSR@1000 (Table 6)</td><td>0.301</td><td>0.182 · 0.302</td><td>Matches with benchmark encoding</td></tr>
<tr><td>kNN TC@1000 (Table 6)</td><td>6</td><td>5 · 7</td><td>Within one type</td></tr>
<tr><td>kNN P@100 (Table 5a)</td><td>0.17</td><td>0.12 · 0.22</td><td>Within 0.05</td></tr>
<tr><td>AE-emb P@100 (Table 5a), seeds 0.19, 0.37, 0.64</td><td>0.40 (SD 0.23)</td><td>0.162 (SD 0.075), seeds 0.09 to 0.26</td><td>Lower, not reproduced</td></tr>
<tr><td>Best detector, P@100 inside the J4 population (Sec. 5.3)</td><td>0.23</td><td>autoencoder 0.23 (mean) · kNN benchmark encoding 0.31</td><td>Matches</td></tr>
</table>
<div class="cap">Table 3. Replication against Gronewald, Stephan, Rombach and Fettke (2026) and Gronewald, Scherer and Mehdiyev (2026).</div>
<p><b>The kNN gap, investigated.</b> With my own feature set, kNN reached P@1000 = 0.157, well below the
published 0.215. The benchmark's kNN input (its E_base encoding) uses only standardized amount and a timing
feature as numbers, plus one hot tax code, user and account, and the contra account as a log frequency plus one
hot of its 20 most frequent values. I rebuilt that encoding (<code>knn_paper_encoding</code> in
<code>src/jet/knn.py</code>). The gap closed: P@1000 rose to 0.237 and FSR@1000 to 0.302 against the published
0.301. The cause is that my extra numeric inputs (hour and weekday cycles, document lag, line count) dilute the
distance, so the nearest neighbours stop reflecting amount and timing. The remaining difference of +0.022 in
P@1000 is plausibly due to details the paper only gives in its supplementary mapping table (exact scaling, which
timing field), and to the fact that kNN breaks ties in distance by file order.</p>
<p><b>The AE-emb gap, not closed.</b> My autoencoder's P@100 is 0.162 against a published 0.40. Two things make
the published value hard to hit: it is a mean of three seeds with a standard deviation of 0.23 (one seed alone
reached 0.64), and the paper does not name the five embedded fields or list the numeric inputs on this ledger.
My embedding sizes (10, 10, 4, 2, 2) also differ from the published (10, 10, 1, 1, 1). What does reproduce is the
behaviour the paper describes: inside the J4 population the autoencoder's top 100 has the same precision as the
paper's best detector (0.23), and the entries it ranks highest outside the rule populations are mostly
legitimate but rare (for seed 0, 73 of the 77 such entries in its top 100). I report the AE-emb P@100 as not reproduced rather than tuning it to match.</p>

<h2>D. Perturbation Study</h2>
<p><b>Choice and question.</b> At the Milestone 2 meeting I selected a robustness probe under distribution shift
over time, the typical fit for the Industry track. The question: in production an audit firm would train the
model on last year's books and use it on this year's. How much does that cost compared with fitting on the year
under audit?</p>
<p><b>Setup: one controlled change.</b> The evaluation set is fixed: the 51,365 entries of fiscal year 2024
(427 anomalies). Only the training period changes:</p>
<ul>
<li><b>In period:</b> the model is fitted on fiscal year 2024 and scores fiscal year 2024 (how the claim experiment works).</li>
<li><b>Shifted:</b> the model is fitted on fiscal year 2023 only, including the feature scaling and the category
vocabularies, then scores fiscal year 2024. (Fewer than 0.01% of 2024 values were unseen in 2023, so the
shift is in the patterns, not in new categories.)</li>
</ul>
<p>Architecture, features, epochs and evaluation are identical, and each condition runs with five seeds. Budgets
are scaled to the half size ledger: k = 100 and k = 500 (about 1%). The rule baseline on fiscal year 2024 is the
reference line. The ten runs are a SLURM job array on Wulver, one configuration per task
(<code>experiments/wulver/perturb_fy.sbatch</code>, logs in <code>experiments/wulver/logs/</code>).</p>
<table>
<tr><th>Condition (FY2024 entries)</th><th>P@100</th><th>Hits in first 500</th><th>P@500</th><th>FSR@500</th><th>TC@500</th><th>AP</th></tr>
<tr><td>Trained on FY2024 (in period)</td><td>0.298 ± 0.085</td><td>77.6 ± 26.1</td><td>0.155 ± 0.052</td><td>0.227 ± 0.068</td><td>6.0 ± 0.7</td><td>0.089 ± 0.033</td></tr>
<tr><td>Trained on FY2023 (shifted)</td><td>0.200 ± 0.089</td><td>64.8 ± 5.9</td><td>0.130 ± 0.012</td><td>0.202 ± 0.013</td><td>4.4 ± 0.5</td><td>0.071 ± 0.015</td></tr>
<tr><td>Rules on FY2024 (reference)</td><td>0.43</td><td>121</td><td>0.242</td><td>0.252</td><td>6</td><td>0.152</td></tr>
</table>
<div class="cap">Table 4. Perturbation study, mean ± SD over five seeds.</div>
<figure>{img("fig3_perturbation.png")}</figure>
<div class="cap">Figure 2. Training on the previous year lowers precision and type coverage, but makes results more stable across seeds. Dots are single seeds; error bars are one SD; the dashed line is the rule baseline.</div>
<figure class="small">{img("fig4_perturbation_per_type.png")}</figure>
<div class="cap">Figure 3. Recall per anomaly type within the first 500 FY2024 entries (mean of five seeds).</div>
<p><b>Results.</b> Under the shift, top 100 precision falls by a third (0.298 to 0.200), P@500 falls from 0.155 to
0.130, and type coverage drops from 6.0 to 4.4 of 8 types. The degradation is not uniform: very delayed entries
(M4: 0.14 to 0.03) and high cash disbursements (M2: 0.11 to 0.03) are lost, while the shadow bank account scheme
(M7) is found even more reliably (0.89 to 1.00) because a never seen bank account stays unusual whichever year
trained the model. The shifted model is also more stable across seeds (SD of P@500 0.012 against 0.052). A
plausible reading: the in period model also trains on the 2024 anomalies themselves, which helps some seeds
memorise their oddity and pushes others to absorb it, while a model that never saw them behaves consistently.
In both conditions the model stays below the rules.</p>

<h2>E. Analysis and Outlook</h2>
<div class="verdict"><b>Verdict: the claim fails.</b> At a review budget of 1,000 entries the autoencoder finds
137.4 ± 9.7 labeled anomalies against 245 for the rule based test (P@1000 0.137 against 0.245). Every one of the
five seeds is below the baseline, the gap (about 108 entries) is more than ten seed standard deviations, and the
rules also win on FSR@1000 (0.263 against 0.207) and type coverage (7 against 6). The autoencoder only beats the
weaker rule ordering with file order ties (110 hits).</div>
<p><b>Why the rules win here.</b> The ledger's anomalies were injected inside the rule populations: the high
amount and high cash rules put 98% of M1 and 70% of M2 into the rule list's first 1,000 entries. A model that never sees the rule columns
has to rediscover those patterns from raw fields, and an unsupervised reconstruction score measures rarity,
which is not the same as suspicion. Figure 1 shows the effect: the autoencoder's curve rises quickly at first and
then grows slowly, because its list fills with legitimate entries that touch rarely used accounts.</p>
<figure class="small">{img("fig2_recall_per_type.png")}</figure>
<div class="cap">Figure 4. Recall per anomaly type within the first 1,000 entries (autoencoder: mean of five seeds).</div>
<p><b>Where the model breaks and where it helps.</b></p>
<ul>
<li><b>Blind spots:</b> delayed entries (M3, 0.02), weekend postings (M6, 0.00) and cross linked clearings (M8,
0.01). M3 and M6 look like normal entries apart from a date the rules already test; M8 is relational (a
clearing that points at the wrong document), which no single row model can see. The benchmark reports the same
three blind spots for every unsupervised detector.</li>
<li><b>Strength the rules lack:</b> payments rerouted to a rarely used bank account (M7): 0.92 for the
autoencoder against 0.03 for the rules, with "account" or "contra account" as the reason.</li>
<li><b>Better ordering inside some rule lists:</b> ranking each rule population by the autoencoder score gives a
top 100 precision of 0.60 inside the high amount list (rules 0.47) and 0.84 inside the high cash list (rules
0.64), but worse results inside the delayed (0.18 against 0.26) and weekend lists (0.23 against 0.41).</li>
<li><b>Instability:</b> top 100 precision ranged from 0.09 to 0.26 across seeds, and the budget needed to see all
eight types ranged from 455 to 10,344 entries. A single seed is not enough to judge this model.</li>
<li><b>Time shift:</b> trained on last year, the model loses delayed and high cash anomalies (Section D).</li>
</ul>
<p><b>Limitations.</b> The data is a synthetic proxy of one trading company, not insurance data, and its
anomalies were designed around the same rules used as the baseline, which favours the rules. Results on real
ledgers, where fraud is not built to match the tests, could differ in either direction.</p>
<p><b>Outlook.</b> The evidence points away from replacing the rules and toward combining them:</p>
<ul>
<li><b>Hybrid review list:</b> keep the rule list and add the autoencoder's top entries outside the rule
populations, where it catches schemes like M7 that no rule targets. The next test is whether this raises type
coverage at the same budget.</li>
<li><b>Relational models:</b> M8 needs links between documents; a graph neural network over clearing
references is the natural next model. The benchmark's relational diagnostic placed all 20 M8 entries within the
first 1,000.</li>
<li><b>Learning from reviewers:</b> each reviewed entry is a free label; semi supervised training that updates
the ranking as auditors work could close much of the gap to the rules.</li>
<li><b>Novel applications:</b> the same per field reconstruction reasons apply to continuous control monitoring,
insurance claims and payment review, and vendor master data changes, where new account and payee combinations
(the M7 pattern) are exactly what investigators look for.</li>
</ul>

<h2>Reproducibility</h2>
<p>All code is in the repository (<code>src/jet/</code>; experiments in <code>experiments/</code>; per run results in
<code>experiments/results/</code>). <code>python experiments/run.py --method ae_emb --seed 0</code> reproduces one claim run,
<code>experiments/perturb_fy.py</code> the perturbation study, and <code>experiments/summarize_all.py</code> every table. The
self contained demo notebook <code>demo/demo.ipynb</code> walks through input, rules, features, training, the
ranked review list with reasons, and the comparison. The data is not committed; <code>data/raw/README.md</code> gives the
download step.</p>

<h2>References</h2>
<div class="refs">
<p>Gronewald, J., Stephan, S., Rombach, A., and Fettke, P. (2026). Generating synthetic journal entries for audit analytics: method and dataset. <i>Data in Brief</i>. https://doi.org/10.1016/j.dib.2026.113257. Dataset: https://doi.org/10.5281/zenodo.22014653</p>
<p>Gronewald, J., Scherer, M., and Mehdiyev, N. (2026). Machine learning for journal entry testing: a type aware evaluation of anomaly detectors under a review budget. arXiv:2610.06133.</p>
<p>Schreyer, M., Sattarov, T., Borth, D., Dengel, A., and Reimer, B. (2017). Detection of anomalies in large scale accounting data using deep autoencoder networks. arXiv:1709.05254.</p>
<p>Guo, C., and Berkhahn, F. (2016). Entity embeddings of categorical variables. arXiv:1604.06737.</p>
<p>International Auditing and Assurance Standards Board. ISA 240, The auditor's responsibilities relating to fraud in an audit of financial statements.</p>
</div>
</body></html>"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="")
    ap.add_argument("--video", default="")
    args = ap.parse_args()
    html = build(args.repo, args.video)
    (HERE / "report.html").write_text(html, encoding="utf-8")
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            b = p.chromium.launch()
            pg = b.new_page()
            pg.goto((HERE / "report.html").as_uri())
            pg.pdf(path=str(HERE / "report.pdf"), format="Letter", print_background=True,
                   display_header_footer=True, header_template="<span></span>",
                   footer_template='<div style="font-size:8px;width:100%;text-align:center;color:#777">'
                                   '<span class="pageNumber"></span> / <span class="totalPages"></span></div>')
            b.close()
        print("wrote report/report.html and report/report.pdf")
    except ImportError:
        print("wrote report/report.html (install playwright to make the PDF)")
