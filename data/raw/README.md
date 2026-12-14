# Getting the data (one manual step)

1. Open https://doi.org/10.5281/zenodo.22014653 (DIB General Ledger Data, Zenodo, CC BY 4.0).
2. Download `journal_entries_4203.csv`.
3. Save it in this folder, so the path is `data/raw/journal_entries_4203.csv`.
4. From the project root run `python experiments/explore_data.py` to confirm it loads.

Expected: about 256,000 posting lines in about 102,000 journal entries, 850 anomalous
entries (0.83 percent) across eight markings.

The CSV is ignored by git on purpose. The course rule is to never commit proprietary or
sensitive data; this data is public, but keeping data out of the repo is the safe habit.

Citation: Gronewald, J., Stephan, S., Rombach, A., and Fettke, P. (2026). DIB General Ledger Data.
Zenodo. https://doi.org/10.5281/zenodo.22014653. Data paper: https://doi.org/10.1016/j.dib.2026.113257
