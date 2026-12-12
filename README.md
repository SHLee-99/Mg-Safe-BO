# Safe Bayesian Optimization of Rare-Earth-Free Magnesium Alloys
Retrospective benchmark: can conservative safety filtering improve discovery of high-YS candidates with elongation >=10%? The actual result is negative for discovery efficiency: filtering reduces queries and failures but all campaigns stop early.

## Reproduce
Run in repository root using Python 3.13.5 (the tested interpreter). Either `conda env create -f environment.yml` then `conda activate advmi`, or create an isolated Python 3.13 environment and `python -m pip install -r requirements.txt`. Run `python run.py`. The output files are replaced. Original user-provided dataset is included for local reproduction; check redistribution terms before publishing. If excluded from public git, download the original CSV from the URL below into `data/raw/` without editing. No API key is needed. Package versions and seeds are pinned. Results are generated from input, not hard-coded. Timing fields vary by machine. README execution was verified in the provided Python runtime, not via a newly installed conda environment or remote clone.

Dataset: https://github.com/katrina-coder/Magnesium-alloys-database/blob/main/M-916%20-%20wt%25.csv
Raw CSV: 916 rows; 482 RF rows; 346 grouped candidates; 121 feasible; 5 meet the illustrative target. Max feasible grouped YS = 382 MPa. See DECISIONS.md for limitations.

## Results
- Random: 316.675 ± 49.429 MPa, 50% target hit, 21.8 violations, 34 queries.
- BO-UCB: 316.550 ± 12.437 MPa, 90% target hit, 23.85 violations, 34 queries.
- Safe-UCB: 226.667 ± 75.818 MPa (18/20 with feasible incumbent), 15% target hit, 3.35 violations, 5.65 queries; all 20 stopped, 16 immediately after initialization.
- Budget-penalized AF: 1.00, 1.2165, 0.7854 respectively. Non-attainment assigned 35 (budget+1) for this comparison; not an uncensored target-time estimate.
- Adaptive violations: Random 374/580, BO 415/580, Safe 5/13. Different sample sizes, so do not claim proven safety or compare raw failure counts in isolation.
- Curves report mean ± sample SD over available feasible incumbents, and carry forward stopped runs at later budget positions; separate coverage curve indicates undefined incumbents. The violation curve includes initial queries. No claim of statistical significance.

## Outputs
`results/pool.csv`: grouped frozen oracle (not passed to acquisition). `query_log.csv`: chronological queried labels, candidate ID, posterior summaries, fitted hyperparameters, elapsed time and lookup time. `query_log_with_inputs.csv`: joins inputs/source rows to the log. `runs.csv`: per-seed summary. `summary.csv`: aggregate results. `curves.csv`: per-budget position metrics. `safe_set_history.csv`: conservative candidate set and maximum LCB at each attempt. `figures/`: PNG and vector PDF plots. The script checks unique queries, shared starts, source matches, maximum budget and predicted safety bounds. Acquisition receives only X and labels returned by `Oracle.query`; the target and global feasible counts are not used in selection.
