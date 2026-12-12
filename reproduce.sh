#!/usr/bin/env bash
# Reproduce every number in the README. Needs work/depression_experiences.csv (not in this repository)
# and the Claude Code CLI signed in with a Claude subscription. Safe to re-run: finished steps are skipped.
set -euo pipefail
cd "$(dirname "$0")"

python pipeline/make_top30.py                            # nearest HiTOP-SR items (needs sentence-transformers)
python pipeline/run_pipeline.py                          # steps 1 to 4 -> work/runs/sonnet_low/
python pipeline/run_pipeline.py --run-name sonnet_low_run2   # repeat run

python pipeline/summarize_run.py work/runs/sonnet_low
python pipeline/compare_runs.py work/runs/sonnet_low work/runs/sonnet_low_run2
python pipeline/summarize_rating.py work/runs/sonnet_low \
    work/rating/partial_check_ratings.csv work/rating/partial_check_ratings_life.csv
