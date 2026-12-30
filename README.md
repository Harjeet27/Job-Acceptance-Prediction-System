# Job Acceptance Prediction System

An educational Streamlit dashboard for aggregate placement analysis. The course dataset records placement as a proxy. Offer acceptance, dropout, interviews and employability tests are unavailable. Never use this project to rank people or make hiring decisions.

## Run locally

Use Python 3.12 on Windows. Obtain the authorized original HR_Job_Placement_Dataset.csv separately and put it beside train.py. The data and generated results are excluded. The pipeline verifies the original file checksum and expects 51,500 rows with 26 columns.

Double-click run.bat to create a virtual environment, install dependencies, train on first use and open the dashboard. Keep the serving window open. Repeated launches reuse a verified local instance. Use the printed loopback URL if the default port 8513 is busy.

For a manual rebuild and test from PowerShell in this folder, run

    python -m venv .venv
    .\.venv\Scripts\python -m pip install -r requirements-lock.txt
    .\.venv\Scripts\python train.py
    .\.venv\Scripts\python test_project.py
    .\.venv\Scripts\python test_launcher.py
    .\run.bat

## Method

prepare.py normalizes labels, removes duplicates and checks ranges. train.py excludes age, gender, outcome and ambiguous employment history from predictors. It checks predictor uniqueness before fitting preprocessing on training data only. Seed 42 stratifies the 50,000 distinct records into training, calibration, validation and test sets (60/10/10/20%). Validation average precision selects among logistic regression, random forest and gradient boosting. A separate sigmoid calibration step precedes held-out evaluation. See Model results for test accuracy, confusion counts, calibration and permutation importance.

## Optional local database

storage.py uses schema.sql to create placement_records in an empty local MySQL database. Set MYSQL_DATABASE, MYSQL_USER and MYSQL_PASSWORD privately in the process environment and optionally MYSQL_PORT (default 3306). Run .\.venv\Scripts\python storage.py once. Existing tables are never replaced. The automated SQL test uses in-memory SQLite. Keep all input and generated data private.
