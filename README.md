# CogniStream

CogniStream is an interactive dashboard for exploring developer
work-session patterns, reported focus, interruptions, and context
switches.

## Features

- Reproducible synthetic demonstration data.
- CSV upload and data validation.
- Interactive date, team, and task filters.
- Executive KPIs and task comparisons.
- Day-and-hour heatmap and score distribution.
- Aggregated workload-signal charts.
- Illustrative scenario explorer.
- Data-quality and methodology page.
- Automated unit tests.

## Run

Install dependencies:

    pip install -r requirements.txt

Run tests:

    python -m unittest -v test_data_utils.py

Start the dashboard:

    streamlit run app.py

## Data

The default dataset is synthetic. See the dashboard's methodology tab
for the required CSV schema and validation rules.

Timestamps are interpreted and displayed in UTC.

## Limitations

The flow index is an illustrative composite score, not a validated
measure of psychological flow or cognitive load. It must not be used
for clinical assessment, employee ranking, or employment decisions.

Minimum group sizes are basic safeguards and do not guarantee anonymity.
