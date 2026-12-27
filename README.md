# Customer Churn Forecaster

**Which fictional customers should a retention team contact first—and how many observed churners remain below the outreach cutoff?**

This standalone Streamlit project compares **top 5% and top 15% outreach** on the same final labeled month. It links a cohort heatmap to a ranked outreach list, explains selected customers, and reports precision, recall, and lift without claiming prevented churn.

![Populated Customer Churn Forecaster dashboard](assets/screenshots/dashboard.png)


![Analytical workflow](assets/screenshots/02_analytical_workflow.png)

*Analytical workflow: representative analytical results from the application.*
## Guided experiment

1. Open the app directly to the populated dashboard.
2. Select **Open guided experiment**.
3. Compare seats, selected churners, precision, recall, lift, and churners below the cutoff.
4. Change capacity or select a cohort and customer. Scores stay fixed unless **Generate fixed sample** is explicitly chosen.
5. Export the final-month ranking as CSV and reproducible settings as JSON.

![Guided top 5% versus top 15% experiment](assets/screenshots/experiment.png)

### Reproducible default findings

Seed **42**, **2,000** fictional customers over 18 months, logistic regression, final labeled month **2025-05**:

| Capacity | Eligible | Seats | Selected churners | Precision | Recall | Lift | Below cutoff |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5% | 1,066 | 54 | 4 of 36 | 7.41% | 11.11% | 2.19× | 32 |
| 15% | 1,066 | 160 | 11 of 36 | 6.88% | 30.56% | 2.04× | 25 |

Moving from 5% to 15% adds **106 outreach seats** and finds **7 additional observed churners**. This measures ranking quality, not campaign response or prevented churn.

## Workflow

```mermaid
flowchart LR
    A[Inputs<br/>seed · customers · capacity] --> B[Preparation<br/>t features → t+1 label]
    B --> C[Analysis<br/>cohort heatmap ↔ ranked outreach]
    C --> D[Evaluation<br/>gains · precision · recall · lift]
    D --> E[Compare<br/>5% vs 15% · CSV/JSON]
    E -. capacity only; fixed predictions .-> A
```

Every workflow step exposes records, transformations, calculations, or measured results. A keyboard-accessible case-study dialog explains the executive summary, problem, data, method, current results, limitations, and guided experiment.

## Setup

Requires **Python 3.11**, CPU only. Runtime uses no network, keys, external fonts, or remote tiles. Direct dependencies are pinned in `requirements.txt`; development tools are in `requirements-dev.txt`.

### Windows PowerShell

```powershell
cd customer-churn-forecaster
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`.

### Linux / macOS Bash

```bash
cd customer-churn-forecaster
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m streamlit run app.py
```

## Verification

From the project root with the environment activated:

```bash
python -m pip check
python -m pytest -q
python -m ruff check .
jupyter execute --inplace notebooks/exploratory_analysis.ipynb
```

PowerShell uses the same commands after activation. The notebook begins with documented working-directory setup and imports the same local functions as the app. Tests cover reproducibility, censoring, feature-before-label ordering, post-exit records, no-positive months, independent lift calculations, baselines, ranking, reset, exports, and Streamlit interactions.

## Project guide

```text
customer-churn-forecaster/
├── app.py                         # Streamlit workflow and native accessible dialog
├── .streamlit/config.toml         # Offline launch and navy/cyan theme
├── data/generate_data.py          # Customer histories, exits, labels, censoring
├── src/preprocessing.py           # Frozen train-only numeric transformation
├── src/model.py                   # Logistic, tree ensemble, score drivers
├── src/evaluation.py              # Gains, outreach, lift, stress scenario
├── src/visualization.py           # Plotly charts with table alternatives
├── src/workflow.py                # Defaults, ranking, filters, exports
├── notebooks/exploratory_analysis.ipynb
├── tests/                        # Unit and app interaction checks
├── docs/methodology.md            # Chronology, formulas, findings, limitations
├── docs/data_dictionary.md        # Fields, units, noise, and edge cases
└── assets/screenshots/            # Genuine app captures
```

To materialize the default monthly panel outside the app:

```bash
python -m data.generate_data --seed 42 --customers 2000 --output data/customer_months.csv
```

Generated CSVs and fitted artifacts are ignored; source generators remain tracked.

## Methodology and limitations

See [methodology](docs/methodology.md) for label construction, chronological validation, metric definitions, and the low-score-surge failure example. See the [data dictionary](docs/data_dictionary.md) for field-level definitions and generation assumptions.

The simulator contains no outreach response, causal uplift, protected attributes, external economic data, or deployment history. Real retention programs need causal and monetary analysis, privacy and fairness review, monitoring, contact policy constraints, and governance that this educational project does not provide.
