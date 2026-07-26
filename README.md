# AML Suspicious Activity Detection Agent

A query-driven agent that detects suspicious/money-laundering patterns in
transaction data. A user asks a natural-language question, the agent decides
which analysis tools to run (not a fixed pipeline), executes them, and
returns flagged transactions/entities with a risk level and a plain-English
explanation.

Built for the Societe Generale VIT Campus Hackathon.

## Architecture

```
User Query (Streamlit UI)
        |
        v
Intent Parser (Groq LLM)      -> structured {intent, filters, pattern_type}
        |
        v
Planner (Groq LLM)             -> decides which tools to call, in what order
        |
        v
Tool Registry (pure Python, deterministic)
    - feature_engineering_tool
    - anomaly_detection_tool   (Isolation Forest)
    - risk_classifier_tool
    - single_entity_lookup_tool
    - eda_tool
        |
        v
Explainer (Groq LLM)            -> turns numeric results into plain English
        |
        v
Streamlit UI                    -> tables, charts, risk levels
```

## Dataset

**IBM Transactions for Anti Money Laundering (AML)** — Kaggle:
`ealtman2019/ibm-transactions-for-anti-money-laundering-aml`

We use the **HI-Small** variant (High Illicit ratio, Small size): enough
positive laundering examples to train on, small enough to iterate on
quickly. Labeled column: `Is Laundering`.

## Setup

### 1. Clone and install dependencies

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure API keys

Copy `.env.example` to `.env` and fill in your real keys:

```bash
cp .env.example .env
```

- **Groq API key**: console.groq.com -> API Keys -> Create API Key
- **Kaggle credentials**: kaggle.com -> Settings -> API -> Create New Token
  (gives you a `kaggle.json` with your username + key — put those values in `.env`)

### 3. Download the dataset

```bash
python src/data_loader.py
```

This downloads the dataset from Kaggle into `data/` (gitignored) and prints
a summary (shape, columns, laundering rate) so you can confirm it worked.

### 4. Run the app (once we build it)

```bash
streamlit run app.py
```

## Project structure

```
aml-agent/
├── .env.example          # template for API keys
├── .gitignore
├── requirements.txt
├── README.md
├── data/                  # downloaded dataset (gitignored)
├── notebooks/             # exploration / experimentation
├── src/
│   ├── data_loader.py     # downloads + loads the dataset
│   ├── features.py        # feature engineering (rolling sums, velocity, etc.)
│   ├── tools/             # each tool the agent can call
│   └── agent/             # intent parser, planner, explainer
└── app.py                 # Streamlit front-end
```

## Status / next steps

- [x] Project scaffolding
- [x] Dataset download script
- [ ] Exploratory data analysis on HI-Small
- [ ] Feature engineering (structuring, velocity, rapid cash-out flags)
- [ ] Isolation Forest anomaly model
- [ ] Optional supervised classifier (Random Forest) for precision/recall metrics
- [ ] Tool registry with JSON schemas
- [ ] Agent loop (intent parser -> planner -> executor -> explainer)
- [ ] Streamlit UI
- [ ] Demo video + architecture diagram for submission
