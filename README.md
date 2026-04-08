# IPL AI Chatbot (FastAPI + Streamlit)

A full-stack AI chatbot web application for IPL (Indian Premier League) cricket data.

This project provides:
- A **FastAPI backend** that answers IPL questions via a `/chat` API.
- A **Streamlit frontend** with chat-style UI.
- Rule-based NLP for cricket questions (runs, wickets, head-to-head).
- A basic ML model to predict match winner using historical team matchups.

## Project Structure

```text
IPL/
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── chatbot.py
│   ├── data_loader.py
│   └── utils.py
├── frontend/
│   └── streamlit_app.py
├── data/
│   ├── matches.csv
│   └── deliveries.csv
├── models/
├── requirements.txt
└── README.md
```

## Features

- `GET /` health/info endpoint.
- `POST /chat` chatbot endpoint.
- Chatbot functions:
  - `get_top_batsman(season)`
  - `get_top_bowler(season)`
  - `head_to_head(team1, team2)`
  - `total_runs_by_player(player)`
- Query understanding using keyword matching:
  - "Who scored most runs in IPL 2019?"
  - "Top bowler in 2020"
  - "CSK vs RCB head to head"
  - "Predict winner between MI and CSK"
- Streamlit chart for top run scorers.

## Setup

### 1) Create virtual environment (recommended)

```bash
python -m venv .venv
```

Activate it:

- **Windows PowerShell**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **Windows CMD**
  ```cmd
  .venv\Scripts\activate.bat
  ```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

## Use Kaggle Dataset

You can directly use IPL CSV files downloaded from Kaggle.

### 1) Install Kaggle CLI (optional but recommended)

```bash
pip install kaggle
```

### 2) Configure Kaggle API key

- Create/download API token from Kaggle account settings.
- Place `kaggle.json` at:
  - Windows: `C:\Users\<your-user>\.kaggle\kaggle.json`

### 3) Download dataset

Example command:

```bash
kaggle datasets download -d nowke9/ipldata -p data --unzip
```

### 4) Point app to Kaggle files

If file names are different, set environment variables before running backend/frontend:

```powershell
$env:IPL_MATCHES_CSV="C:\Users\HP\Desktop\IPL\data\matches.csv"
$env:IPL_DELIVERIES_CSV="C:\Users\HP\Desktop\IPL\data\deliveries.csv"
```

The app now auto-handles common Kaggle column variants such as:
- `batter` -> `batsman`
- `batsman_run` -> `batsman_runs`
- `total_run` -> `total_runs`
- `is_wicket` -> dismissal indicator

For single merged files (like `IPL.csv` containing both ball-by-ball and match metadata), use:

```powershell
$env:IPL_UNIFIED_CSV="C:\Users\HP\Downloads\archive (6)\IPL.csv"
```

## Run the App

### Start FastAPI backend

```bash
uvicorn app.main:app --reload
```

Backend docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### Start Streamlit frontend

In another terminal:

```bash
streamlit run frontend/streamlit_app.py
```

Frontend URL appears in terminal (usually `http://localhost:8501`).

## API Usage

### POST `/chat`

Request:

```json
{
  "query": "Who scored most runs in IPL 2019?"
}
```

Response (example):

```json
{
  "response": "Top batsman: MS Dhoni with 6 runs.",
  "intent": "top_batsman",
  "data": {
    "season": 2019,
    "player": "MS Dhoni",
    "runs": 6
  }
}
```

## Notes

- Current CSV files contain small sample data for demo/testing.
- Replace `data/matches.csv` and `data/deliveries.csv` with full IPL Kaggle datasets to get richer results.
- The winner prediction model is intentionally simple and can be improved with additional match features.
