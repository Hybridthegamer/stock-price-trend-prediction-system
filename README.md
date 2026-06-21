# Stock Price Trend Prediction System

An LSTM-based stock price trend prediction system that acquires historical
market data, engineers technical-indicator features, trains a deep-learning
model and presents the forecasts through an interactive web dashboard.

This repository is the concrete implementation of the design specified in
**Chapters 1–3** of the final-year project report. Every architectural decision,
algorithm, class and tool below is drawn directly from those chapters so that the
codebase can be referenced one-to-one when writing **Chapter 4 (Implementation)**
and **Chapter 5 (Results & Discussion)**.

---

## 1. Project Overview

The system predicts short-to-medium-term stock price trends (daily/weekly) using
historical **OHLCV** data enriched with technical indicators, fed into a stacked
**Long Short-Term Memory (LSTM)** neural network, and surfaced through a
**Plotly Dash** dashboard. It implements the aim and objectives of Section 1.3
and stays within the scope defined in Section 1.5.

**Implemented objectives (Section 1.3):**

| Objective | Where it lives |
|-----------|----------------|
| Automated data acquisition & preprocessing (Pandas, NumPy, TA-Lib) | `src/data/data_fetcher.py`, `src/processing/` |
| LSTM model capturing non-linear relationships | `src/model/lstm_model.py` |
| Accessible user-friendly interface | `src/dashboard/dashboard.py` (`app.py`) |
| Implemented in Python | entire codebase |
| Performance evaluation (MAE, RMSE, MAPE, directional accuracy) | `src/model/evaluator.py` |

---

## 2. System Architecture

The system follows the **four-layer pipeline architecture** of Section 3.4, with
one Python class per design class (UML Class Diagram, Section 3.11):

```
┌──────────────────────────────────────────────────────────────┐
│ Presentation Layer  →  Dashboard            (Plotly Dash)      │  src/dashboard/dashboard.py
├──────────────────────────────────────────────────────────────┤
│ Model Layer         →  LSTMModel            (TensorFlow/Keras) │  src/model/lstm_model.py
│                        PredictionEvaluator                     │  src/model/evaluator.py
├──────────────────────────────────────────────────────────────┤
│ Processing Layer    →  DataPreprocessor     (Pandas/NumPy)     │  src/processing/preprocessor.py
│                        Technical indicators (TA-Lib)           │  src/processing/indicators.py
├──────────────────────────────────────────────────────────────┤
│ Data Layer          →  StockDataFetcher     (yfinance)         │  src/data/data_fetcher.py
└──────────────────────────────────────────────────────────────┘
```

The orchestration in `src/pipeline.py` reproduces the **Sequence Diagram**
(Section 3.10): `User → Dashboard → DataModule → ProcessingModule → ModelModule
→ results`.

### Algorithms implemented verbatim (Section 3.7)

- **3.7.1 Data Pre-Processing** → `DataPreprocessor.clean_data / compute_indicators / scale_features / create_sequences`
- **3.7.2 LSTM Model Training** → `LSTMModel.build_model / train / save_model` (LSTM-128 → Dropout 0.2 → LSTM-64 → Dropout 0.2 → Dense-1, Adam + MSE, EarlyStopping patience = 10)
- **3.7.3 Prediction & Evaluation** → `LSTMModel.predict` + `PredictionEvaluator`

### Technical indicators (FR-3, ≥ 10 indicators)

SMA, EMA, RSI, MACD (+ signal + histogram), Bollinger Bands (upper/middle/lower),
ATR, OBV, Stochastic Oscillator (%K/%D) and CCI — computed in
`src/processing/indicators.py`.

### File-based data store (Section 3.6)

No RDBMS is used (single-stock, stateless processing). Artefacts follow the
report's naming conventions:

| Store | Path | Pattern |
|-------|------|---------|
| Raw data | `data/raw/` | `{TICKER}_{START}_{END}_raw.csv` |
| Processed features | `data/processed/` | `{TICKER}_{START}_{END}_features.csv` |
| Model weights | `models/` | `{TICKER}_lstm_model.h5` |
| Scaler | `models/` | `{TICKER}_scaler.pkl` |
| Predictions | `data/predictions/` | `{TICKER}_{DATE}_predictions.csv` |

---

## 3. System Requirements

Per the non-functional requirements (Section 3.3.2, "Portability"):

- **Python 3.10 – 3.12** (Python **3.12 recommended**).
  > The project report targets "Python 3.8+", but in practice the version is
  > bounded by **TensorFlow**, which does **not** yet publish wheels for
  > **Python 3.13 or 3.14**. Installing on those interpreters fails with
  > *"Could not find a version that satisfies the requirement tensorflow"*.
  > Use 3.12 or 3.11. Check your versions with `py -0p` (Windows) or
  > `ls /usr/bin/python3*` (Linux).
- Operating system: Windows, macOS, or Linux
- **RAM:** 4 GB minimum, 8 GB recommended (LSTM training)
- **Disk:** ~2 GB free (mostly the TensorFlow install)
- **Internet connection** for live data retrieval from the Yahoo Finance API
- A modern web browser (for the dashboard)

A GPU is **not** required; the model trains on CPU within reasonable time for
single-stock workloads (NFR "Performance": inference < 60 s on standard
hardware).

---

## 4. Setup & Installation

### 4.1 Clone the repository

```bash
git clone https://github.com/hybridthegamer/stock-price-trend-prediction-system.git
cd stock-price-trend-prediction-system
```

### 4.2 Create a virtual environment (recommended)

Create the environment with a supported interpreter (3.10–3.12). If your default
`python` is 3.13/3.14, select 3.12 explicitly via the launcher:

```bash
# Windows (use the py launcher to pick Python 3.12)
py -3.12 -m venv .venv
.venv\Scripts\activate

# Linux / macOS
python3.12 -m venv .venv
source .venv/bin/activate
```

Confirm the version inside the venv before installing:

```bash
python --version   # should report Python 3.12.x (or 3.11.x / 3.10.x)
```

### 4.3 Install the native TA-Lib C library (required for the native backend)

TA-Lib's Python wrapper depends on the underlying **TA-Lib C library**. Install
it *before* `pip install`:

- **Ubuntu / Debian**
  ```bash
  sudo apt-get install -y build-essential wget
  wget https://github.com/ta-lib/ta-lib/releases/download/v0.4.0/ta-lib-0.4.0-src.tar.gz
  tar -xzf ta-lib-0.4.0-src.tar.gz && cd ta-lib
  ./configure --prefix=/usr && make && sudo make install && cd ..
  ```
- **macOS (Homebrew)**
  ```bash
  brew install ta-lib
  ```
- **Windows** — install a pre-built wheel, e.g.
  `pip install TA-Lib-0.4.x-cpXX-win_amd64.whl` from a trusted wheel source.

> **No TA-Lib? The system still runs.** If the native TA-Lib library is not
> available, the indicator module automatically falls back to an equivalent
> pure **pandas/NumPy** implementation. The active backend is logged at startup
> and shown on the dashboard. This keeps the project runnable everywhere while
> still honouring the TA-Lib specification when the library is present.

### 4.4 Install Python dependencies

```bash
pip install -r requirements.txt
```

---

## 5. Usage

### 5.1 Interactive dashboard (Presentation Layer)

```bash
python app.py
```

Then open **http://localhost:8050**. Enter a ticker (e.g. `AAPL`,
`MSFT`, `DANGOTE.LG`), a start/end date and a forecast horizon, then click
**Run Prediction** to view:

- Actual vs predicted Close price over the test set
- An N-day future forecast chart
- MAE / RMSE / MAPE / directional-accuracy metric cards
- A table of the most recent technical-indicator values
- A **Download CSV** button for the prediction results

### 5.2 Command-line runner (batch experiments for Chapters 4 & 5)

```bash
python main.py --ticker AAPL --start 2015-01-01 --end 2023-12-31 \
               --horizon 30 --epochs 100
```

Options: `--ticker`, `--start`, `--end`, `--horizon`, `--epochs`,
`--force-retrain`. Metrics are printed to the console and predictions are saved
to `data/predictions/`.

### 5.3 Running the tests

```bash
python -m pytest tests/ -q
```

The tests validate the indicator computation, the pre-processing/sequence
generation and the evaluation metrics on synthetic data (no network or GPU
required).

---

## 6. Why This Tool Stack? (Justification)

The stack is mandated by Chapters 1 and 3; the rationale for each choice is:

| Tool | Role | Why it was chosen |
|------|------|-------------------|
| **Python 3.8+** | Implementation language | Specified in Objective 4 (Section 1.3). The de-facto language for data science and ML, with the richest ecosystem of financial/ML libraries, readable syntax and cross-platform portability (NFR Portability). |
| **yfinance** | Data acquisition (Data Layer) | Free, no-API-key wrapper over the Yahoo Finance API named in Sections 1.5 & 3.4.1. Returns clean OHLCV DataFrames directly into Pandas, ideal for an accessible academic system. |
| **Pandas** | Data manipulation & cleaning | Objective 1 (Section 1.3). Industry-standard tabular/time-series toolkit: indexing by date, handling missing values, rolling windows and CSV persistence map perfectly onto the file-based store of Section 3.6. |
| **NumPy** | Numerical computation | Objective 1. Fast vectorised array maths underpinning the indicator calculations and the 3-D `[samples, look_back, features]` tensors the LSTM consumes. |
| **TA-Lib** | Technical indicators | Specified in Section 3.3.1 (FR-3). The most widely used, well-validated technical-analysis library, giving trustworthy implementations of RSI, MACD, Bollinger Bands, ATR, OBV, Stochastic and CCI. A pandas/NumPy fallback guarantees portability. |
| **scikit-learn** | Scaling & metrics | Provides the `MinMaxScaler` (Algorithm 3.7.1, Step 4) for Min-Max normalisation and a robust, well-tested numerical workflow consistent with the literature reviewed in Chapter 2. |
| **TensorFlow / Keras** | LSTM model (Model Layer) | Specified in Sections 1.5 & 3.4.3. Keras offers a concise, high-level API to express the exact stacked-LSTM architecture of Algorithm 3.7.2, with built-in Dropout, Adam optimiser, MSE loss and EarlyStopping. LSTM is the core algorithm justified in Chapter 2 (Fischer & Krauss, 2018; Siami-Namini et al., 2018). |
| **joblib** | Scaler serialisation | Section 3.6 ("Model Artefact Store") specifies persisting the `MinMaxScaler` as a `.pkl`. joblib serialises scikit-learn objects efficiently for consistent inverse transforms at inference time. |
| **Plotly Dash** | Interactive dashboard (Presentation Layer) | Specified in Section 3.4.4. A pure-Python web framework — no separate JavaScript front-end needed — that produces interactive, zoomable charts and tables, directly satisfying the usability NFR ("operable by a user without programming expertise") and the use cases of Section 3.3.3. |
| **pytest** | Testing | Lightweight, expressive test framework supporting the Agile methodology's "continuous testing and validation at each stage" (Section 3.1). |

**Development methodology:** *Agile* (Section 3.1) — the system was built
iteratively, one layer per sprint (Data → Processing → Model → Presentation),
each independently testable, mirroring the experimental cycle of ML development.

---

## 7. Project Structure

```
stock-price-trend-prediction-system/
├── app.py                       # Dashboard entry point (Presentation Layer)
├── main.py                      # CLI pipeline runner (batch experiments)
├── config.py                    # Central config, paths & hyper-parameters
├── requirements.txt
├── README.md
├── src/
│   ├── data/
│   │   └── data_fetcher.py      # StockDataFetcher        (Data Layer)
│   ├── processing/
│   │   ├── indicators.py        # Technical indicators (TA-Lib + fallback)
│   │   └── preprocessor.py      # DataPreprocessor        (Processing Layer)
│   ├── model/
│   │   ├── lstm_model.py        # LSTMModel               (Model Layer)
│   │   └── evaluator.py         # PredictionEvaluator
│   ├── dashboard/
│   │   └── dashboard.py         # Dashboard               (Presentation Layer)
│   └── pipeline.py              # End-to-end orchestration (Sequence Diagram)
├── tests/
│   └── test_pipeline.py         # Unit tests (indicators, preprocessing, metrics)
├── data/{raw,processed,predictions}/   # File-based data store (Section 3.6)
└── models/                      # Saved .h5 models and .pkl scalers
```

---

## 8. Notes & Limitations

- In line with the project scope (Section 1.5), the system does **not** perform
  real-time trade execution, sentiment analysis, high-frequency trading,
  portfolio optimisation, or predictions for derivatives/forex/crypto.
- Multi-step future forecasting is performed recursively, holding non-target
  features at their latest observed values — an accepted simplification for the
  short forecast horizons targeted here (Section 3.5.2).
- Live data retrieval requires outbound access to the Yahoo Finance endpoints
  (`query1/query2.finance.yahoo.com`). In restricted/sandboxed networks these
  hosts must be allow-listed; the fetcher raises a clear error otherwise.

---

## 9. References

Key works underpinning the design (full list in Chapter 3): Hochreiter &
Schmidhuber (1997); Fischer & Krauss (2018); Siami-Namini et al. (2018);
Khaidem et al. (2016); Patel et al. (2015); Breiman (2001); Fama (1970).
