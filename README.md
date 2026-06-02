# MLOps Technical Assessment - Batch Signal Generation

This repository contains a reproducible, observable, and dockerized MLOps-style batch job in Python. The program reads a financial OHLCV dataset (`data.csv`), computes a rolling average on the close prices, generates a binary signal (close vs rolling average), and writes structured execution metrics and logs.

---

## Technical Stack & Logic
- **Base Environment**: Python 3.9+
- **Key Packages**: `pandas`, `numpy`, `pyyaml`
- **Reproducibility**: Set using a deterministic random seed configuration (`numpy.random.seed`).
- **Processing Logic**:
  - Computes a rolling average of length `window` on the `close` price column.
  - The first `window - 1` rows (which would evaluate to `NaN` under a standard rolling window) are handled consistently using backfilling (`.bfill()`). This fills them with the first valid rolling average value, ensuring they are compared and evaluated correctly.
  - Calculates binary signals: `signal = 1` if `close > rolling_mean` else `0`.
  - Calculates `signal_rate = mean(signal)`. For `window = 5` and backfilled rolling average values, the signal rate is exactly `0.4990` (4990 signals out of 10000 rows).

---

## Local Setup & Run

### 1. Install Dependencies
Ensure you have Python 3.9+ installed, then install the package requirements:
```bash
pip install -r requirements.txt
```

### 2. Run the Batch Job
To run the script locally, use the following CLI syntax:
```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

---

## Docker Setup & Run

The container bundles the Python dependencies, code, configuration, and the OHLCV dataset.

### 1. Build the Docker Image
```bash
docker build -t mlops-task .
```

### 2. Run the Docker Container
```bash
docker run --rm mlops-task
```

Running the container will execute the batch signal generation job, write both `metrics.json` and `run.log` inside the container, print the final `metrics.json` output to `stdout`, and exit with code `0`.

---

## Output Metrics JSON (`metrics.json`)

Upon a successful execution, the script creates `metrics.json` matching this exact schema:

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.499,
  "latency_ms": 25,
  "seed": 42,
  "status": "success"
}
```

In the event of a processing or validation error (e.g. invalid file schema, missing files, or corrupt configuration), an error payload is written:

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Description of what went wrong"
}
```
