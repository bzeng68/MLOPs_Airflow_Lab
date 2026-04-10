# Airflow Lab 3

This lab trains a logistic regression model from dags/data/advertising.csv using Airflow and sends success/failure email notifications.

## What Is Implemented
- DAG id: sample_dag
- Tasks: load_data -> data_preprocessing -> build_save_model
- Output model: dags/model/model.sav
- Notifications:
  - success email (success.html)
  - failure email (failure.html)

## Setup With uv
1. Install uv (once):
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

2. From project root, create environment and install dependencies:
```bash
uv sync
```

3. Initialize Airflow DB:
```bash
uv run airflow db migrate
```

4. Create admin user:
```bash
AIRFLOW__CORE__AUTH_MANAGER=airflow.providers.fab.auth_manager.fab_auth_manager.FabAuthManager \
uv run airflow users create \
  --username <username> \
  --firstname <first_name> \
  --lastname <last_name> \
  --role Admin \
  --email <your_email> \
  --password <password>
```

5. Optional notification target:
- Set Airflow Variable notification_email, or
- Export NOTIFICATION_EMAIL environment variable.

## Run Airflow
Terminal 1:
```bash
uv run airflow webserver --port 8080
```

Terminal 2:
```bash
uv run airflow scheduler
```

Open http://localhost:8080

## Trigger The Lab DAG
```bash
uv run airflow dags trigger sample_dag
```

End note (additions):
- Model quality gate: `evaluate_model_task` enforces accuracy >= 0.90; the DAG fails when below threshold.
- Retrain skip: computes a SHA-256 hash of `dags/data/advertising.csv`; if unchanged and model exists, training is skipped and prior model metadata is reused.
- Metadata tracking: stores data hash and model summary in `dags/model/data_hash.txt` and `dags/model/model_metadata.json`.
- Richer notifications: includes run id, model path, test accuracy, threshold outcome, retrain-skip flag, and failed-task hints.
