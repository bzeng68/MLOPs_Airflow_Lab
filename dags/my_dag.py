import os
import sys
from datetime import datetime
from pathlib import Path

from airflow import DAG
from airflow.models import Variable
from airflow.operators.python import PythonOperator
from airflow.utils.trigger_rule import TriggerRule


DAGS_DIR = Path(__file__).resolve().parent
if str(DAGS_DIR) not in sys.path:
    sys.path.insert(0, str(DAGS_DIR))

from src.model_development import build_model, data_preprocessing, evaluate_model, load_data
from src.success_email import send_pipeline_email

# Default arguments for DAG
default_args = {
    'owner': 'Ramin Mohammadi',
    'start_date': datetime(2026, 1, 1),
    'retries': 1
}

# Create DAG instance
dag = DAG(
    'sample_dag',
    default_args=default_args,
    description='Train a logistic regression model and notify via email',
    schedule=None,
    catchup=False,
    tags=['example']
    )


def _load_template(file_name: str) -> str:
    template_path = Path(__file__).resolve().parent / "templates" / file_name
    return template_path.read_text(encoding="utf-8")


NOTIFICATION_EMAIL = Variable.get(
    "notification_email",
    default_var=os.getenv("NOTIFICATION_EMAIL", "zeng.br@northeastern.edu")
)

load_data_task = PythonOperator(
    task_id='load_data_task',
    python_callable=load_data,
    dag=dag
)

data_preprocessing_task = PythonOperator(
    task_id='data_preprocessing_task',
    python_callable=data_preprocessing,
    op_args=[load_data_task.output],
    dag=dag
)

build_save_model_task = PythonOperator(
    task_id='build_save_model_task',
    python_callable=build_model,
    op_args=[data_preprocessing_task.output, "model.sav"],
    dag=dag
)

evaluate_model_task = PythonOperator(
    task_id='evaluate_model_task',
    python_callable=evaluate_model,
    op_args=[build_save_model_task.output],
    op_kwargs={'min_accuracy': 0.90},
    dag=dag
)

success_email_task = PythonOperator(
    task_id='success_email_task',
    python_callable=send_pipeline_email,
    op_kwargs={'status': 'Success', 'template_name': 'success.html'},
    dag=dag,
)

failure_email_task = PythonOperator(
    task_id='failure_email_task',
    python_callable=send_pipeline_email,
    op_kwargs={'status': 'Failure', 'template_name': 'failure.html'},
    trigger_rule=TriggerRule.ONE_FAILED,
    dag=dag,
)

# Set task dependencies
load_data_task >> data_preprocessing_task >> build_save_model_task >> evaluate_model_task >> success_email_task

[load_data_task, data_preprocessing_task, build_save_model_task, evaluate_model_task] >> failure_email_task
