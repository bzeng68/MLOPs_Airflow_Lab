import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

from airflow.hooks.base import BaseHook
from airflow.models import Variable
from jinja2 import Template

def send_pipeline_email(status='Success', template_name='success.html', **kwargs):
    conn = None
    sender_email = os.getenv('SMTP_USER', 'no-reply@example.com')
    password = os.getenv('SMTP_PASSWORD')
    smtp_host = os.getenv('SMTP_HOST', 'localhost')
    smtp_port = int(os.getenv('SMTP_PORT', '1025'))

    try:
        conn = BaseHook.get_connection('email_smtp')
        sender_email = conn.login or sender_email
        password = conn.password or password
        smtp_host = conn.host or smtp_host
        smtp_port = conn.port or smtp_port
    except Exception:
        # If no SMTP connection is configured in Airflow, use env defaults.
        pass

    receiver_emails = Variable.get(
        'notification_email',
        default_var=os.getenv('NOTIFICATION_EMAIL', 'zeng.br@northeastern.edu')
    )

    subject_template = f'Airflow {status}: {{ dag.dag_id }} - Data Pipeline tasks update'
    template_path = Path(__file__).resolve().parents[1] / 'templates' / template_name
    html_template = template_path.read_text(encoding='utf-8')

    ti = kwargs.get('ti')
    dag_run = kwargs.get('dag_run')
    run_id = getattr(dag_run, 'run_id', 'unknown')
    details = [f"DAG: {kwargs['dag'].dag_id}", f"Run ID: {run_id}", f"Status: {status}"]

    if ti is not None:
        model_result = ti.xcom_pull(task_ids='build_save_model_task') or {}
        eval_result = ti.xcom_pull(task_ids='evaluate_model_task') or {}
        if model_result:
            details.append(f"Model path: {model_result.get('model_path', 'n/a')}")
            details.append(f"Test accuracy: {model_result.get('test_accuracy', 'n/a')}")
            details.append(f"Skipped retrain: {model_result.get('skipped_retrain', False)}")
        if eval_result:
            details.append(f"Threshold check: {eval_result.get('reason', 'n/a')}")

    if status.lower() == 'failure' and dag_run is not None:
        try:
            failed_tis = [t for t in dag_run.get_task_instances() if str(t.state) in {'failed', 'upstream_failed'}]
            if failed_tis:
                details.append("Failed tasks: " + ", ".join(t.task_id for t in failed_tis))
        except Exception:
            pass

    subject = Template(subject_template).render(dag=kwargs['dag'], task=kwargs['task'])
    body = Template(html_template).render(dag=kwargs['dag'], task=kwargs['task'])
    body = f"{body}<br><br><pre>{chr(10).join(details)}</pre>"

    email_message = MIMEMultipart()
    email_message['Subject'] = subject
    email_message['From'] = sender_email
    email_message['To'] = receiver_emails

    email_message.attach(MIMEText(body, 'html'))

    server = None
    try:
        server = smtplib.SMTP(smtp_host, smtp_port)
        server.starttls()
        if sender_email and password:
            server.login(sender_email, password)
        server.sendmail(sender_email, receiver_emails, email_message.as_string())
        print(f"{status} email sent successfully to {receiver_emails}!")

    except Exception as e:
        print(f"Email send skipped ({status}): {e}")
    finally:
        if server is not None:
            server.quit()


def send_success_email(**kwargs):
    return send_pipeline_email(status='Success', template_name='success.html', **kwargs)
