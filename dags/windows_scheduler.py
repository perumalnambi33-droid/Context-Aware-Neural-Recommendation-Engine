import schedule
import time
import subprocess
import os
import sys

# Project root directory
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PYTHON = sys.executable


def retrain():
    print("================================")
    print("Starting Weekly Model Retraining...")
    print("================================")

    subprocess.run(
        [
            PYTHON,
            os.path.join(PROJECT_ROOT, "src", "train_two_tower_model.py")
        ],
        cwd=PROJECT_ROOT
    )

    print("Model Retraining Completed.\n")


def update_embeddings():
    print("================================")
    print("Updating Redis Embeddings...")
    print("================================")

    subprocess.run(
        [
            PYTHON,
            os.path.join(PROJECT_ROOT, "src", "redis_sync.py")
        ],
        cwd=PROJECT_ROOT
    )

    print("Redis Embeddings Updated.\n")


# Weekly model retraining
schedule.every().monday.at("00:00").do(retrain)

# Daily embedding update
schedule.every().day.at("01:00").do(update_embeddings)

print("Windows Scheduler Started...")
print("Waiting for scheduled jobs...\n")

while True:
    schedule.run_pending()
    time.sleep(60)