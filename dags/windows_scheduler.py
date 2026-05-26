import schedule
import time
import subprocess
import sys

def run_pipeline():
    print("Starting Weekly ML Pipeline...")
    try:
        print("1. Running Preprocessing...")
        subprocess.run([sys.executable, "src/run_preprocessing.py"], check=True)
        
        print("2. Retraining Two-Tower Model...")
        subprocess.run([sys.executable, "src/train_twotower.py"], check=True)
        
        print("3. Syncing to Redis...")
        subprocess.run([sys.executable, "src/redis_sync.py"], check=True)
        
        print("Pipeline executed successfully.")
    except subprocess.CalledProcessError as e:
        print(f"Pipeline failed at step: {e.cmd}")

schedule.every().sunday.at("02:00").do(run_pipeline)

if __name__ == "__main__":
    run_pipeline()
    
    print("Scheduler running in background...")
    while True:
        schedule.run_pending()
        time.sleep(60)