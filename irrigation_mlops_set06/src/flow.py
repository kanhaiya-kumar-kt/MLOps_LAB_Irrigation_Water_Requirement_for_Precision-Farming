from prefect import flow, task
from generate_data import main as generate_main
from train import run_training

@task
def generate():
    generate_main()

@task
def train_and_evaluate():
    run_training()

@flow(name="irrigation-mlops-pipeline")
def irrigation_pipeline():
    generate()
    train_and_evaluate()

if __name__ == "__main__":
    irrigation_pipeline()
