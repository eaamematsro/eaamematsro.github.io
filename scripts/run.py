# scripts/run.py
import argparse, yaml
from src.train.runner import run_experiment

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    args = p.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    run_experiment(cfg)

if __name__ == "__main__":
    main()
