#!/usr/bin/env python3
"""
This script is used to run the deltaL experiment using Hydra. It compares the empirically observed change in loss
to the predicted change in loss using a second order Taylor expansion.

This experiment works on CIFAR-10 and CIFAR-100 datasets using ResNet-18 and ResNet-34 architectures.
It saves the results in a specified output directory.
- deltaL_vs_eta.csv: rows (eta, expected_deltaL, observed_deltaL_mean, observed_deltaL_std, num_samples)
- deltaL_summary.json: norm_g2, gHg, trHC, eta_star, m, repeats, trace_probes, perex_batch, full_batch_estimate
"""
import hydra
from omegaconf import OmegaConf
from typing import Any, Dict
from experiments.deltaL.deltaL_single import (deltaL_simulation)
from pathlib import Path

# Hydra entrypoint

@hydra.main(version_base=None, config_path="../../hydra_configs", config_name="config")
def hydra_main(cfg) -> None:
    """
    Hydra entrypoint:
      - Composes config from conf/config.yaml and defaults
      - Changes CWD to hydra.run.dir
      - Calls the experiment runner with a plain dict
    """
    # Pretty-print resolved config in logs
    print(OmegaConf.to_yaml(cfg, resolve=True))

    # Convert OmegaConf to a plain Python dict (so your runner can be library-agnostic)
    cfg_dict: Dict[str, Any] = OmegaConf.to_container(cfg, resolve=True)  # type: ignore
    # Call your experiment (ΔL vs theory)

    basedir = Path().home() / cfg_dict["experiment"]["dir"]["base"]

    deltaL_config = {
        "base_dir": basedir,
        "experiment_name": cfg_dict["experiment"]["name"],
        "dataset": cfg_dict["experiment"]["experiment"]["data"]["name"],
        "data_root": cfg_dict["experiment"]["experiment"]["data"]["root"],
        "model": cfg_dict["experiment"]["experiment"]["model"]["name"],
        "device": cfg_dict["experiment"]["experiment"]["train"]["device"],
        "seed": cfg_dict["experiment"]["experiment"]["train"]["seed"],
        "num_workers": cfg_dict["experiment"]["experiment"]["data"]["num_workers"],
        "repeats": cfg_dict["experiment"]["experiment"]["probe"]["repeats"],
        "etas": cfg_dict["experiment"]["experiment"]["probe"]["etas"],
        "trhc_probes": cfg_dict["experiment"]["experiment"]["probe"]["trhc"]["probes"],
        "perex_batch": cfg_dict["experiment"]["experiment"]["probe"]["trhc"]["per_ex_batch"],
        "m": cfg_dict["experiment"]["experiment"]["probe"]["m"],
        "full_batch_estimate": cfg_dict["experiment"]["experiment"]["probe"]["trhc"]["full_batch_estimate"],
    }

    deltaL_simulation(**deltaL_config)

if __name__ == "__main__":
    hydra_main()