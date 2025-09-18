# Input-Side Low-Rank Adaptation Repository
This repository contains code for training various models using iLoRA and for evaluating the theoretical framework for deriving it.


# Installation Instructions
## From scratch ##
To install from scratch run:

```conda create -n ilora python=3.12```

This will install the correct python version and pip.
Next you'll want to install the main packages using pip.

```pip install numpy matplotlib scikit-learn torch pandas seaborn```

## From a previous build ##

# Load submodules #
``` pip install -e .```

# Run a single model
```python scripts/run.py experiment=$(EXP) $(ARGS)```

# Run a sweep
```python scripts/sweep.py experiment=$(EXP) $(ARGS)```

# Generate Figures and tables
```python scripts/postprocess.py --make-tables```
```python scripts/postprocess.py --make-figs```

# Linting
```ruff check . && black --check . && isort --check-only .```

# Unit tests
```pytest -q ```

# clean cache
```rm -rf runs/*/__pycache__ .pytest_cache```

# Rules for runs
Each run should write the following
- config_resolved.yaml
- metrics.json (contains, seed used, and hyperparameters)
- curves.csv (step, time, train_loss, val, {params})

Each run should have a unique folder given the following names
```YYYY-mm-ddTHH-MM-SS_<short_name>_[gitsha]```
- short_name = {model}_{dataset}_{adapter}
