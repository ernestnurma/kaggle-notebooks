# Kaggle notebooks

My Kaggle notebooks, tracked with git. Each folder in `notebooks/` holds one notebook plus its
`kernel-metadata.json`, which is what the Kaggle CLI needs to push it back.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Put the Kaggle API token in `.env` as `KAGGLE_API=...` (this file is git-ignored), then load it:

```bash
set -a; source <(sed -E 's/^([A-Za-z_]+) *= */\1=/' .env); set +a; export KAGGLE_API_TOKEN="$KAGGLE_API"
```

## Common commands

```bash
# pull the latest version of a notebook from Kaggle
.venv/bin/kaggle kernels pull nurmukhammedernestov/sign-lang -p notebooks/sign-lang -m

# download a dataset for local runs (data/ is git-ignored)
.venv/bin/kaggle datasets download nurmukhammedernestov/letters-more-classes -p data/letters-more-classes --unzip

# run a notebook locally and keep the outputs
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/sign-lang/sign-lang.ipynb

# push a notebook back to Kaggle as a new version
.venv/bin/kaggle kernels push -p notebooks/sign-lang
```

## Layout

- `notebooks/<slug>/`: Kaggle notebooks and scripts, each with its `kernel-metadata.json`
- `datasets/<slug>/`: datasets I published on Kaggle (`kaggle datasets version -p datasets/<slug> -m "..."` to update)
- `kaggle-models/publish.py`: stages model cards and weights for `kaggle models create` / `kaggle models instances create`
