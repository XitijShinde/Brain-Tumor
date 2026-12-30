# Brain Tumor MRI Classification (ResNet-50, PyTorch)

**Student project. Not a medical device.**

## Setup
    python -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

Put your teammate's `split.csv` in this folder
(columns: relative_path, label, split). The code never changes it.

## Data check
    python -m ml.data
    python -m ml.data --smoke-test
