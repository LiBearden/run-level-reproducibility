# Data Directory

This directory is intended for storing datasets used in experiments. **Data files are not included in this repository** due to size and licensing constraints.

## Directory Structure

Organize data files as follows:

```
data/
├── raw/              # Original, unprocessed data files
├── processed/        # Preprocessed data ready for experiments
├── external/         # External datasets (if applicable)
└── README.md         # This file
```

## Obtaining Data

### Data Sources

**Primary Focus**: Sycophancy detection datasets

**Search Strategy**:
1. Anthropic's sycophancy evaluation resources
2. Papers with Code - sycophancy papers and datasets
3. HuggingFace Datasets - search for "sycophancy", "truthfulqa"
4. GitHub repositories - search for "sycophancy dataset"

**Key Resources to Check**:
- TruthfulQA dataset (HuggingFace)
- Anthropic's evaluation frameworks
- Papers: "Sycophancy to In-Group Users" (Perez et al.)
- See `docs/dataset-search-plan.md` for detailed search plan

**Documentation**: As datasets are found, they will be documented here with:
- Dataset name and source
- Format and structure  
- Size and contents
- How to obtain and use

**Current Status**: [To be updated as datasets are found]

### Data Placement

1. Download or obtain data files
2. Place them in the appropriate subdirectory:
   - `data/raw/` for original data
   - `data/processed/` for preprocessed data
3. Ensure file names are descriptive and consistent

## Data Format

### Expected Formats

- **CSV**: Tabular data
- **JSON/JSONL**: Structured data, one JSON object per line for JSONL
- **Text files**: Raw text data
- **Audio files**: For ASR experiments (if applicable)

### Data Structure

Document the expected structure of your data:

```python
# Example: JSONL format
{
  "id": "sample_001",
  "input": "input text or audio path",
  "label": "ground_truth_label",
  "metadata": {
    "source": "dataset_name",
    "split": "train"
  }
}
```

## Preprocessing

Data preprocessing is handled by `src/data/datasets.py`. See:
- `DatasetLoader`: For loading data
- `DataPreprocessor`: For preprocessing steps

## Gitignore Rules

The following file types are automatically ignored by git (see `.gitignore`):
- `*.csv`, `*.json`, `*.jsonl`
- `*.pkl`, `*.pickle`
- `*.h5`, `*.hdf5`
- `*.parquet`, `*.feather`
- All files in `data/raw/` and `data/processed/`

## Data Privacy and Ethics

- **Sensitive Data**: Do not commit sensitive or personally identifiable information
- **Licensing**: Ensure you have permission to use datasets according to their licenses
- **Ethics**: Follow ethical guidelines for data collection and use

## Reproducibility

To ensure experiments are reproducible:

1. **Document Data Sources**: Record where data came from and how it was obtained
2. **Version Information**: Note dataset versions if applicable
3. **Preprocessing Steps**: Document any preprocessing applied (see `docs/research-log.md`)
4. **Data Splits**: Document train/validation/test splits and random seeds used

## Data Loading in Code

Use the `DatasetLoader` class from `src/data/datasets.py`:

```python
from pathlib import Path
from src.data.datasets import DatasetLoader

data_path = Path("data")
loader = DatasetLoader(data_path, dataset_name="your_dataset")
train_data = loader.load(split="train")
test_data = loader.load(split="test")
```

## Questions?

If you need help with data setup:
- Check `docs/research-log.md` for data-related decisions
- See `notebooks/01_exploration.ipynb` for data exploration examples
- Refer to `src/data/datasets.py` for data loading utilities


