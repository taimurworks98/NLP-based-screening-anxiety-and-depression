import os
from pathlib import Path
from typing import Optional, List

import pandas as pd
import kagglehub
import shutil


PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "dataset"


def _ensure_exists(path: Path, kind: str = "file") -> None:
    """
    Raise a clear error if an expected dataset path is missing.
    """
    if kind == "file" and not path.is_file():
        raise FileNotFoundError(f"Expected file not found: {path}")
    if kind == "dir" and not path.is_dir():
        raise FileNotFoundError(f"Expected directory not found: {path}")


def load_reddit_dataset(
    filename: str,
    text_column: str = "text",
    label_column: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load a Reddit mental-health / depression dataset from `dataset/reddit_mental_health/`.

    Parameters
    ----------
    filename:
        Name of the CSV file you place under `dataset/reddit_mental_health/`,
        for example: "reddit_depression_cleaned.csv".
    text_column:
        Name of the column containing the raw post text.
    label_column:
        Optional name of the label column (e.g. "label" or "is_depressed").

    Returns
    -------
    pandas.DataFrame
        DataFrame containing at least the text column and, if present, the label column.
    """
    reddit_dir = DATASET_DIR / "reddit_mental_health"
    _ensure_exists(reddit_dir, kind="dir")

    csv_path = reddit_dir / filename
    _ensure_exists(csv_path, kind="file")

    df = pd.read_csv(csv_path)

    if text_column not in df.columns:
        raise ValueError(
            f"text_column '{text_column}' not found in columns: {list(df.columns)}"
        )

    if label_column is not None and label_column not in df.columns:
        raise ValueError(
            f"label_column '{label_column}' not found in columns: {list(df.columns)}"
        )

    return df


def load_students_dataset(
    filename: str,
    text_column: str = "text",
    label_column: str = "label",
) -> pd.DataFrame:
    """
    Load the Students Anxiety and Depression dataset from
    `dataset/students_anxiety_depression/`.

    Parameters
    ----------
    filename:
        Name of the CSV file you save under `dataset/students_anxiety_depression/`.
    text_column:
        Column containing the text/questionnaire field you want to analyse.
    label_column:
        Column containing the ground-truth label (e.g. anxiety/depression level).
    """
    students_dir = DATASET_DIR / "students_anxiety_depression"
    _ensure_exists(students_dir, kind="dir")

    csv_path = students_dir / filename
    _ensure_exists(csv_path, kind="file")

    df = pd.read_csv(csv_path)

    missing = [c for c in (text_column, label_column) if c not in df.columns]
    if missing:
        raise ValueError(
            f"Expected columns {missing} not found in Students dataset. "
            f"Available columns: {list(df.columns)}"
        )

    return df


def download_reddit_from_kagglehub(
    dataset_id: str = "neelghoshal/reddit-mental-health-data",
    overwrite: bool = False,
) -> List[Path]:
    """
    Download the Reddit mental health dataset from Kaggle using kagglehub
    and copy any CSV files into `dataset/reddit_mental_health/`.

    Parameters
    ----------
    dataset_id:
        Kaggle dataset identifier, e.g. \"neelghoshal/reddit-mental-health-data\".
    overwrite:
        If True, existing CSVs in the target directory with the same name
        will be overwritten.

    Returns
    -------
    List[pathlib.Path]
        Paths to CSV files under `dataset/reddit_mental_health/`.
    """
    reddit_dir = DATASET_DIR / "reddit_mental_health"
    reddit_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading Kaggle dataset '{dataset_id}' via kagglehub...")
    src_dir = Path(kagglehub.dataset_download(dataset_id))
    print("Kaggle dataset downloaded to:", src_dir)

    csv_files: List[Path] = list(src_dir.glob("*.csv"))
    if not csv_files:
        print("No CSV files found in:", src_dir)
        return []

    copied_paths: List[Path] = []
    for src in csv_files:
        dst = reddit_dir / src.name
        if dst.exists() and not overwrite:
            print(f"File already exists, skipping copy: {dst}")
        else:
            shutil.copy2(src, dst)
            print(f"Copied {src.name} -> {dst}")
        copied_paths.append(dst)

    print("Finished preparing Reddit CSVs in:", reddit_dir)
    return copied_paths


if __name__ == "__main__":
    # Example usage (adjust filenames/columns once your CSVs are in place)
    print("Project root:", PROJECT_ROOT)
    print("Dataset directory:", DATASET_DIR)
    if (DATASET_DIR / "reddit_mental_health").is_dir():
        print("Reddit dataset folder found at:", DATASET_DIR / "reddit_mental_health")
    else:
        print("Reddit dataset folder not found yet. Create it under 'dataset/reddit_mental_health/'.")

    if (DATASET_DIR / "students_anxiety_depression").is_dir():
        print("Students dataset folder found at:", DATASET_DIR / "students_anxiety_depression")
    else:
        print(
            "Students dataset folder not found yet. "
            "Create it under 'dataset/students_anxiety_depression/'."
        )

