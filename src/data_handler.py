
import pandas as pd
from datasets import Dataset

LABEL_MAPPING = {
    "Impact Risk": "q1_label",
    "Support Risk": "q2_label",
    "Data Risk": "q3_label",
    "Material Risk": "q4_label",
    "Status Risk": "q5_label"
}


def load_data(filepath):
    df = pd.read_excel(filepath)

    return df


def prepare_data(df):
    df = df.copy()

    required_columns = [
        "requirement description"
    ] + list(LABEL_MAPPING.keys())

    df = df[required_columns]

    df = df.rename(columns=LABEL_MAPPING)

    label_columns = list(LABEL_MAPPING.values())

    for column in label_columns:
        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
            .str.lower()
            .map({
                "yes": 1,
                "no": 0
            })
        )

    if df[label_columns].isna().any().any():
        raise ValueError(
            "Dataset contains missing or invalid Yes/No labels."
        )

    df["labels"] = df[label_columns].values.tolist()

    df = df.rename(
        columns={"requirement description": "text"}
    )

    df = df[["text", "labels"]]

    return df


def create_dataset(df):
    dataset = Dataset.from_pandas(
        df,
        preserve_index=False
    )

    return dataset


def load_and_prepare_dataset(filepath):
    df = load_data(filepath)
    df = prepare_data(df)
    dataset = create_dataset(df)

    return dataset
