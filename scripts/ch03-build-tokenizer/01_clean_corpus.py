from pathlib import Path

import pandas as pd
# from cleaning import clean_dataframe, normalize_text, prepare_document  # TODO: cleaning.py is empty
from huggingface_hub import hf_hub_download
MAX_CHUNKS= 20
REPO = "bakrianoo/jabarti-llm-dataset"
HF_FILES = {
    "phase1_train": "pretrain/phase1_train-00000-of-00001.parquet",
    "phase1_eval":  "pretrain/phase1_eval-00000-of-00001.parquet",
    "phase2_train": "pretrain/phase2_train-00000-of-00001.parquet",
    "phase2_eval":  "pretrain/phase2_eval-00000-of-00001.parquet",
    "ft_train":     "finetune/train-00000-of-00001.parquet",
    "ft_eval":      "finetune/eval-00000-of-00001.parquet",
}
TRAIN_SPLITS = {"phase1_train", "phase2_train"}

OUT_DIR=Path(__file__).parent/"output"

def download_and_filter():
    """Download raw HF splits, apply hard cap to train splits, write *_filtered.parquet."""

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, filename in HF_FILES.items():

        print(f"Load: {name}")

        local = hf_hub_download(
            repo_id=REPO,
            repo_type="dataset",
            filename=filename,
        )

        df = pd.read_parquet(local)

        if name in TRAIN_SPLITS:
            before_filter = len(df)

            df = (
                df.sort_values(["article_id", "chunk_index"])
                  .groupby("article_id", sort=False)
                  .head(MAX_CHUNKS)
                  .reset_index(drop=True)
            )

            after_filter = len(df)
            print(f"df: {name} => {before_filter} filtered to be {after_filter}")

        output_path = OUT_DIR / f"{name}_filtered.parquet"
        df.to_parquet(output_path, index=False)
        print(f"Saved: {output_path}")


if __name__ == "__main__":
    download_and_filter()