<h1 align="center">Jabarti LLM — From Scratch</h1>

<p align="center">
  A bilingual <b>Arabic + English</b> GPT-style language model, built step by step in PyTorch.
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97-Datasets%20%26%20Tokenizers-FFD21E">
  <img alt="Status" src="https://img.shields.io/badge/status-in%20progress-orange">
</p>

---

## About

This repository is my implementation of a bilingual Arabic–English large language model, written from first principles. I am building every stage myself: data analysis, corpus cleaning, tokenizer training, the transformer architecture, pre-training and LoRA fine-tuning.

The project follows the **Jabarti LLM** course by **Abu Bakr Soliman ([@bakrianoo](https://www.youtube.com/@bakrianoo))**. See [Acknowledgments](#acknowledgments).

## Roadmap

| # | Stage | Status | Location |
|---|-------|--------|----------|
| 1 | PyTorch fundamentals | 🚧 Notebook being written up | `scripts/ch01-pytorch-intro/` |
| 2 | Dataset exploration & analysis | ✅ Done | `scripts/ch02-dataset-exploration/` |
| 3 | Corpus cleaning & tokenizer training | 🚧 In progress | `scripts/ch03-build-tokenizer/` |
| 4 | Transformer architecture (attention, blocks, GPT) | ⏳ Planned | `jabarti_llm/model/` |
| 5 | Pre-training (two-phase curriculum) | ⏳ Planned | `jabarti_llm/training/`, `run_pretrain.py` |
| 6 | Instruction fine-tuning with LoRA | ⏳ Planned | `jabarti_llm/model/lora.py`, `run_finetune_lora.py` |
| 7 | Text generation & sampling | ⏳ Planned | `jabarti_llm/generation/` |

---

## Chapter 2 — Dataset Analysis

**Notebook:** [`scripts/ch02-dataset-exploration/dataset_exploration.ipynb`](scripts/ch02-dataset-exploration/dataset_exploration.ipynb)
**Dataset:** [`bakrianoo/jabarti-llm-dataset`](https://huggingface.co/datasets/bakrianoo/jabarti-llm-dataset) on Hugging Face

Before writing any model code, I profiled every split of the dataset: size, data quality, language balance, text length and how well each split fits different context windows.

### Dataset overview

| Split | Rows | English | Arabic | Median length (chars) | ≈ Tokens / sample (mean) |
|-------|-----:|--------:|-------:|----------------------:|-------------------------:|
| Pre-train · phase 1 · train | 175,476 | 71.7% | 28.3% | 1,653 | 443 |
| Pre-train · phase 1 · eval  |   2,000 | 71.3% | 28.7% | 1,667 | 447 |
| Pre-train · phase 2 · train |  94,486 | 44.7% | 55.3% | 1,405 | 407 |
| Pre-train · phase 2 · eval  |   2,001 | 46.4% | 53.6% | 1,402 | 403 |
| Fine-tune · train (Q&A)     |  57,488 | 21.8% | 78.2% | 77 per field | 52 |
| Fine-tune · eval (Q&A)      |   6,379 | 22.0% | 78.0% | 78 per field | 53 |

### Key findings

**1. The data is built as a language curriculum that gradually shifts toward Arabic.**
Phase 1 pre-training is mostly English (≈72%), so the model first learns general language structure from the larger English corpus. Phase 2 tips the balance to Arabic (≈55%), and fine-tuning is mainly Arabic (≈78%). Each stage moves the model's focus further toward Arabic.

<p align="center">
  <img src="docs/images/language_share_all_splits.png" alt="Language distribution across all splits" width="85%">
</p>

**2. The data is clean, with no missing values.** No split contains a single null value, so no rows have to be dropped or filled in.

**3. A context window of 1,024 tokens is the best trade-off.**
- At **512** tokens, only **~62%** of phase-1 samples (≈74% of phase 2) fit without being cut off.
- At **1,024** tokens, **≥ 99%** of the samples in every split fit.
- Going to **2,048** keeps less than 0.5% more data, but self-attention cost grows with the **square** of the sequence length: twice the length means **4× the compute**.

<p align="center">
  <img src="docs/images/context_window_coverage.png" alt="Share of samples that fit in each context window, by language" width="95%">
</p>

<p align="center">
  <img src="docs/images/attention_quadratic_cost.png" alt="Quadratic cost of self-attention as the context grows" width="70%">
</p>

**4. English documents are longer than Arabic ones.** At 512 tokens, about 75% of Arabic samples fit, but only about 57% of English samples. Any cut-off therefore removes more English text.

**5. The fine-tuning pairs are short.** Question + answer averages about 52 tokens, and the longest is about 197. Every sample fits easily in a 512-token window, so fine-tuning batches can be packed tightly.

> **Note:** these token counts are estimates (≈ 3.5 characters per token). Chapter 3 trains the real tokenizer, and the counts will be re-measured with it.

---

## Chapter 3 — Corpus Cleaning & Tokenizer *(in progress)*

**Folder:** [`scripts/ch03-build-tokenizer/`](scripts/ch03-build-tokenizer/)

### Data download and filtering — `01_clean_corpus.py`
Downloads all six splits from Hugging Face. In the training splits, it keeps at most **20 chunks per article**, so a few very long Wikipedia articles cannot dominate the corpus.

### The cleaning library — `cleaning.py`
The library separates two kinds of cleaning, a distinction that matters in every production LLM pipeline:

| | **Type A — Corpus preparation** | **Type B — Normalization** |
|---|---|---|
| **When it runs** | Once, offline | Every time: training **and** inference |
| **What it does** | Deletes leftover citation templates and category lines, drops reference / "See also" sections and near-empty sections, removes duplicate lines | Unicode NFC; removes Arabic diacritics (tashkeel) and tatweel; unifies `أ إ آ → ا` and `ى → ي`; collapses extra spaces |
| **How it's built** | Python and regular expressions | A Hugging Face `normalizers.Sequence` **stored inside the tokenizer** |

The key design choice is that the Type B normalization is saved inside `tokenizer.json`. The text is then normalized the same way when the tokenizer is trained and when a user's prompt is encoded later, so the two can never drift apart.

Ta marbuta (`ة`) is deliberately **kept**: if it were normalized to `ه`, the model could never learn to write `ة`.

---

## Repository Structure

```
jabarti-llm-from-scratch/
├── jabarti_llm/                 # The model package (filled in chapter by chapter)
│   ├── model/                   #   attention, transformer block, GPT, LoRA
│   ├── data/                    #   dataset, batching, chat formatting
│   ├── training/                #   trainer, LR schedule, checkpoints, tracking
│   └── generation/              #   text generation & sampling
├── scripts/
│   ├── ch01-pytorch-intro/
│   ├── ch02-dataset-exploration/
│   └── ch03-build-tokenizer/
├── docs/images/                 # Charts used in this README
├── tests/
├── run_pretrain.py
└── run_finetune_lora.py
```

## Getting Started

```bash
git clone https://github.com/husseinsayedah/jabarti-llm-from-scratch.git
cd jabarti-llm-from-scratch

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -e .
pytest                          # quick check that the setup works
```

The datasets are downloaded from Hugging Face at run time. Data files and model checkpoints are not stored in this repository.

---

## Acknowledgments

A big thank you to **Abu Bakr Soliman ([@bakrianoo](https://www.youtube.com/@bakrianoo))**. His **Jabarti LLM** course guides this project, and his clear step-by-step explanations make building an LLM from scratch achievable.

- 📺 YouTube channel: [youtube.com/@bakrianoo](https://www.youtube.com/@bakrianoo)
- 💻 Original course repository: [github.com/bakrianoo/jabarti-llm-from-scratch](https://github.com/bakrianoo/jabarti-llm-from-scratch)
- 🤗 Dataset: [huggingface.co/datasets/bakrianoo/jabarti-llm-dataset](https://huggingface.co/datasets/bakrianoo/jabarti-llm-dataset)

This repository is my own work through the course: the code, the analysis and the notes are mine as I learn.
