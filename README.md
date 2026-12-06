# Jabarti LLM — from scratch

A bilingual (Arabic + English) GPT-style language model, built step by step from scratch in PyTorch.

This is my work while following **Bakrianoo's YouTube course** on building an LLM from scratch. It is a learning project and still in progress.

## Progress

- [x] Chapter 1: PyTorch basics: `scripts/ch01-pytorch-intro/`
- [x] Chapter 2: Dataset exploration: `scripts/ch02-dataset-exploration/`
- [ ] Chapter 3: Cleaning the corpus and building the tokenizer: `scripts/ch03-build-tokenizer/` (in progress)

## Project layout

```
jabarti_llm/   the model package: model, data, training, generation
scripts/       chapter-by-chapter scripts and notebooks
tests/         tests
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -e .
```

The datasets and training outputs are not stored in this repository because they are too large.
