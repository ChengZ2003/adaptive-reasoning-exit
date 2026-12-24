"""Stable nested samples. No GSM8K test file is requested."""
from pathlib import Path
import random

from .answer import extract_reference_answer
from .io import read_jsonl, write_json, write_jsonl

SOURCES = {
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866",
              "main/train-00000-of-00001.parquet"),
    "math500": ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", "test.jsonl"),
}


def sample_rows(data, dataset, size, seed):
    gsm = dataset == "gsm8k"
    split = "train" if gsm else "test"
    indices = list(range(len(data)))
    random.Random(seed).shuffle(indices)
    if not 0 < size <= len(indices):
        raise ValueError("Invalid sample size")
    for i in indices[:size]:
        row = data[i]
        yield {
            "question_id": f"{dataset}:{split}:{i}", "dataset": dataset, "split": split,
            "source_index": i, "exploratory": not gsm,
            "question": row["question" if gsm else "problem"],
            "answer": row["answer" if gsm else "solution"],
            "standard_answer": extract_reference_answer(row["answer"]),
        }


def prepare_data(dataset, size, seed, out):
    from huggingface_hub import hf_hub_download
    if size not in ((5, 30, 300) if dataset == "gsm8k" else (20,)):
        raise ValueError("Use GSM8K 5/30/300 or exploratory MATH-500 20")
    repo, revision, filename = SOURCES[dataset]
    path = hf_hub_download(repo, filename, repo_type="dataset", revision=revision)
    if dataset == "gsm8k":
        from datasets import Dataset
        data = Dataset.from_parquet(path)
    else:
        data = list(read_jsonl(path))
    write_jsonl(out, sample_rows(data, dataset, size, seed))
    write_json(str(Path(out)) + ".source.json", dict(repo=repo, revision=revision, file=filename,
                                                    size=size, seed=seed))
