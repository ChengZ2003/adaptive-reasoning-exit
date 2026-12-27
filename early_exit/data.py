"""Stable nested samples and reserved independent-test sources."""
from pathlib import Path
import random

from .answer import extract_reference_answer
from .io import read_jsonl, write_json, write_jsonl

SOURCES = {
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866",
              "main/train-00000-of-00001.parquet"),
    "math500": ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", "test.jsonl"),
    "gsm8k_test": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866",
                   "main/test-00000-of-00001.parquet"),
    "math500_spare": ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
                      "test.jsonl"),
}


def sample_rows(data, dataset, size, seed, *, skip=0):
    gsm = dataset in ("gsm8k", "gsm8k_test")
    split = "train" if dataset == "gsm8k" else "test"
    canonical_dataset = "gsm8k" if gsm else "math500"
    indices = list(range(len(data)))
    random.Random(seed).shuffle(indices)
    if skip < 0 or not 0 < size <= len(indices) - skip:
        raise ValueError("Invalid sample size")
    for i in indices[skip:skip + size]:
        row = data[i]
        yield {
            "question_id": f"{canonical_dataset}:{split}:{i}", "dataset": canonical_dataset, "split": split,
            "source_index": i, "exploratory": dataset not in ("gsm8k", "gsm8k_test"),
            "question": row["question" if gsm else "problem"],
            "answer": row["answer" if gsm else "solution"],
            "standard_answer": extract_reference_answer(row["answer"]),
        }


def prepare_data(dataset, size, seed, out, skip=0):
    from huggingface_hub import hf_hub_download
    if size < 1:
        raise ValueError("Invalid sample size")
    repo, revision, filename = SOURCES[dataset]
    path = hf_hub_download(repo, filename, repo_type="dataset", revision=revision)
    if dataset in ("gsm8k", "gsm8k_test"):
        from datasets import Dataset
        data = Dataset.from_parquet(path)
    else:
        data = list(read_jsonl(path))
    write_jsonl(out, sample_rows(data, dataset, size, seed, skip=skip))
    write_json(str(Path(out)) + ".source.json", dict(repo=repo, revision=revision, file=filename,
                                                    size=size, seed=seed, skip=skip))
