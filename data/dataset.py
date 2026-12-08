import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset, interleave_datasets
from tokenizer import PretrainedTokenizer

def get_dataset():
    math_ds = load_dataset(
        "HuggingFaceTB/finemath",
        "finemath-4plus",
        split="train"
    )

    edu_ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        "sample-10BT",
        split="train"
    )

    code_ds = load_dataset(
        "Avelina/python-edu-cleaned",
        split="train"
    )

    return interleave_datasets(
        [
            math_ds.select_columns(["text"]),
            edu_ds.select_columns(["text"]),
            code_ds.select_columns(["text"])
        ],
        probabilities=[0.6, 0.3, 0.1],
        seed=42,
        stopping_strategy="first_exhausted"
    )

def prepare_data(num_tokens):
    dataset = get_dataset()
    tokenizer = PretrainedTokenizer()
    tokens = np.memmap("tokens.bin", dtype=np.uint16, mode='w+', shape=(num_tokens,))

    position = 0
    for batch in dataset.iter(batch_size=1000):
        # Getting list[list[int]]
        ids = tokenizer.encode_batch(batch["text"])
        batch_tokens = []
        for document in ids:
            batch_tokens.extend(document)
            batch_tokens.append(tokenizer.eos_id)

        batch_tokens = batch_tokens[:num_tokens - position]

        tokens[position:position + len(batch_tokens)] = batch_tokens

        position += len(batch_tokens)

        if position >= num_tokens:
            break

    tokens.flush()

    if position < num_tokens:
        raise ValueError(f"Недостаточно данных: {position} токенов")


        
class LLMDataset(Dataset):
    def __init__(self, path, seq_len):
        self.tokens = np.memmap(path, dtype=np.uint16, mode='r')
        self.seq_len = seq_len

    def __len__(self):
        return (len(self.tokens) - 1) // self.seq_len

    def __getitem__(self, idx):
        seq = self.tokens[idx * self.seq_len:(idx + 1) * self.seq_len + 1]
        seq = torch.from_numpy(seq.astype(np.int64))
        x = seq[:-1]
        y = seq[1:]
        return x, y
        