from transformers import AutoTokenizer


class PretrainedTokenizer:
    def __init__(
        self,
        model_name: str = "HuggingFaceTB/SmolLM2-135M"
    ):
        self.enc = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=True
        )

        self.enc.model_max_length = int(1e30)

        self.vocab_size: int = len(self.enc)
        self.eos_id: int = self.enc.eos_token_id

    def encode(self, text: str) -> list[int]:
        return self.enc.encode(
            text,
            add_special_tokens=False
        )

    def decode(self, ids: list[int]) -> str:
        return self.enc.decode(ids)

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return self.enc(
            texts,
            add_special_tokens=False,
            truncation=False,
            padding=False,
            return_attention_mask=False
        )["input_ids"]


if __name__ == "__main__":
    tok = PretrainedTokenizer()

    sample = "Let f(x) = x^2 + 2*x + 1. Find its derivative."
    ids = tok.encode(sample)

    assert max(ids) < tok.vocab_size
    assert tok.decode(ids) == sample

    print(f"Vocab size: {tok.vocab_size}")
    print(f"EOS ID: {tok.eos_id}")
    print(f"Token IDs: {ids}")
    print(f"Decoded: {tok.decode(ids)}")