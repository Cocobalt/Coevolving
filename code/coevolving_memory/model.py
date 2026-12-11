"""Count and clip tokens with the deployed model's tokenizer."""
from pathlib import Path


class TokenCounter:
    def __init__(self, tokenizer_path):
        from tokenizers import Tokenizer
        self.tokenizer = Tokenizer.from_file(str(Path(tokenizer_path) / "tokenizer.json"))

    def count(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def clip(self, text, limit):
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        return self.tokenizer.decode(ids[:max(0, limit)], skip_special_tokens=False)
