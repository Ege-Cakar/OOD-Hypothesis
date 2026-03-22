import math

class Tokenizer:
    def __init__(self):
        self.pad_id = 2
        self.bos_id = 3
        self.eos_id = 4
        self.vocab_size = 25
        
        # Token mapping definitions
        # -1 -> 0
        # +1 -> 1
        # PAD -> 2
        # BOS -> 3
        # EOS -> 4
        # \beta in [5, 15) -> [5, 15)
        # \b in [0, 1) -> [15, 25)

    def encode_beta(self, beta: float) -> int:
        """Map beta in [5, 15) to tokens [5, 15)"""
        if beta < 5:
            return 5
        if beta >= 15:
            return 14
        return int(math.floor(beta)) # Maps [5,6)->5 ... [14,15)->14
        
    def encode_b(self, b: float) -> int:
        """Map b in [0, 1) to tokens [15, 25)"""
        if b < 0:
            return 15
        if b >= 1:
            return 24
        # Scale to 0-9
        return 15 + int(math.floor(b * 10))
        
    def encode_token(self, token: int) -> int:
        """Map -1 to 0, +1 to 1"""
        if token == -1:
            return 0
        if token == 1:
            return 1
        raise ValueError(f"Invalid binary token {token}")

    def decode_token(self, token_id: int) -> int:
        if token_id == 0:
            return -1
        if token_id == 1:
            return 1
        raise ValueError(f"Not a binary token id {token_id}")
