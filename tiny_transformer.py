"""The Tiny Transformer of the case study: model, training samples, training and generation.

Cleaned up from the Colab notebook. Train it with: python tiny_transformer.py
"""

import math
import time

import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from case_study_for_ai_code_comment_generator import (
    MAX_CODE_LENGTH,
    MAX_COMMENT_LENGTH,
    MODEL_NAME,
    build_dataset,
)

D_MODEL = 256
N_LAYERS = 3
N_HEADS = 8
D_FF = 512
DROPOUT = 0.1
BATCH_SIZE = 8
LEARNING_RATE = 1e-4
NUM_EPOCHS = 20


def build_training_data(count=50):
    """Create the mock training samples. They all follow one template and differ only in a number."""
    data = {"code": [], "comment": []}
    for i in range(1, count + 1):
        data["code"].append(
            f"def example_func_{i}(arg1, arg2):\n"
            f"    # This is a sample function number {i}\n"
            f"    result = arg1 * arg2 + {i}\n"
            f"    return result\n"
        )
        data["comment"].append(
            f"Performs a sample operation on two arguments and adds a constant {i} to the product. "
            f"This is comment for function {i}."
        )
    return data


# Inside the model, sequences have the shape (length, batch, d_model).
# Masks are True at the positions that attention must ignore.


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[: x.size(0)]


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.linear_q = nn.Linear(d_model, d_model)
        self.linear_k = nn.Linear(d_model, d_model)
        self.linear_v = nn.Linear(d_model, d_model)
        self.linear_out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def split_heads(self, x):
        """(length, batch, d_model) -> (batch, heads, length, d_k)"""
        return x.transpose(0, 1).reshape(x.size(1), -1, self.n_heads, self.d_k).transpose(1, 2)

    def forward(self, query, key, value, mask):
        q = self.split_heads(self.linear_q(query))
        k = self.split_heads(self.linear_k(key))
        v = self.split_heads(self.linear_v(value))

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_k)
        scores = scores.masked_fill(mask, -1e9)
        x = F.softmax(scores, dim=-1) @ v

        x = x.transpose(1, 2).reshape(query.size(1), -1, self.n_heads * self.d_k)
        return self.dropout(self.linear_out(x)).transpose(0, 1)


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.w_2(F.relu(self.w_1(x))))


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        x = self.norm1(x + self.dropout(self.self_attn(x, x, x, mask)))
        return self.norm2(x + self.dropout(self.feed_forward(x)))


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_output, src_mask, tgt_mask):
        x = self.norm1(x + self.dropout(self.self_attn(x, x, x, tgt_mask)))
        x = self.norm2(x + self.dropout(self.cross_attn(x, enc_output, enc_output, src_mask)))
        return self.norm3(x + self.dropout(self.feed_forward(x)))


class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, n_heads, d_ff, dropout):
        super().__init__()
        self.scale = math.sqrt(d_model)
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        self.layers = nn.ModuleList(EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src, src_mask):
        x = self.dropout(self.pos_encoder(self.embedding(src) * self.scale))
        for layer in self.layers:
            x = layer(x, src_mask)
        return self.norm(x)


class Decoder(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, n_heads, d_ff, dropout):
        super().__init__()
        self.scale = math.sqrt(d_model)
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        self.layers = nn.ModuleList(DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tgt, enc_output, src_mask, tgt_mask):
        x = self.dropout(self.pos_encoder(self.embedding(tgt) * self.scale))
        for layer in self.layers:
            x = layer(x, enc_output, src_mask, tgt_mask)
        return self.norm(x)


class TinyTransformer(nn.Module):
    """A small encoder-decoder. Token ids go in with the shape (batch, length)."""

    def __init__(self, vocab_size, pad_token_id):
        super().__init__()
        self.pad_token_id = pad_token_id
        self.encoder = Encoder(vocab_size, D_MODEL, N_LAYERS, N_HEADS, D_FF, DROPOUT)
        self.decoder = Decoder(vocab_size, D_MODEL, N_LAYERS, N_HEADS, D_FF, DROPOUT)
        self.generator = nn.Linear(D_MODEL, vocab_size)

    def padding_mask(self, ids):
        return (ids == self.pad_token_id)[:, None, None, :]

    def encode(self, src):
        src_mask = self.padding_mask(src)
        return self.encoder(src.T, src_mask), src_mask

    def decode(self, tgt, enc_output, src_mask):
        """Return the logits with the shape (batch, length, vocabulary)."""
        length = tgt.size(1)
        future = torch.ones(length, length, dtype=torch.bool, device=tgt.device).triu(diagonal=1)
        output = self.decoder(tgt.T, enc_output, src_mask, self.padding_mask(tgt) | future)
        return self.generator(output).transpose(0, 1)

    def forward(self, src, tgt):
        return self.decode(tgt, *self.encode(src))


def train_epoch(model, dataloader, optimizer, criterion, device):
    """Train for one epoch with teacher forcing and return the average loss."""
    model.train()
    total_loss = 0.0
    for batch in dataloader:
        src = batch["input_ids"].to(device)
        tgt = batch["labels"].to(device)
        optimizer.zero_grad()
        logits = model(src, tgt[:, :-1])
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)


def train_tiny_transformer(tokenizer, device="cpu", num_epochs=NUM_EPOCHS):
    """Train a new Tiny Transformer on the 50 mock samples. Padding is ignored in the loss."""
    dataset = build_dataset(tokenizer, build_training_data())
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    model = TinyTransformer(len(tokenizer), tokenizer.pad_token_id).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.98), eps=1e-9)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
    for epoch in range(1, num_epochs + 1):
        loss = train_epoch(model, dataloader, optimizer, criterion, device)
        print(f"Epoch {epoch:02} | train loss {loss:.3f}")
    return model


@torch.no_grad()
def generate_comment(model, tokenizer, code, device="cpu", top_k=50):
    """Write a comment token by token with top-k sampling. Return the comment and the seconds it took."""
    model.eval()
    src = tokenizer(
        code, max_length=MAX_CODE_LENGTH, padding="max_length", truncation=True, return_tensors="pt"
    )["input_ids"].to(device)

    start = time.time()
    enc_output, src_mask = model.encode(src)
    tokens = torch.tensor([[tokenizer.bos_token_id]], device=device)
    for _ in range(MAX_COMMENT_LENGTH):
        logits = model.decode(tokens, enc_output, src_mask)[:, -1]
        values, indices = logits.topk(top_k)
        choice = torch.multinomial(F.softmax(values, dim=-1), num_samples=1)
        next_token = indices.gather(1, choice)
        tokens = torch.cat([tokens, next_token], dim=1)
        if next_token.item() == tokenizer.eos_token_id:
            break
    seconds = time.time() - start
    return tokenizer.decode(tokens[0], skip_special_tokens=True), seconds


if __name__ == "__main__":
    torch.manual_seed(0)
    codet5_tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tiny_transformer = train_tiny_transformer(codet5_tokenizer)
    print(generate_comment(tiny_transformer, codet5_tokenizer, build_training_data()["code"][0])[0])
