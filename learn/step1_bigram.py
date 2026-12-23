"""
Step 1: the simplest possible language model (a "bigram" model).

It predicts the next character using ONLY the current character.
No memory of anything earlier. This is our baseline: every later
step (attention, transformer) has to beat its validation loss.

Run:  python step1_bigram.py
Needs: data/input.txt  (any plain-text file works)
"""
import torch
import torch.nn as nn
from torch.nn import functional as F

# ---------------- settings ----------------
batch_size = 32       # how many text chunks we train on at once
block_size = 8        # how many characters long each chunk is
max_iters = 3000      # training steps
eval_interval = 500   # how often to print the loss
learning_rate = 1e-2
eval_iters = 200      # batches to average when measuring loss
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(1337)

# ---------------- data ----------------
with open("data/input.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Tokenizer: every unique character gets an integer id.
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]   # val = text the model never trains on


def get_batch(split):
    """Pick random chunks. x is the input, y is the same chunk shifted by one,
    so at every position the target is 'the character that came next'."""
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i : i + block_size] for i in ix])
    y = torch.stack([d[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model):
    model.eval()
    out = {}
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


# ---------------- model ----------------
class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # A lookup table: row i holds the scores (logits) for
        # "which character comes after character i".
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        # idx: (B, T) character ids  ->  logits: (B, T, vocab_size)
        logits = self.token_embedding_table(idx)
        if targets is None:
            return logits, None
        B, T, C = logits.shape
        loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    def generate(self, idx, max_new_tokens):
        # Repeatedly: predict, sample one character, append, repeat.
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            logits = logits[:, -1, :]               # only the last position matters
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


model = BigramLanguageModel(vocab_size).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

print(f"{len(text):,} characters, vocab size {vocab_size}, device {device}")
print(f"random-guess loss would be about {torch.log(torch.tensor(vocab_size)).item():.2f}")

# ---------------- training ----------------
for it in range(max_iters + 1):
    if it % eval_interval == 0:
        l = estimate_loss(model)
        print(f"step {it:5d}: train loss {l['train']:.4f}, val loss {l['val']:.4f}")
    xb, yb = get_batch("train")
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# ---------------- sample ----------------
start = torch.zeros((1, 1), dtype=torch.long, device=device)  # id 0 = newline
print("\n--- sample ---")
print(decode(model.generate(start, max_new_tokens=400)[0].tolist()))
