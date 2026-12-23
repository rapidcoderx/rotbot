"""
Step 2: a GPT, built by hand.

Same data and training loop as step1_bigram.py. The difference is the model:
characters can now look back at earlier characters through self-attention.

Pieces, from the inside out:
  Head               one self-attention head: each position asks a question (query),
                     every earlier position offers a label (key) and content (value);
                     matching query<->key decides how much content to take.
  MultiHeadAttention several heads side by side, each free to track something different.
  FeedForward        a small MLP applied to each position on its own ("thinking time").
  Block              attention (communicate) + feedforward (compute), with residual
                     connections and layer norm so deep stacks still train.
  GPT                token embedding + position embedding -> N blocks -> scores for the next char.

Run:  python step2_gpt.py            (CPU, ~10-15 minutes, small model, val loss ~1.68)
      python step2_gpt.py --big      (GPU recommended, ~10M params, the classic result)
"""
import sys
import time
import torch
import torch.nn as nn
from torch.nn import functional as F

BIG = "--big" in sys.argv

# ---------------- settings ----------------
if BIG:   # ~10.8M params: needs a GPU (free Colab/Kaggle is fine), ~15 min
    batch_size, block_size, max_iters, eval_interval = 64, 256, 5000, 500
    learning_rate, n_embd, n_head, n_layer, dropout = 3e-4, 384, 6, 6, 0.2
else:     # ~0.8M params: runs on a laptop CPU in ~10-15 minutes
    batch_size, block_size, max_iters, eval_interval = 32, 64, 3000, 500
    learning_rate, n_embd, n_head, n_layer, dropout = 1e-3, 128, 4, 4, 0.1
eval_iters = 100
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(1337)

# ---------------- data (identical to step 1) ----------------
with open("data/input.txt", "r", encoding="utf-8") as f:
    text = f.read()
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]


def get_batch(split):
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
class Head(nn.Module):
    """One head of causal self-attention."""

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # lower-triangular mask: position t may only look at positions <= t
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)      # (B, T, hs)  "what I contain"
        q = self.query(x)    # (B, T, hs)  "what I'm looking for"
        # affinities between every pair of positions, scaled so softmax stays soft
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5          # (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))  # no peeking at the future
        wei = F.softmax(wei, dim=-1)                                  # each row sums to 1
        wei = self.dropout(wei)
        v = self.value(x)    # (B, T, hs)  "what I'll share if you attend to me"
        return wei @ v       # weighted average of earlier values


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Transformer block: communication (attention) then computation (MLP)."""

    def __init__(self, n_embd, n_head):
        super().__init__()
        self.sa = MultiHeadAttention(n_head, n_embd // n_head)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        # "x + ..." is the residual connection: each sublayer adds a correction
        # instead of replacing x, which keeps gradients flowing through deep stacks.
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)  # attention has no sense of order without this
        self.blocks = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok = self.token_embedding_table(idx)                                # (B, T, C)
        pos = self.position_embedding_table(torch.arange(T, device=idx.device))  # (T, C)
        x = self.blocks(tok + pos)
        logits = self.lm_head(self.ln_f(x))                                  # (B, T, vocab)
        if targets is None:
            return logits, None
        B, T, C = logits.shape
        loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]   # can only see the last block_size characters
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


model = GPT().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
print(f"{sum(p.numel() for p in model.parameters())/1e6:.2f}M parameters, device {device}")
print("baseline to beat (step 1 bigram): val loss 2.49")

t0 = time.time()
for it in range(max_iters + 1):
    if it % eval_interval == 0:
        l = estimate_loss(model)
        print(f"step {it:5d}: train {l['train']:.4f}, val {l['val']:.4f}  ({time.time()-t0:.0f}s)")
    xb, yb = get_batch("train")
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

torch.save(model.state_dict(), "step2_gpt.pt")
model.eval()
start = torch.zeros((1, 1), dtype=torch.long, device=device)
print("\n--- sample ---")
print(decode(model.generate(start, max_new_tokens=500, temperature=0.8)[0].tolist()))
