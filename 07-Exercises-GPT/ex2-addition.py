'''
EX2: Addition
'''

import random
import math
import torch
import torch.nn as nn
from torch.nn import functional as F

# hyperparameters
num_samples = 5000
batch_size = 32 # 64 how many independent sequences will we process in parallel
block_size = 8  # 256 what is the maximum context length for predictions?
max_iters = 3000 # 5000
eval_interval = 100 # 500
learning_rate = 1e-2 # 3e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200
n_embd = 32 # 384
n_head = 4 # 6 every head is 64 dimensional (i.e. 384 / 6 = 64)
n_layer = 3 # 6
dropout = 0.2
# -----------------

torch.manual_seed(1337)

text = ""
for _ in range(num_samples):
    a = random.randint(0,9)
    b = random.randint(0,9)
    c = a + b
    text += f"{a}+{b}={c%10}{c//10}\n"

# here are all the unique characters that occur in this text
chars = sorted(list(set(text)))
vocab_size = len(chars)
# create a mapping from characters to integers
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s] # encoder: take a string, output a list of integers
decode = lambda l: ''.join([itos[i] for i in l]) # decoder: take a list of integers, output a string

# Train and test splits
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9*len(data)) # first 90% will be train, rest val
train_data = data[:n]
val_data = data[n:]

# data loading
def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

# multi-head attention
class ParallelMultiHeadAttention(nn.Module):
    """ multiple heads of self-attention in parallel """

    def __init__(self, block_size, n_embd, num_heads):
        super().__init__()
        self.block_size = block_size
        self.n_embd = n_embd
        self.num_heads = num_heads
        self.head_size = n_embd // num_heads
        self.proj = nn.Linear(n_embd, n_embd, bias=False)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.key = nn.Linear(n_embd, n_embd, bias=False)
        self.query = nn.Linear(n_embd, n_embd, bias=False)
        self.value = nn.Linear(n_embd, n_embd, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
    
    def forward(self, x):
        B,T,E = x.shape
        # get key, query, value
        k = self.key(x)   # (B,T,E)
        q = self.query(x) # (B,T,E)
        v = self.value(x) # (B,T,E)
        
        # reshape to add head dimension, transpose to make heads an additional batch dimension
        # (B,T,E) -> (B,T,Nh,E//Nh) -> (B,Nh,T,E//Nh)
        k = k.unflatten(-1, [self.num_heads, E//self.num_heads]).transpose(1,2)
        q = q.unflatten(-1, [self.num_heads, E//self.num_heads]).transpose(1,2)
        v = v.unflatten(-1, [self.num_heads, E//self.num_heads]).transpose(1,2)

        # scaled attention
        # (B,Nh,T,E//Nh) @ (B,Nh,E//Nh,T) -> (B,Nh,T,T)
        out = q @ k.transpose(-2,-1) * (E // self.num_heads)**-0.5
        
        # masked fill
        out = out.masked_fill(self.tril[:T,:T] == 0, float('-inf'))
        out = F.softmax(out, dim=-1)

        # dropout 1
        out = self.dropout1(out)

        # weighted aggregation of values
        # (B,Nh,T,T) @ (B,Nh,T,E//Nh) -> (B,Nh,T,E//Nh)
        out = out @ v

        # put tokens and heads back so you can combine heads
        # (B,Nh,T,E//Nh) -> (B,T,Nh,E//Nh) -> (B,T,E)
        out = out.transpose(1,2).flatten(-2)

        # projection layer (B,T,E) -> (B,T,E)
        out = self.proj(out)

        # dropout
        # out = self.dropout2(out)
        return out

# feedforward layer
class FeedForward(nn.Module):
    """ a simple linear layer followed by a non-linearity """

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        return self.net(x)

# blocks
class Block(nn.Module):
    """ Transformer block: communication followed by computation """

    def __init__(self, n_embd, n_head):
        # n_embd: embedding dimension, n_head: the number of heads we'd like
        super().__init__()
        head_size = n_embd // n_head
        self.sa = ParallelMultiHeadAttention(block_size=block_size, n_embd=n_embd, num_heads=n_head)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
    
    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

# super simple bigram model
class BigramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # each token directly reads off the logits for the enxt token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd) # final layer norm
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        # idx and targets are both (B,T) tensor of integers
        tok_emb = self.token_embedding_table(idx) # (B,T,C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device)) # (T,C)
        x = tok_emb + pos_emb # (B,T,C)
        x = self.blocks(x) # (B,T,C)
        x = self.ln_f(x) # (B,T,C)
        logits = self.lm_head(x) # (B,T,vocab_size)
        
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)
        
        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx is (B,T) array of indices in the current context
        for _ in range(max_new_tokens):
            # crop idx to the last block_size tokens
            idx_cond = idx[:, -block_size:]
            # get the prediction
            logits, loss = self(idx_cond)
            # focus only on the last time step
            logits = logits[:, -1, :] # becomes (B, C)
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1) # (B, C)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx

model = BigramLanguageModel()
m = model.to(device)

# print the number of parameters in the model
print(sum(p.numel() for p in m.parameters()), ' parameters')

# create a PyTorch optimizer
optimizer = torch.optim.AdamW(m.parameters(), lr=learning_rate)

@torch.no_grad()
def estimate_loss():
   out = {}
   model.eval()
   for split in ['train', 'val']:
      losses = torch.zeros(eval_iters)
      for k in range(eval_iters):
         X, Y = get_batch(split)
         logits, loss = model(X, Y)
         losses[k] = loss.item()
      out[split] = losses.mean()
   model.train()
   return out


# Training loop

for iter in range(max_iters):
    # every once in a while evaluate the loss on train and val sets
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # sample a batch of data
    xb, yb = get_batch('train')

    # evaluate the loss
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# Generate from the model
context = torch.zeros((1,1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))

