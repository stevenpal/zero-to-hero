'''
EX1: The n-dimensional tensor mastery challenge: Combine the `Head` and `MultiHeadAttention` into one class
that processes all the heads in parallel, treating the heads as another batch dimension (answer is in nanoGPT).
'''

import math
import torch
import torch.nn as nn
from torch.nn import functional as F

# hyperparameters
batch_size = 32 # 64 how many independent sequences will we process in parallel
block_size = 8  # 256 what is the maximum context length for predictions?
max_iters = 1000 # 5000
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

with open('../data/input.txt', 'r', encoding='utf-8') as f:
  text = f.read()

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

# head
class Head(nn.Module):
    """ one head of self-attention """

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        B,T,C = x.shape
        k = self.key(x)   # (B,T,C)
        q = self.query(x) # (B,T,C)
        # compute attention scores ("affinities")
        wei = q @ k.transpose(-2,-1) * C**-0.5 # (B,T,C) @ (B,C,T) -> (B,T,T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # (B,T,T)
        wei = F.softmax(wei, dim=-1) # (B,T,T)
        wei = self.dropout(wei)
        # perform the weighted aggregation of the values
        v = self.value(x) # (B,T,C)
        out = wei @ v # (B,T,T) @ (B,T,C) -> (B,T,C)
        return out

# multi-head attention
class MultiHeadAttention(nn.Module):
    """ multiple heads of self-attention in parallel """

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd, bias=False)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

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
        
        # reshape to add head dimension
        k = k.view(B, self.num_heads, T, E // self.num_heads) # (B,Nh,T,E//Nh)
        q = q.view(B, self.num_heads, T, E // self.num_heads) # (B,Nh,T,E//Nh)
        v = v.view(B, self.num_heads, T, E // self.num_heads) # (B,Nh,T,E//Nh)
        
        # attention - (B,Nh,T,E//Nh) @ (B,Nh,E//Nh,T) -> (B,Nh,T,T)
        wei = q @ k.transpose(-2,-1) * (E // self.num_heads)**-0.5
        
        # masked fill
        wei = wei.masked_fill(self.tril[:T,:T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)

        # dropout 1
        out = self.dropout1(wei)

        # weighted aggregation of values - (B,Nh,T,T) @ (B,Nh,T,E//Nh) -> (B,Nh,T,E//Nh)
        out = wei @ v
        out = out.view(B,T,E)

        # projection layer (B,T,E) -> (B,T,E)
        out = self.proj(out)

        # dropout
        out = self.dropout2(out)
        return out

# multi-head attention
class ParallelMultiHeadAttention2(nn.Module):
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
        
        # reshape to add head dimension
        # (B,T,E) -> (B,T,Nh,E//Nh) -> (B,Nh,T,E//Nh)
        k = k.unflatten(-1, [self.num_heads, E//self.num_heads]).transpose(1,2)
        q = q.unflatten(-1, [self.num_heads, E//self.num_heads]).transpose(1,2)
        v = v.unflatten(-1, [self.num_heads, E//self.num_heads]).transpose(1,2)
        """
        k = k.view(B, T, self.num_heads, E // self.num_heads).transpose(1,2)
        q = q.view(B, T, self.num_heads, E // self.num_heads).transpose(1,2)
        v = v.view(B, T, self.num_heads, E // self.num_heads).transpose(1,2)

        # attention - (B,Nh,T,E//Nh) @ (B,Nh,E//Nh,T) -> (B,Nh,T,T)
        wei = q @ k.transpose(-2,-1) * (E // self.num_heads)**-0.5
        
        # masked fill
        wei = wei.masked_fill(self.tril[:T,:T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)

        # dropout 1
        out = self.dropout1(wei)

        # weighted aggregation of values - (B,Nh,T,T) @ (B,Nh,T,E//Nh) -> (B,Nh,T,E//Nh)
        out = wei @ v
        """
        out = F.scaled_dot_product_attention(query=q, key=k, value=v, dropout_p=dropout, is_causal=True)

        # (B,Nh,T,E//Nh) -> (B,T,Nh,E//Nh)
        out = out.transpose(1,2).flatten(-2)
        # (B,T,Nh,E//Nh) -> (B,T,E)
        # out = out.reshape(B,T,E)

        # projection layer (B,T,E) -> (B,T,E)
        out = self.proj(out)

        # dropout
        out = self.dropout2(out)
        return out

# MODIFIED FROM NANOGPT to see if it performs better ...
class CausalSelfAttention(nn.Module):

    def __init__(self, block_size, n_embd, n_head, dropout):
        super().__init__()
        # assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
        # output projection
        self.c_proj = nn.Linear(n_embd, n_embd, bias=False)
        # regularization
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        self.n_head = n_head
        self.n_embd = n_embd
        self.dropout = dropout
        # flash attention make GPU go brrrrr but support is only in PyTorch >= 2.0
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if not self.flash:
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            # causal mask to ensure that attention is only applied to the left in the input sequence
            self.register_buffer("bias", torch.tril(torch.ones(block_size, block_size))
                                        .view(1, 1, block_size, block_size))

    def forward(self, x):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v  = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

        # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        if self.flash:
            # efficient attention using Flash Attention CUDA kernels
            y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0, is_causal=True)
        else:
            # manual implementation of attention
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y

class KaggleMultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, block_size, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads==0, "d_out must be divisibel by n_heads"
        
        self.d_out=d_out
        self.num_heads=num_heads
        self.head_dim=d_out//num_heads # reduce the projection dim to match desired output dim
        
        self.W_query=nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key=nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value=nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj=nn.Linear(d_out, d_out) # linear layer to combine head outputs
        self.dropout=nn.Dropout(dropout)
        self.register_buffer('mask', torch.triu(torch.ones(block_size, block_size), diagonal=1))
    
    def forward(self, x):
        b, num_tokens, d_in=x.shape
        
        keys=self.W_key(x) # shape:(b, num_tokens, d_out)
        queries=self.W_query(x)
        values=self.W_value(x)
        
        # we implicitly split the matrix by adding a `num_heads` dimension
        # Untoll last dim: (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
        keys=keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values=values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries=queries.view(b, num_tokens, self.num_heads, self.head_dim)
        
        # transpose" (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        keys=keys.transpose(1,2)
        queries=queries.transpose(1,2)
        values=values.transpose(1,2)
        
        # compute scaled dot-product attention (aka self-attention) with a causal mask
        attn_scores=queries@keys.transpose(2,3) # dot product for each head
        #original mask truncated to the number of tokens and converted to boolean
        mask_bool=self.mask.bool()[:num_tokens, :num_tokens]
        
        # unsqueeze the mask twice to match dimensions
        mask_unsqueezed=mask_bool.unsqueeze(0).unsqueeze(0)
        
        # use the unsqueezed mask to fill attention scores
        attn_scores.masked_fill_(mask_unsqueezed, -torch.inf)
        
        attn_weights=torch.softmax(attn_scores/self.d_out**0.5, dim=-1)
        attn_weights=self.dropout(attn_weights)
        
        # shape: (b, num_tokens, num_heads, head_dim)
        context_vec=(attn_weights@values).transpose(1,2)
        
        # combine heads, where self.d_out=self.num_leads * self.head_dim
        context_vec=context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec=self.out_proj(context_vec) # optional projection
        
        return context_vec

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
        # self.sa = MultiHeadAttention(n_head, head_size)
        # self.sa = ParallelMultiHeadAttention(block_size=block_size, n_embd=n_embd, num_heads=n_head)
        self.sa = ParallelMultiHeadAttention2(block_size=block_size, n_embd=n_embd, num_heads=n_head)
        # self.sa = CausalSelfAttention(block_size=block_size, n_embd=n_embd, n_head=n_head, dropout=dropout)
        # self.sa = KaggleMultiHeadAttention(block_size=block_size, d_in=n_embd, d_out=n_embd, dropout=dropout, num_heads=n_head)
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

