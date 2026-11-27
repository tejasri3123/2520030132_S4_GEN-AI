import torch
import torch.nn as nn
import torch.nn.functional as F

# Scaled Dot-Product Attention
def scaled_dot_product_attention(Q, K, V):
    d_k = Q.size(-1)

    scores = torch.matmul(Q, K.transpose(-2, -1))
    scores = scores / torch.sqrt(torch.tensor(d_k, dtype=torch.float32))

    attention_weights = F.softmax(scores, dim=-1)
    output = torch.matmul(attention_weights, V)

    return output, attention_weights


# Multi-Head Attention
class MultiHeadAttention(nn.Module):
    def __init__(self, embed_size, num_heads):
        super().__init__()

        self.embed_size = embed_size
        self.num_heads = num_heads
        self.head_dim = embed_size // num_heads

        assert embed_size % num_heads == 0

        self.query = nn.Linear(embed_size, embed_size)
        self.key = nn.Linear(embed_size, embed_size)
        self.value = nn.Linear(embed_size, embed_size)
        self.fc_out = nn.Linear(embed_size, embed_size)

    def forward(self, x):
        batch_size, seq_length, embed_size = x.shape

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        Q = Q.reshape(batch_size, seq_length, self.num_heads, self.head_dim)
        K = K.reshape(batch_size, seq_length, self.num_heads, self.head_dim)
        V = V.reshape(batch_size, seq_length, self.num_heads, self.head_dim)

        Q = Q.permute(0, 2, 1, 3)
        K = K.permute(0, 2, 1, 3)
        V = V.permute(0, 2, 1, 3)

        output, weights = scaled_dot_product_attention(Q, K, V)

        output = output.permute(0, 2, 1, 3).contiguous()
        output = output.reshape(batch_size, seq_length, embed_size)

        return self.fc_out(output), weights


# Example execution
torch.manual_seed(42)

batch_size = 1
seq_length = 4
embed_size = 8
num_heads = 2

x = torch.rand(batch_size, seq_length, embed_size)

attention_output, attention_weights = scaled_dot_product_attention(x, x, x)

print("Scaled Dot-Product Attention Output:")
print(attention_output)

print("\nAttention Weights:")
print(attention_weights)

multi_head = MultiHeadAttention(embed_size, num_heads)

multi_output, multi_weights = multi_head(x)

print("\nMulti-Head Attention Output:")
print(multi_output)

print("\nMulti-Head Attention Weights:")
print(multi_weights)