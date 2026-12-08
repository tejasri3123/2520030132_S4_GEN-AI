
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModel

# Load BERT model
model_name = "bert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModel.from_pretrained(
    model_name,
    attn_implementation="eager"
)

model.eval()

# Input sentence
text = "The student is learning Python."

inputs = tokenizer(text, return_tensors="pt")

tokens = tokenizer.convert_ids_to_tokens(
    inputs["input_ids"][0]
)

print("Tokens:", tokens)

# Extract attention weights
with torch.no_grad():
    outputs = model(**inputs, output_attentions=True)

attentions = outputs.attentions

print("Number of layers:", len(attentions))
print("Number of heads:", attentions[0].shape[1])

# Select layer 1
layer = 0

# Display all 12 attention heads
fig, axes = plt.subplots(3, 4, figsize=(16, 12))

for head in range(12):
    attention = attentions[layer][0, head].cpu().numpy()

    ax = axes[head // 4, head % 4]

    ax.imshow(attention, cmap="viridis", vmin=0, vmax=1)

    ax.set_title(f"Attention Head {head + 1}")

    ax.set_xticks(range(len(tokens)))
    ax.set_yticks(range(len(tokens)))

    ax.set_xticklabels(tokens, rotation=45)
    ax.set_yticklabels(tokens)

plt.suptitle("BERT - All 12 Attention Heads", fontsize=16)

plt.tight_layout()
plt.show()

# Display one selected attention matrix
selected_head = 0

print("\nSelected Head:", selected_head + 1)

print(attentions[layer][0, selected_head])

# Verify attention weight sums
print("\nAttention weight sums:")
print(attentions[layer][0, selected_head].sum(dim=-1))
