# test_encoder_only.py
import torch
from opentslm.model.encoder.TransformerCNNEncoder import TransformerCNNEncoder

print("Testing encoder only (no LLM backbone)...")
device = torch.device("cpu")

encoder = TransformerCNNEncoder(
    output_dim=128,
    transformer_input_dim=128,
    num_heads=8,
    num_layers=6,
    patch_size=16,
    ff_dim=1024,
    max_patches=1024,
    dropout=0.0,
).to(device)

print(f"Encoder loaded: {sum(p.numel() for p in encoder.parameters()) / 1e6:.2f}M parameters")

# Input must be (B, L) — batch size, sequence length
# Length must be divisible by patch_size (16)
# One week of hourly data = 168 hours
# 168 is not divisible by 16, so we use 160 (10 days of hourly) or 176
# For weekly behavioral data: use 7 days x 24 hours = 168
# Pad to nearest multiple of 16 = 176

seq_len = 176  # 168 padded to next multiple of 16
dummy_input = torch.randn(2, seq_len)  # (batch=2, length=176)

with torch.no_grad():
    output = encoder(dummy_input)

print(f"Input shape:  {dummy_input.shape}")
print(f"Output shape: {output.shape}")
print(f"N patches:    {output.shape[1]}")
print(f"Embed dim:    {output.shape[2]}")
print()

# Now test hooking into intermediate layers
# This is the foundation of your SAE probing pipeline
print("=== Testing representation extraction hooks ===")

activations = {}

def make_hook(layer_name):
    def hook(module, input, output):
        activations[layer_name] = output.detach()
    return hook

# Register hooks on each transformer layer
for i, layer in enumerate(encoder.encoder.layers):
    layer.register_forward_hook(make_hook(f"transformer_layer_{i}"))

# Also hook the patch embedding output
encoder.patch_embed.register_forward_hook(make_hook("patch_embed"))

# Forward pass
with torch.no_grad():
    output = encoder(dummy_input)

print(f"Captured activations from {len(activations)} layers:")
for name, act in activations.items():
    print(f"  {name}: {act.shape}")

print()
print("✅ REPRESENTATION EXTRACTION PIPELINE WORKS")
print("These are the tensors you will feed into your SAE.")