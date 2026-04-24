import torch
import time
import numpy as np

print("=== OpenTSLM MacBook Sanity Check ===")
print(f"PyTorch version: {torch.__version__}")

# Check device

device = torch.device("cpu")
print("Device: CPU (slowest option)")

# Check available memory
import psutil
ram = psutil.virtual_memory()
print(f"Total RAM: {ram.total / 1e9:.1f} GB")
print(f"Available RAM: {ram.available / 1e9:.1f} GB")
print()

# Try loading the model
print("Loading OpenTSLM Flamingo with Gemma-270M...")
print("This may take a few minutes on first run (downloading weights)...")

try:
    from opentslm.model.llm.OpenTSLMFlamingo import OpenTSLMFlamingo
    
    start = time.time()
    model = OpenTSLMFlamingo(
        cross_attn_every_n_layers=1,
        gradient_checkpointing=False,
        llm_id="google/gemma-3-270m",
        device=str(device),
    ).to(device)
    load_time = time.time() - start
    
    print(f"Model loaded in {load_time:.1f}s")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params / 1e6:.1f}M")
    print()

    # Create dummy behavioral time series
    # Simulating one week of hourly data, 5 behavioral channels
    print("Running forward pass with dummy behavioral data...")
    batch_size = 1
    seq_length = 168  # one week hourly
    n_channels = 5    # phone usage, steps, location, social, sleep
    
    dummy_ts = torch.randn(batch_size, seq_length, n_channels).to(device)
    
    # Create a minimal batch in OpenTSLM format
    dummy_batch = [{
        "pre_prompt": "Given the following behavioral sensor data:",
        "time_series": [dummy_ts[0]],
        "time_series_text": ["This is behavioral sensing data over 7 days sampled hourly with mean=0 and std=1."],
        "post_prompt": "What is the stress level? Answer:",
        "answer": "high"
    }]
    
    start = time.time()
    with torch.no_grad():
        loss = model.compute_loss(dummy_batch)
    inference_time = time.time() - start
    
    print(f"Forward pass completed in {inference_time:.2f}s")
    print(f"Loss value: {loss.item():.4f}")
    print()
    print("✅ SANITY CHECK PASSED")
    print("The model loads and runs on your MacBook.")
    print("You can proceed with representation extraction.")

except MemoryError:
    print("❌ OUT OF MEMORY")
    print("Your MacBook doesn't have enough RAM for this model.")
    print("Consider using Google Colab with a free T4 GPU instead.")
    
except Exception as e:
    print(f"❌ ERROR: {e}")
    print()
    print("Possible causes:")
    print("- OpenTSLM not installed correctly")
    print("- Model format mismatch — check the exact model ID")
    print("- MPS compatibility issue — try setting device to 'cpu' and rerunning")