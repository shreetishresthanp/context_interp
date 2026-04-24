"""
final_format_test_v2.py
Match HAR prompt structure exactly
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

from opentslm import OpenTSLM
from opentslm.time_series_datasets.util import extend_time_series_to_match_patch_size_and_aggregate
from opentslm.model_config import PATCH_SIZE
import torch
import numpy as np

print("="*80)
print("OpenTSLM Behavioral Data - Exact HAR Format")
print("="*80)

# ============================================================================
# Load Model
# ============================================================================

REPO_ID = "OpenTSLM/llama-3.2-1b-har-sp"
print(f"\n📥 Loading model from {REPO_ID}...")

model = OpenTSLM.load_pretrained(
    REPO_ID, 
    enable_lora=True,
    device="cpu"
)
print("✅ Model loaded")
print(f"   EOS token: {model.get_eos_token()}")

# ============================================================================
# Create Sample - EXACT HAR Format
# ============================================================================

print("\n📊 Creating sample with exact HAR format...")

week_features = {
    'phone_duration': [120.0, 130.0, 110.0, 125.0, 140.0, 150.0, 135.0],
    'sedentary_time': [180.0, 200.0, 190.0, 185.0, 175.0, 160.0, 170.0],
    'walking_time': [30.0, 35.0, 40.0, 32.0, 28.0, 45.0, 38.0],
    'conversation_duration': [15.0, 20.0, 18.0, 22.0, 19.0, 25.0, 21.0],
}

def create_sample_exact_har_style(features):
    """Match HAR format EXACTLY"""
    time_series_norm = []
    time_series_text = []
    
    for name, values in features.items():
        vals = np.array(values, dtype=np.float32)
        mean_val = float(vals.mean())
        std_val = float(vals.std())
        std_val = max(std_val, 1e-6)
        
        vals_norm = ((vals - mean_val) / std_val).tolist()
        
        # Match HAR text format EXACTLY
        text = f"The following is {name.replace('_', ' ')}, it has mean {mean_val:.4f} and std {std_val:.4f}:"
        
        time_series_norm.append(vals_norm)
        time_series_text.append(text)
    
    # Match HAR prompt structure EXACTLY
    pre_prompt = """
        You are given behavioral sensing data from multiple sensors. Your task is to classify the stress level based on analysis of the data.

        Instructions:
        - Begin by analyzing the time series without assuming a specific label.
        - Think step-by-step about what the observed patterns suggest regarding behavior and stress.
        - Write your rationale as a single, natural paragraph — do not use bullet points, numbered steps, or section headings.
        - Do **not** mention any class label until the final sentence.

        Possible stress labels are:
        low_stress, mild_stress, moderate_stress, high_stress, extreme_stress.
        
        - Make sure that your last word is the answer. You MUST end your response with "Answer: "
        """
    
    return {
        'time_series': time_series_norm,
        'time_series_names': list(features.keys()),
        'time_series_text': time_series_text,
        'pre_prompt': pre_prompt,
        'post_prompt': 'Rationale:',
    }

sample = create_sample_exact_har_style(week_features)

print("✅ Sample created")
print(f"   Features: {len(sample['time_series'])}")
print(f"   Sequence length: {len(sample['time_series'][0])}")

# ============================================================================
# Preprocess
# ============================================================================

print("\n🔧 Preprocessing...")

batch = [sample]
batch = extend_time_series_to_match_patch_size_and_aggregate(
    batch, 
    patch_size=PATCH_SIZE
)

print("✅ Preprocessing complete")

# Debug: Check what's in the batch
print(f"\n🔍 Batch inspection:")
print(f"   Batch type: {type(batch)}")
print(f"   Batch length: {len(batch)}")
print(f"   Sample keys: {batch[0].keys()}")
if 'time_series' in batch[0]:
    ts = batch[0]['time_series']
    print(f"   time_series type: {type(ts)}")
    if isinstance(ts, torch.Tensor):
        print(f"   time_series shape: {ts.shape}")
        print(f"   time_series dtype: {ts.dtype}")

# ============================================================================
# Generate with Different Parameters
# ============================================================================

print("\n🤖 Attempting generation with multiple strategies...\n")

# Strategy 1: Default generation
print("Strategy 1: Default parameters")
try:
    with torch.no_grad():
        output1 = model.generate(batch, max_new_tokens=200)
    print(f"   Output length: {len(output1[0])}")
    print(f"   Output: {output1[0][:100] if output1[0] else '(empty)'}")
except Exception as e:
    print(f"   ❌ Failed: {e}")
    output1 = None

# Strategy 2: Higher temperature
print("\nStrategy 2: Higher temperature")
try:
    with torch.no_grad():
        output2 = model.generate(
            batch, 
            max_new_tokens=200,
            temperature=1.0,
            do_sample=True,
            top_p=0.9
        )
    print(f"   Output length: {len(output2[0])}")
    print(f"   Output: {output2[0][:100] if output2[0] else '(empty)'}")
except Exception as e:
    print(f"   ❌ Failed: {e}")
    output2 = None

# Strategy 3: Fewer tokens first
print("\nStrategy 3: Shorter generation")
try:
    with torch.no_grad():
        output3 = model.generate(
            batch, 
            max_new_tokens=50,
            temperature=0.8,
            do_sample=True
        )
    print(f"   Output length: {len(output3[0])}")
    print(f"   Output: {output3[0][:100] if output3[0] else '(empty)'}")
except Exception as e:
    print(f"   ❌ Failed: {e}")
    output3 = None

# ============================================================================
# Results
# ============================================================================

print("\n" + "="*80)
print("RESULTS")
print("="*80)

outputs = [output1, output2, output3]
labels = ["Default", "High temp", "Short"]

best_output = None
for label, output in zip(labels, outputs):
    if output and output[0]:
        print(f"\n{label} output:")
        print("-" * 80)
        print(output[0])
        print("-" * 80)
        if not best_output:
            best_output = output[0]

if not best_output:
    print("\n❌ All strategies produced empty output")
    print("\nPossible issues:")
    print("  1. Model checkpoint incompatibility")
    print("  2. Prompt format still wrong")
    print("  3. Model expecting different input structure")
    print("\nNext step: Try loading HAR test dataset to compare")
else:
    print(f"\n✅ SUCCESS! Generated output")

print("="*80)