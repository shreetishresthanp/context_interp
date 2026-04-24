"""
compare_with_har.py
Load actual HAR sample and compare with ours
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

from opentslm import OpenTSLM
from opentslm.time_series_datasets.har_cot.HARCoTQADataset import HARCoTQADataset
from opentslm.time_series_datasets.util import extend_time_series_to_match_patch_size_and_aggregate
from opentslm.model_config import PATCH_SIZE
import torch
import numpy as np

print("="*80)
print("Comparing HAR vs Behavioral Data Formats")
print("="*80)

# ============================================================================
# Load Model
# ============================================================================

REPO_ID = "OpenTSLM/llama-3.2-1b-har-sp"
print(f"\n📥 Loading model...")

model = OpenTSLM.load_pretrained(
    REPO_ID, 
    enable_lora=True,
    device="cpu"
)
print("✅ Model loaded")

# ============================================================================
# Test 1: Real HAR Sample (Should Work)
# ============================================================================

print("\n" + "="*80)
print("TEST 1: Real HAR Sample")
print("="*80)

try:
    har_dataset = HARCoTQADataset("test", EOS_TOKEN=model.get_eos_token())
    har_sample = har_dataset[0]
    
    print(f"✅ Loaded HAR sample")
    print(f"   Keys: {har_sample.keys()}")
    print(f"   time_series type: {type(har_sample['time_series'])}")
    print(f"   time_series length: {len(har_sample['time_series'])}")
    print(f"   First series length: {len(har_sample['time_series'][0])}")
    
    # Preprocess
    har_batch = [har_sample]
    har_batch = extend_time_series_to_match_patch_size_and_aggregate(
        har_batch, 
        patch_size=PATCH_SIZE
    )
    
    # Generate
    with torch.no_grad():
        har_output = model.generate(har_batch, max_new_tokens=100)
    
    print(f"\n📤 HAR Output:")
    print("-" * 80)
    print(har_output[0][:200] if len(har_output[0]) > 200 else har_output[0])
    print("-" * 80)
    
    if not har_output[0]:
        print("⚠️  Even HAR sample produces empty output - model issue")
    
except Exception as e:
    print(f"❌ HAR test failed: {e}")
    har_output = None

# ============================================================================
# Test 2: Our Behavioral Sample
# ============================================================================

print("\n" + "="*80)
print("TEST 2: Behavioral Sample (Mimicking HAR)")
print("="*80)

week_features = {
    'phone_duration': [120.0, 130.0, 110.0, 125.0, 140.0, 150.0, 135.0],
    'sedentary_time': [180.0, 200.0, 190.0, 185.0, 175.0, 160.0, 170.0],
    'walking_time': [30.0, 35.0, 40.0, 32.0, 28.0, 45.0, 38.0],
}

def create_behavioral_sample_like_har(features):
    """Create sample that exactly mimics HAR structure"""
    time_series = []
    time_series_text = []
    
    for name, values in features.items():
        vals = np.array(values, dtype=np.float32)
        mean_val = float(vals.mean())
        std_val = float(vals.std())
        std_val = max(std_val, 1e-6)
        
        vals_norm = ((vals - mean_val) / std_val).tolist()
        text = f"The following is {name.replace('_', ' ')}, it has mean {mean_val:.4f} and std {std_val:.4f}:"
        
        time_series.append(vals_norm)
        time_series_text.append(text)
    
    # Copy HAR prompt exactly
    pre_prompt = """
        You are given accelerometer data in all three dimensions. Your task is to classify the activity based on analysis of the data.

        Instructions:
        - Begin by analyzing the time series without assuming a specific label.
        - Think step-by-step about what the observed patterns suggest regarding movement intensity and behavior.
        - Write your rationale as a single, natural paragraph — do not use bullet points, numbered steps, or section headings.
        - Do **not** mention any class label until the final sentence.

        Possible activity labels are:
        biking, lying, running, sitting, standing, walking, walking_down, walking_up.
        
        - Make sure that your last word is the answer. You MUST end your response with "Answer: "
        """
    
    return {
        'time_series': time_series,
        'time_series_names': list(features.keys()),
        'time_series_text': time_series_text,
        'pre_prompt': pre_prompt,
        'post_prompt': 'Rationale:',
    }

our_sample = create_behavioral_sample_like_har(week_features)

print(f"✅ Created behavioral sample")
print(f"   Features: {len(our_sample['time_series'])}")
print(f"   Sequence length: {len(our_sample['time_series'][0])}")

# Preprocess
our_batch = [our_sample]
our_batch = extend_time_series_to_match_patch_size_and_aggregate(
    our_batch, 
    patch_size=PATCH_SIZE
)

# Generate
try:
    with torch.no_grad():
        our_output = model.generate(our_batch, max_new_tokens=100)
    
    print(f"\n📤 Behavioral Output:")
    print("-" * 80)
    print(our_output[0][:200] if len(our_output[0]) > 200 else our_output[0])
    print("-" * 80)
    
    if not our_output[0]:
        print("⚠️  Behavioral sample also produces empty output")
    
except Exception as e:
    print(f"❌ Behavioral test failed: {e}")
    our_output = None

# ============================================================================
# Comparison
# ============================================================================

print("\n" + "="*80)
print("COMPARISON")
print("="*80)

if har_output and har_output[0]:
    print("✅ HAR sample works")
else:
    print("❌ HAR sample fails - model problem")

if our_output and our_output[0]:
    print("✅ Behavioral sample works")
else:
    print("❌ Behavioral sample fails - format problem")

print("="*80)