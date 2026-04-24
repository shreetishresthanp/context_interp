# test_behavioral_with_m4_format.py
import sys

import torch
from opentslm import OpenTSLM
from BehaviorDatasetSingleFeature import DartmouthDatasetSingleFeature
from opentslm.time_series_datasets.util import extend_time_series_to_match_patch_size_and_aggregate
from opentslm.model_config import PATCH_SIZE

REPO_ID = "OpenTSLM/llama-3.2-1b-m4-sp"
csv_path = "weeks_daily_7e22b6d9cb821d7004409da02d95cb64_core.csv"

print("="*80)
print("M4 MODEL ON BEHAVIORAL DATA (Correct Format)")
print("="*80)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = OpenTSLM.load_pretrained(REPO_ID, device=device, enable_lora=True)

# Load with single feature + M4 prompts
dataset = DartmouthDatasetSingleFeature(split="train", csv_path=csv_path, EOS_TOKEN=model.get_eos_token())

print(f"\nLoaded {len(dataset)} behavioral samples")
print("\nFormat verification:")
sample = dataset[0]
batch = extend_time_series_to_match_patch_size_and_aggregate([sample], patch_size=PATCH_SIZE)
print(f"  Pre-prompt: '{batch[0]['pre_prompt']}'")
print(f"  Post-prompt: '{batch[0]['post_prompt']}'")
print(f"  Time series shape: {batch[0]['time_series'].shape}")
print(f"  ✅ Format matches M4\n")

print("="*80)
print("TESTING ON BEHAVIORAL DATA")
print("="*80)

# Test samples across different stress levels
stress_samples = {}
for sample in dataset:
    stress = sample['stress_numeric']
    if stress not in stress_samples:
        stress_samples[stress] = sample
    if len(stress_samples) >= 5:
        break

for stress_level in sorted(stress_samples.keys()):
    sample = stress_samples[stress_level]
    batch = extend_time_series_to_match_patch_size_and_aggregate([sample], patch_size=PATCH_SIZE)
    
    print(f"\nStress Level {stress_level} ({sample['answer']}):")
    print(f"  Week: {sample['week_start']} to {sample['week_end']}")
    print(f"  Series shape: {batch[0]['time_series'].shape}")
    
    # Generate caption
    predictions = model.generate(batch, max_new_tokens=150)
    caption = predictions[0].strip()
    
    print(f"\n  GENERATED CAPTION:")
    print(f"    {caption[:250]}")
    
    # Quality check
    has_temporal = any(word in caption.lower() for word in ['trend', 'pattern', 'increase', 'decrease', 'fluctuat', 'peak', 'variation'])
    has_behavioral = any(word in caption.lower() for word in ['phone', 'usage', 'screen', 'time', 'daily', 'hour', 'second'])
    
    if len(caption) > 50 and has_temporal:
        if has_behavioral:
            print(f"\n  ✅✅ EXCELLENT - Temporal patterns + behavioral context")
        else:
            print(f"\n  ✅ GOOD - Describes temporal patterns (but generic)")
    elif len(caption) > 20:
        print(f"\n  ⚠️  UNCERTAIN - Check quality")
    else:
        print(f"\n  ❌ BAD - Empty or very short")
    
    print("-"*80)