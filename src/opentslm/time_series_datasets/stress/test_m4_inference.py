# test_m4_behavioral_captioning.py
import sys

import torch
from opentslm import OpenTSLM
from BehaviorDatasetCaptioning import DartmouthDatasetCaptioning
from opentslm.time_series_datasets.util import extend_time_series_to_match_patch_size_and_aggregate
from torch.utils.data import DataLoader
from opentslm.model_config import PATCH_SIZE

# Use M4 captioning model
REPO_ID = "OpenTSLM/llama-3.2-1b-m4-sp"
csv_path = "weeks_daily_7e22b6d9cb821d7004409da02d95cb64_core.csv"

print(f"Loading M4 captioning model: {REPO_ID}")
device = "cuda" if torch.cuda.is_available() else "cpu"
model = OpenTSLM.load_pretrained(REPO_ID, device=device, enable_lora=True)

# Load dataset with captioning format
dataset = DartmouthDatasetCaptioning(split="train", csv_path=csv_path, EOS_TOKEN=model.get_eos_token())
print(f"✓ Loaded {len(dataset)} samples\n")

# Select samples across different stress levels
stress_samples = {}
for sample in dataset:
    stress_level = sample['stress_numeric']
    if stress_level not in stress_samples and len(stress_samples) < 5:
        stress_samples[stress_level] = sample

print("="*100)
print("M4 MODEL: BEHAVIORAL PATTERN DESCRIPTIONS")
print("="*100)

for stress_level in sorted(stress_samples.keys()):
    sample = stress_samples[stress_level]
    
    # Create batch
    batch = [sample]
    batch = extend_time_series_to_match_patch_size_and_aggregate(batch, patch_size=PATCH_SIZE)
    
    print(f"\n{'='*100}")
    print(f"STRESS LEVEL {stress_level}: {sample['answer']}")
    print(f"Week: {sample['week_start']} to {sample['week_end']}")
    print(f"-"*100)
    
    # Generate caption
    print(f"\nGenerating caption...")
    predictions = model.generate(batch, max_new_tokens=1000)
    caption = predictions[0]
    
    print(f"\nGENERATED BEHAVIORAL DESCRIPTION:")
    print(f"{caption}")
    print(f"{'='*100}\n")


