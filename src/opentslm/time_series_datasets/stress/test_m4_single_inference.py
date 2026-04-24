# test_m4_single_feature.py
import sys

import torch
from opentslm import OpenTSLM
from BehaviorDatasetSingleFeature import DartmouthDatasetSingleFeature
from opentslm.time_series_datasets.util import extend_time_series_to_match_patch_size_and_aggregate
from torch.utils.data import DataLoader
from opentslm.model_config import PATCH_SIZE

REPO_ID = "OpenTSLM/llama-3.2-1b-m4-sp"
csv_path = "weeks_daily_7e22b6d9cb821d7004409da02d95cb64_core.csv"

device = "cuda" if torch.cuda.is_available() else "cpu"
model = OpenTSLM.load_pretrained(REPO_ID, device=device, enable_lora=True)

# Single feature dataset
dataset = DartmouthDatasetSingleFeature(split="train", csv_path=csv_path, EOS_TOKEN=model.get_eos_token())

print("Testing M4 with SINGLE behavioral feature (phone duration only)")
print("="*80)

# Test 3 samples
for i in range(min(3, len(dataset))):
    sample = dataset[i]
    batch = [sample]
    batch = extend_time_series_to_match_patch_size_and_aggregate(batch, patch_size=PATCH_SIZE)
    
    predictions = model.generate(batch, max_new_tokens=512)
    
    print(f"\nSample {i+1}:")
    print(f"  Stress: {sample['stress_numeric']}")
    print(f"  Caption: {predictions[0][:200]}")
    print("-"*80)