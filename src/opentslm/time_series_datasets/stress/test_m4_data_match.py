# debug_data_format.py
import sys

from BehaviorDataset import DartmouthDataset
from BehaviorDatasetCaptioning import DartmouthDatasetCaptioning
from BehaviorDatasetSingleFeature import DartmouthDatasetSingleFeature
from opentslm.time_series_datasets.util import extend_time_series_to_match_patch_size_and_aggregate
from opentslm.model_config import PATCH_SIZE

# Compare your data to M4 format
from opentslm.time_series_datasets.m4 import M4QADataset

print("="*80)
print("COMPARING YOUR DATA TO M4 FORMAT")
print("="*80)

# Load one sample from each
csv_path = "weeks_daily_7e22b6d9cb821d7004409da02d95cb64_core.csv"
behavior_dataset = DartmouthDatasetSingleFeature(split="train", csv_path=csv_path, EOS_TOKEN="")
m4_dataset = M4QADataset(split="train", EOS_TOKEN="")


print("\n1. YOUR BEHAVIORAL DATA (RAW SAMPLE):")
print("-"*80)
behavior_sample = behavior_dataset[0]
print(f"Sample keys: {list(behavior_sample.keys())}")
print(f"\nPre-prompt (first 200 chars): {behavior_sample['pre_prompt'][:200]}...")
print(f"\nPost-prompt: {behavior_sample['post_prompt']}")
print(f"\nAnswer: {behavior_sample['answer']}")
print(f"\nTime series shape: {len(behavior_sample['time_series'])}")
print(f"Time series text (first 3): {behavior_sample['time_series_text'][:3]}")
print(f"Time series names: {behavior_sample.get('time_series_names', 'NOT FOUND')}")

print("\n2. M4 DATA (RAW SAMPLE):")
print("-"*80)
m4_sample = m4_dataset[0]
print(f"Sample keys: {list(m4_sample.keys())}")
print(f"\nPre-prompt: {m4_sample['pre_prompt']}")
print(f"\nPost-prompt: {m4_sample['post_prompt']}")
print(f"\nAnswer (first 200 chars): {m4_sample['answer'][:200]}...")
print(f"\nTime series shape: {len(m4_sample['time_series'])}")
print(f"Time series text (first 1): {m4_sample['time_series_text'][:1]}")

print("\n" + "="*80)
print("3. AFTER BATCHING:")
print("="*80)

# Batch your data
print("\nYour behavioral data:")
behavior_batch = extend_time_series_to_match_patch_size_and_aggregate([behavior_sample], patch_size=PATCH_SIZE)
print(f"  Batch type: {type(behavior_batch)}")
print(f"  Batch length: {len(behavior_batch)}")
if isinstance(behavior_batch, list) and len(behavior_batch) > 0:
    print(f"  Batch[0] keys: {list(behavior_batch[0].keys())}")
    print(f"  Time series shape: {behavior_batch[0]['time_series'].shape}")
    print(f"  Pre-prompt (first 100): {behavior_batch[0]['pre_prompt'][:100]}...")
    print(f"  Post-prompt: {behavior_batch[0]['post_prompt']}")

# Batch M4 data
print("\nM4 data:")
m4_batch = extend_time_series_to_match_patch_size_and_aggregate([m4_sample], patch_size=PATCH_SIZE)
print(f"  Batch type: {type(m4_batch)}")
print(f"  Batch length: {len(m4_batch)}")
if isinstance(m4_batch, list) and len(m4_batch) > 0:
    print(f"  Batch[0] keys: {list(m4_batch[0].keys())}")
    print(f"  Time series shape: {m4_batch[0]['time_series'].shape}")
    print(f"  Pre-prompt: {m4_batch[0]['pre_prompt']}")
    print(f"  Post-prompt: {m4_batch[0]['post_prompt']}")

print("\n" + "="*80)
print("4. KEY DIFFERENCES:")
print("="*80)

print(f"\nPrompt comparison:")
print(f"  Your pre-prompt starts with: '{behavior_sample['pre_prompt'][:50]}...'")
print(f"  M4 pre-prompt: '{m4_sample['pre_prompt']}'")
print(f"  Match: {'✅' if behavior_sample['pre_prompt'] == m4_sample['pre_prompt'] else '❌'}")

print(f"\n  Your post-prompt: '{behavior_sample['post_prompt']}'")
print(f"  M4 post-prompt: '{m4_sample['post_prompt']}'")
print(f"  Match: {'✅' if behavior_sample['post_prompt'] == m4_sample['post_prompt'] else '❌'}")

print(f"\nTime series comparison:")
print(f"  Your shape: {behavior_sample['time_series'].shape}")
print(f"  M4 shape: {m4_sample['time_series'].shape}")
print(f"  Your # features: {behavior_sample['time_series'].shape[0]}")
print(f"  M4 # features: {m4_sample['time_series'].shape[0]}")
print(f"  Match: {'✅' if behavior_sample['time_series'].shape[0] == m4_sample['time_series'].shape[0] else '❌'}")

print("\n" + "="*80)
print("5. ISSUES FOUND:")
print("="*80)

issues = []

# Issue 1: Prompts don't match
if behavior_sample['pre_prompt'] != m4_sample['pre_prompt']:
    issues.append("❌ Pre-prompt doesn't match M4 format")
    issues.append(f"   You: '{behavior_sample['pre_prompt'][:80]}...'")
    issues.append(f"   M4:  '{m4_sample['pre_prompt']}'")

if behavior_sample['post_prompt'] != m4_sample['post_prompt']:
    issues.append("❌ Post-prompt doesn't match M4 format")
    issues.append(f"   You: '{behavior_sample['post_prompt']}'")
    issues.append(f"   M4:  '{m4_sample['post_prompt']}'")

# Issue 2: Multiple time series
if behavior_sample['time_series'].shape[0] != m4_sample['time_series'].shape[0]:
    issues.append(f"❌ Time series count mismatch")
    issues.append(f"   You have {behavior_sample['time_series'].shape[0]} time series")
    issues.append(f"   M4 has {m4_sample['time_series'].shape[0]} time series")
    issues.append(f"   → Your data is MULTIVARIATE, M4 expects UNIVARIATE")

if len(issues) == 0:
    print("✅ No major format issues found")
else:
    for issue in issues:
        print(issue)

print("\n" + "="*80)
print("CONCLUSION:")
print("="*80)
print("""
If you have format mismatches above:
  → Use BehaviorDatasetSingleFeature (already tested - still failed)
  → Change prompts to match M4 exactly
  
But remember: You already tested single-feature with M4 prompts
  → Result: Empty output or parroting
  → This suggests domain gap, not format issue
  
Next: Run test_m4_baseline.py to verify M4 works on M4 data
""")

