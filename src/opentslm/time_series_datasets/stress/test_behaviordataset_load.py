# test_dartmouth_loading.py
import sys

from BehaviorDataset import DartmouthDataset
from opentslm.time_series_datasets.util import extend_time_series_to_match_patch_size_and_aggregate
from torch.utils.data import DataLoader

# Path to your CSV
csv_path = "weeks_daily_7e22b6d9cb821d7004409da02d95cb64_core.csv"


# Load your dataset
print("Loading dataset...")
dataset = DartmouthDataset(split="train", csv_path=csv_path, EOS_TOKEN="")

print(f"\n✓ Dataset loaded: {len(dataset)} samples")
print(f"✓ First sample keys: {list(dataset[0].keys())}")

# Test dataloader with OpenTSLM's collate function
print("\nTesting dataloader with OpenTSLM collate function...")
dataloader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=False,
    collate_fn=lambda batch: extend_time_series_to_match_patch_size_and_aggregate(
        batch, patch_size=4  # OpenTSLM's default patch size
    ),
)

# Try to load one batch
print("\nLoading first batch...")
try:
    batch = next(iter(dataloader))
    print(f"✓ Batch loaded successfully!")
    print(f"  Batch type: {type(batch)}")
    print(f"  Batch is a list with {len(batch)} elements")
    
    # OpenTSLM returns batches as lists of samples
    if isinstance(batch, list):
        print(f"\n  First sample in batch:")
        first_sample = batch[0]
        print(f"    Keys: {first_sample.keys()}")
        print(f"    Time series shape: {first_sample['time_series'].shape}")
        print(f"    Number of features: {len(first_sample['time_series_names'])}")
        print(f"    Pre-prompt length: {len(first_sample['pre_prompt'])} chars")
        print(f"    Post-prompt: {first_sample['post_prompt']}")
        print(f"    Answer: {first_sample['answer']}")
        
        print(f"\n  Time series info:")
        print(f"    Feature names: {first_sample['time_series_names'][:3]}... ({len(first_sample['time_series_names'])} total)")
        print(f"    Time series shape: {first_sample['time_series'].shape}")
        print(f"    Time series dtype: {first_sample['time_series'].dtype}")
        
    print(f"\n✓ SUCCESS: Dataset is compatible with OpenTSLM!")
    print(f"  Ready for model inference!")
    
except Exception as e:
    print(f"\n✗ ERROR: {e}")
    import traceback
    traceback.print_exc()
