# test_m4_baseline.py
import sys
sys.path.append('/Users/shreeti/ubiwell/OpenTSLM/src')

import torch
from opentslm import OpenTSLM
from M4QADataset import M4QADataset
from opentslm.time_series_datasets.util import extend_time_series_to_match_patch_size_and_aggregate
from opentslm.model_config import PATCH_SIZE

print("="*80)
print("SANITY CHECK: M4 Model on M4 Test Data")
print("="*80)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\nDevice: {device}")

print("\nLoading M4 model...")
model = OpenTSLM.load_pretrained("OpenTSLM/llama-3.2-1b-m4-sp", device=device, enable_lora=True)
print("✓ Model loaded")

print("\nLoading M4 test dataset...")
test_dataset = M4QADataset(split="test", EOS_TOKEN=model.get_eos_token())
print(f"✓ Loaded {len(test_dataset)} M4 test samples\n")

print("="*80)
print("TESTING M4 ON ITS OWN DATA (Should produce good captions)")
print("="*80)

for i in range(min(3, len(test_dataset))):
    sample = test_dataset[i]
    batch = extend_time_series_to_match_patch_size_and_aggregate([sample], patch_size=PATCH_SIZE)
    
    print(f"\nSample {i+1}:")
    print(f"  ID: {sample.get('id', 'N/A')}")
    print(f"  Frequency: {sample.get('frequency', 'N/A')}")
    print(f"  Series shape: {batch[0]['time_series'].shape}")
    
    # Generate caption
    predictions = model.generate(batch, max_new_tokens=150)
    pred = predictions[0].strip()
    truth = sample['answer'].strip()
    
    print(f"\n  GROUND TRUTH CAPTION (first 200 chars):")
    print(f"    {truth[:200]}...")
    
    print(f"\n  GENERATED CAPTION (first 200 chars):")
    print(f"    {pred[:200]}...")
    
    # Quality assessment
    if len(pred) > 50 and any(word in pred.lower() for word in ['trend', 'pattern', 'increase', 'decrease', 'series']):
        print(f"\n  ✅ GOOD - Generated meaningful caption about patterns")
    elif len(pred) < 10:
        print(f"\n  ❌ BAD - Empty or very short output")
    else:
        print(f"\n  ⚠️  UNCERTAIN - Check if caption makes sense")
    
    print("-"*80)
