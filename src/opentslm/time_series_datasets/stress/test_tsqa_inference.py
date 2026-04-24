# test_tsqa_mcq.py
import sys

import torch
from opentslm import OpenTSLM
from BehaviorDatasetMCQ import DartmouthDatasetMCQ
from opentslm.time_series_datasets.util import extend_time_series_to_match_patch_size_and_aggregate
from torch.utils.data import DataLoader
from opentslm.model_config import PATCH_SIZE

REPO_ID = "OpenTSLM/llama-3.2-1b-tsqa-sp"# Path to your CSV
csv_path = "weeks_daily_7e22b6d9cb821d7004409da02d95cb64_core.csv"


print(f"Loading TSQA model: {REPO_ID}")
device = "cuda" if torch.cuda.is_available() else "cpu"
model = OpenTSLM.load_pretrained(REPO_ID, device=device, enable_lora=True)

# Load with MCQ format
dataset = DartmouthDatasetMCQ(split="train", csv_path=csv_path, EOS_TOKEN=model.get_eos_token())
print(f"✓ Loaded {len(dataset)} samples")

# Test first 5 samples
dataloader = DataLoader(
    dataset,
    batch_size=1,
    shuffle=False,
    collate_fn=lambda batch: extend_time_series_to_match_patch_size_and_aggregate(
        batch, patch_size=PATCH_SIZE
    ),
)

correct = 0
total = 0

print("\n" + "="*80)
print("Testing TSQA model on behavioral data with MCQ format")
print("="*80)

for i, batch in enumerate(dataloader):
    if i >= 5:  # Test first 5 samples
        break
    
    sample = batch[0]
    
    # Generate prediction
    predictions = model.generate(batch, max_new_tokens=10)
    predicted_text = predictions[0].strip()
    
    # Extract just the letter (A-E)
    predicted_letter = predicted_text[0] if predicted_text else ""
    ground_truth = sample['answer']
    
    is_correct = predicted_letter == ground_truth
    correct += is_correct
    total += 1
    
    print(f"\nSample {i+1}:")
    print(f"  Week: {sample['week_start']} to {sample['week_end']}")
    print(f"  Predicted: {predicted_letter} ({predicted_text[:50]})")
    print(f"  Ground truth: {ground_truth} (stress level {sample['stress_numeric']})")
    print(f"  {'✓ CORRECT' if is_correct else '✗ WRONG'}")

print(f"\n" + "="*80)
print(f"Accuracy: {correct}/{total} = {100*correct/total:.1f}%")
print("="*80)

if correct > 0:
    print("\n✓ FEASIBILITY SUCCESS!")
    print("  OpenTSLM can process behavioral data in MCQ format")
else:
    print("\n⚠ Model predictions are random/incorrect")
    print("  This suggests the model hasn't learned relevant patterns")
    print("  Options:")
    print("    1. Extract representations anyway (might still contain signal)")
    print("    2. Fine-tune OpenTSLM on your behavioral dataset")