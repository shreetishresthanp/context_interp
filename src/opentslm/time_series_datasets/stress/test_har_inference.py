"""
smoke_test.py
Quick test to verify OpenTSLM works with behavioral data
"""

# Now import everything else
from opentslm import OpenTSLM
from opentslm.time_series_datasets.util import extend_time_series_to_match_patch_size_and_aggregate
from opentslm.model_config import PATCH_SIZE
import torch

print("="*80)
print("OpenTSLM Smoke Test - Behavioral Data")
print("="*80)

# ============================================================================
# Configuration
# ============================================================================

REPO_ID = "OpenTSLM/llama-3.2-1b-tsqa-sp"

# Device selection (CPU for Mac with OpenMP issues)
device = "cpu"  # Force CPU to avoid MPS issues with pretrained model
print(f"\nUsing device: {device}")

# ============================================================================
# Load Model
# ============================================================================

print("\nLoading model...")
try:
    model = OpenTSLM.load_pretrained(REPO_ID, device=device)
    print("✅ Model loaded successfully")
except Exception as e:
    print(f"❌ Model loading failed: {e}")
    exit(1)

# ============================================================================
# Create Synthetic Behavioral Data
# ============================================================================

print("\nCreating synthetic behavioral data...")

# Simulate one week of behavioral patterns
# Values are realistic based on StudentLife dataset
synthetic_sample = {
    'time_series': [
        [120, 130, 110, 125, 140, 150, 135],  # phone_duration (minutes)
        [180, 200, 190, 185, 175, 160, 170],  # sedentary_time (minutes)
        [30, 35, 40, 32, 28, 45, 38],         # walking_time (minutes)
        [15, 20, 18, 22, 19, 25, 21],         # conversation_duration (minutes)
        [5000, 4800, 5200, 4900, 5100, 3200, 3500],  # distance_traveled (meters)
        [8, 9, 7, 8, 10, 5, 6],               # locations_visited (count)
    ],
    'time_series_names': [
        'phone_duration',
        'sedentary_time', 
        'walking_time',
        'conversation_duration',
        'distance_traveled',
        'locations_visited'
    ],
    'time_series_text': [
        'daily phone screen time in minutes',
        'minutes spent in sedentary activity',
        'minutes of walking activity',
        'minutes in face-to-face conversations',
        'total distance traveled in meters',
        'number of unique locations visited'
    ],
    'pre_prompt': 'This is behavioral sensing data from a college student collected over 7 consecutive days.',
    'post_prompt': 'Based on these behavioral patterns, describe this week and identify potential stress indicators. The student reported a stress level of 3 out of 5.'
}

print("✅ Synthetic data created")
print(f"   Features: {len(synthetic_sample['time_series'])}")
print(f"   Days: {len(synthetic_sample['time_series'][0])}")

# ============================================================================
# Preprocess and Generate
# ============================================================================

print("\nPreprocessing data...")
try:
    batch = [synthetic_sample]
    batch = extend_time_series_to_match_patch_size_and_aggregate(
        batch, 
        patch_size=PATCH_SIZE
    )
    print("✅ Preprocessing successful")
except Exception as e:
    print(f"❌ Preprocessing failed: {e}")
    exit(1)

print("\nGenerating output...")
try:
    with torch.no_grad():
        output = model.generate(batch, max_new_tokens=200)
    print("✅ Generation successful")
except Exception as e:
    print(f"❌ Generation failed: {e}")
    exit(1)

# ============================================================================
# Display Results
# ============================================================================

print("\n" + "="*80)
print("GENERATED OUTPUT")
print("="*80)
print(output[0])
print("="*80)

print("\n✅ SMOKE TEST PASSED")
print("\nOpenTSLM successfully processed behavioral time series data!")
print("\nNext steps:")
print("  1. Run on your real StudentLife data")
print("  2. Process multiple weeks from one student")
print("  3. Extract embeddings for SAE analysis")