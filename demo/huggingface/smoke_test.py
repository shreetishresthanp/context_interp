from opentslm import OpenTSLM
import torch

REPO_ID = "OpenTSLM/llama-3.2-1b-har-sp"
print(f"\n📥 Loading model from {REPO_ID}...")
model = OpenTSLM.load_pretrained(
    REPO_ID, 
    enable_lora=True,
    device="cuda" if torch.cuda.is_available() else "cpu"
)

# KEY FIX: Each time series must be univariate (1D)
# If you have 3 features, make 3 separate time series
fake_sample = {
    'time_series': [
        torch.randn(168),  # Feature 1: steps per hour
        torch.randn(168),  # Feature 2: sleep quality 
        torch.randn(168),  # Feature 3: location entropy
    ],
    
    'time_series_names': [
        'Step Count',
        'Sleep Quality', 
        'Location Entropy'
    ],
    
    'time_series_text': [
        'Data from Step Count over 7 days: [time series data]',
        'Data from Sleep Quality over 7 days: [time series data]',
        'Data from Location Entropy over 7 days: [time series data]'
    ],
    
    'pre_prompt': 'Based on the behavioral sensor data, classify the activity pattern.',
    'post_prompt': '\n\nThe activity pattern is:',
    'answer': 'normal daily routine'
}

print("Running inference...")
output = model.generate(
    [fake_sample], 
    max_new_tokens=200,
    temperature=0.7,  # Add some randomness
    do_sample=True    # Enable sampling
)
print("\n=== Model Output ===")
print(output[0])


