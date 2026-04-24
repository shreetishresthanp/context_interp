# BehaviorDatasetSingleFeature.py

from BehaviorDataset import DartmouthDataset
import torch
import json

from opentslm.prompt.text_time_series_prompt import TextTimeSeriesPrompt

class DartmouthDatasetSingleFeature(DartmouthDataset):
    """
    Test M4 with single univariate behavioral feature.
    Most similar to M4's training data format.
    """
    
    def _get_text_time_series_prompt_list(self, row) -> List[TextTimeSeriesPrompt]:
        """Return ONLY phone duration as single time series"""
        daily_values_str = row['phone_duration']
        daily_values = json.loads(daily_values_str)
        
        series = torch.tensor(daily_values, dtype=torch.float32)
        
        mean_val = series.mean().item()
        std_val = series.std().item()
        
        if std_val > 1e-6:
            series_norm = (series - mean_val) / std_val
        else:
            series_norm = series
        
        text_prompt = f"This is the daily phone screen time in seconds, it has mean {mean_val:.4f} and std {std_val:.4f}:"
        
        # Return single time series (like M4)
        return [TextTimeSeriesPrompt(text_prompt, series_norm.tolist())]
    
    def _get_pre_prompt(self, row) -> str:
        return "You are an expert in time series analysis."
    
    def _get_post_prompt(self, row) -> str:
        return "Please generate a detailed caption for this time-series, describing it as accurately as possible."