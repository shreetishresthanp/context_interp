# SPDX-FileCopyrightText: 2025 Your Institution
# SPDX-License-Identifier: MIT

import pandas as pd
import json
import torch
from typing import List, Tuple, Literal
from datasets import Dataset
from opentslm.prompt.text_time_series_prompt import TextTimeSeriesPrompt
from opentslm.time_series_datasets.QADataset import QADataset


# Feature names and descriptions for the behavioral sensing data
BEHAVIORAL_FEATURES = {
    'phone_duration': 'Daily phone screen time in seconds',
    'phone_unlocks': 'Daily phone unlock count',
    'sedentary_time': 'Daily sedentary time in seconds',
    'walking_time': 'Daily walking time in seconds',
    'running_time': 'Daily running time in seconds',
    'conversation_duration': 'Daily conversation duration in seconds',
    'conversation_count': 'Daily conversation count',
    'distance_traveled': 'Daily distance traveled in meters'
}


class DartmouthDataset(QADataset):
    def __init__(
        self, 
        split: Literal["train", "test", "validation"], 
        csv_path: str,
        EOS_TOKEN: str = "",
        format_sample_str: bool = False,
        time_series_format_function=None
    ):
        """
        Args:
            split: 'train', 'validation', or 'test'
            csv_path: Path to the Dartmouth CSV file
            EOS_TOKEN: End of sequence token
            format_sample_str: Whether to format samples as strings
            time_series_format_function: Optional function to format time series
        """
        self.csv_path = csv_path
        super().__init__(split, EOS_TOKEN, format_sample_str, time_series_format_function)
    
    def _load_splits(self) -> Tuple[Dataset, Dataset, Dataset]:
        # Load CSV
        df = pd.read_csv(self.csv_path)
        
        # Keep only weeks with complete sensor data (week_id < 26)
        # Based on visual inspection: weeks 26+ have sedentary_time=86399 (missing data marker)
        df = df[df['week_id'] < 26].reset_index(drop=True)
        
        # Remove any rows with missing stress labels
        df = df[df['stress'].notna()].reset_index(drop=True)
        
        print(f"Loaded {len(df)} weeks with valid behavioral data and stress labels")
    
        
        # Convert to HuggingFace Dataset
        dataset = Dataset.from_pandas(df)
        
        # Split into train/val/test (80/10/10)
        TEST_FRAC = 0.1
        VAL_FRAC = 0.1
        
        train_val, test = dataset.train_test_split(
            test_size=TEST_FRAC, seed=42
        ).values()
        
        train, val = train_val.train_test_split(
            test_size=VAL_FRAC / (1 - TEST_FRAC), seed=42
        ).values()
        
        return train, val, test

    def _get_answer(self, row) -> str:
        """
        Get the stress level answer.
        
        Args:
            row: Dataset row
            
        Returns:
            Stress level as a string
        """
        stress_level = int(row["stress"])
        stress_labels = {
            1: "not at all stressed",
            2: "a little bit stressed", 
            3: "somewhat stressed",
            4: "very much stressed",
            5: "extremely stressed"
        }
        return stress_labels.get(stress_level, f"stress level {stress_level}")

    def _get_pre_prompt(self, row) -> str:
        """
        Get the pre-prompt text with task instructions.
        
        Args:
            row: Dataset row
            
        Returns:
            Pre-prompt text
        """
        week_start = row["week_start"]
        week_end = row["week_end"]
        
        text = f"""
        You are given passive behavioral sensing data from a college student during the week of {week_start} to {week_end}.
        The data includes daily phone usage patterns, physical activity levels, social interactions, and mobility behaviors across 7 days.
        
        Your task is to assess the student's stress level based on analysis of these behavioral patterns.
        
        Instructions:
        - Begin by analyzing the behavioral patterns without assuming a specific stress level.
        - Think step-by-step about what the observed patterns suggest regarding the student's wellbeing.
        - Consider patterns like: changes in phone usage, activity disruption, social withdrawal, mobility restrictions.
        - Look for day-to-day variations and overall weekly trends.
        - Write your rationale as a single, natural paragraph — do not use bullet points, numbered steps, or section headings.
        - Do **not** mention the stress level until the final sentence.
        
        Possible stress levels are:
        not at all stressed, a little bit stressed, somewhat stressed, very much stressed, extremely stressed.
        
        - Make sure that your last words are "Stress level: [your answer]"
        """
        return text

    def _get_post_prompt(self, _row) -> str:
        """
        Get the post-prompt text.
        
        Args:
            _row: Dataset row (unused)
            
        Returns:
            Post-prompt text
        """
        return "Rationale:"

    def _get_text_time_series_prompt_list(self, row) -> List[TextTimeSeriesPrompt]:
        """
        Convert the behavioral features into a list of TextTimeSeriesPrompt objects.
        
        Each behavioral feature becomes a 7-day time series (one value per day).
        
        Args:
            row: Dataset row
            
        Returns:
            List of TextTimeSeriesPrompt objects
        """
        prompts = []
        
        for feature_name, feature_desc in BEHAVIORAL_FEATURES.items():
            # Parse the JSON array string to get daily values
            daily_values_str = row[feature_name]
            daily_values = json.loads(daily_values_str)
            
            # Convert to tensor (shape: [7])
            series = torch.tensor(daily_values, dtype=torch.float32)
            
            # Check for invalid data
            if torch.isnan(series).any() or torch.isinf(series).any():
                print(f"❌ Invalid data detected in Dartmouth sample")
                print(f"Week: {row['week_start']} to {row['week_end']}")
                print(f"Feature: {feature_name}")
                print(f"Series: {series}")
                raise ValueError(f"Invalid data detected in {feature_name}")
            
            # Normalize across the 7 days
            mean_val = series.mean().item()
            std_val = series.std().item()
            
            # Handle zero or very small standard deviations
            min_std = 1e-6
            if std_val < min_std:
                std_val = min_std
                series_norm = series  # No variation, keep original
            else:
                series_norm = (series - mean_val) / std_val
            
            # Check for NaN/Inf after normalization
            if torch.isnan(series_norm).any() or torch.isinf(series_norm).any():
                print(f"❌ NaN/Inf detected after normalization")
                print(f"Week: {row['week_start']} to {row['week_end']}")
                print(f"Feature: {feature_name}")
                print(f"Original series: {series}")
                print(f"Mean: {mean_val}, Std: {std_val}")
                print(f"Normalized series: {series_norm}")
                raise ValueError(f"NaN/Inf detected after normalization in {feature_name}")
            
            # Create prompt with feature description and statistics
            text_prompt = f"{feature_desc}, it has mean {mean_val:.4f} and std {std_val:.4f}:"
            prompts.append(TextTimeSeriesPrompt(text_prompt, series_norm.tolist()))
        
        return prompts

    @staticmethod
    def get_labels() -> List[str]:
        """
        Return the list of all possible stress level labels.
        
        Returns:
            List of stress level strings
        """
        return [
            "not at all stressed",
            "a little bit stressed",
            "somewhat stressed",
            "very much stressed",
            "extremely stressed"
        ]
    def _format_sample(self, row):
        """
        Format a single sample, adding additional fields if needed.
        
        Args:
            row: Dataset row
            
        Returns:
            Formatted sample dictionary
        """
        sample = super()._format_sample(row)
        
        # Add metadata
        sample["stress_numeric"] = int(row["stress"])
        sample["week_start"] = row["week_start"]
        sample["week_end"] = row["week_end"]
        
        # Add time_series_names (list of feature names)
        sample["time_series_names"] = list(BEHAVIORAL_FEATURES.keys())
        
        return sample
    


if __name__ == "__main__":
    # Update this path to your CSV file
    csv_path = "weeks_daily_7e22b6d9cb821d7004409da02d95cb64_core.csv"
    
    # Create datasets
    print("Loading datasets...")
    dataset_train = DartmouthDataset(split="train", csv_path=csv_path, EOS_TOKEN="")
    dataset_val = DartmouthDataset(split="validation", csv_path=csv_path, EOS_TOKEN="")
    dataset_test = DartmouthDataset(split="test", csv_path=csv_path, EOS_TOKEN="")
    
    print(f"\nDataset sizes:")
    print(f"  Train: {len(dataset_train)}")
    print(f"  Validation: {len(dataset_val)}")
    print(f"  Test: {len(dataset_test)}")
    
    # Check stress distribution
    from collections import Counter
    
    train_stress = Counter([sample['answer'] for sample in dataset_train])
    val_stress = Counter([sample['answer'] for sample in dataset_val])
    test_stress = Counter([sample['answer'] for sample in dataset_test])
    
    print(f"\nStress distribution:")
    print(f"  Train: {dict(train_stress)}")
    print(f"  Validation: {dict(val_stress)}")
    print(f"  Test: {dict(test_stress)}")
    
    # Show sample data
    if len(dataset_train) > 0:
        print("\n" + "="*80 + "\n")
        print("Sample from training set:")
        sample = dataset_train[0]
        
        print(f"\nSample keys: {list(sample.keys())}")
        print(f"\nWeek: {sample['week_start']} to {sample['week_end']}")
        print(f"Stress level (numeric): {sample['stress_numeric']}")
        print(f"Stress level (text): {sample['answer']}")
        
        print(f"\nPre-prompt (first 400 chars):")
        print(sample['pre_prompt'][:400] + "...")
        
        print(f"\nPost-prompt:")
        print(sample['post_prompt'])
        print(sample.keys())
        print(f"\nNumber of time series: {len(sample['time_series_text'])}")
        print(sample['time_series_text'])
        
        # print(f"\nFirst 3 time series prompts:")
        # for i, prompt in enumerate(sample['time_series_text'][:3]):
        #     print(prompt)
        #     print(f"  {i+1}. {prompt}")
        #     print(f"     Data (7 days): {[f'{v:.2f}' for v in prompt.time_series]}")