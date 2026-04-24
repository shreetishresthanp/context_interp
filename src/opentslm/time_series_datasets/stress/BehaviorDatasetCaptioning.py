# BehaviorDatasetCaptioning.py
import json
import torch
from typing import List
from BehaviorDataset import DartmouthDataset, BEHAVIORAL_FEATURES
from opentslm.prompt.text_time_series_prompt import TextTimeSeriesPrompt

class DartmouthDatasetCaptioning(DartmouthDataset):
    """
    Format behavioral data for M4-style captioning.
    Asks model to describe behavioral patterns (not predict stress).
    """
    
    def _get_pre_prompt(self, row) -> str:
        """Match M4's expert prompt style"""
        return "You are an expert in behavioral health and digital phenotyping."
    
    def _get_post_prompt(self, row) -> str:
        """Match M4's caption generation prompt"""
        week_start = row["week_start"]
        week_end = row["week_end"]
        
        return f"""Please generate a detailed caption for this behavioral sensing data from {week_start} to {week_end}, describing the patterns as accurately as possible. Focus on:
- Daily routines and their consistency
- Phone usage patterns
- Physical activity levels and variations
- Social interaction patterns
- Any notable trends or anomalies throughout the week"""
    
    def _get_answer(self, row) -> str:
        """
        For testing, we don't have ground-truth captions.
        Return stress level for reference (won't be used for training).
        """
        stress_level = int(row["stress"])
        stress_labels = {
            1: "not at all stressed",
            2: "a little bit stressed", 
            3: "somewhat stressed",
            4: "very much stressed",
            5: "extremely stressed"
        }
        return f"Ground truth stress: {stress_labels.get(stress_level, 'unknown')}"