# SPDX-FileCopyrightText: 2025 Your Institution
# SPDX-License-Identifier: MIT

from BehaviorDataset import DartmouthDataset

class DartmouthDatasetMCQ(DartmouthDataset):
    """
    Multiple-choice question format for TSQA compatibility.
    Inherits all data loading and preprocessing from DartmouthDataset.
    """
    
    def _get_pre_prompt(self, row) -> str:
        """Format as multiple-choice question matching TSQA style"""
        week_start = row["week_start"]
        week_end = row["week_end"]
        
        text = f"""Based on passive behavioral sensing data from a college student during the week of {week_start} to {week_end}, assess the student's stress level.

The data includes daily patterns of phone usage, physical activity, social interactions, and mobility across 7 days.

What is the student's stress level?

A. Not at all stressed
B. A little bit stressed  
C. Somewhat stressed
D. Very much stressed
E. Extremely stressed"""
        
        return text
    
    def _get_post_prompt(self, _row) -> str:
        """TSQA uses 'Answer:' as the trigger"""
        return "Answer:"
    
    def _get_answer(self, row) -> str:
        """Return just the letter (A-E) matching TSQA format"""
        stress_level = int(row["stress"])
        stress_to_letter = {
            1: "A",  # not at all stressed
            2: "B",  # a little bit stressed
            3: "C",  # somewhat stressed
            4: "D",  # very much stressed
            5: "E"   # extremely stressed
        }
        return stress_to_letter.get(stress_level, "C")