"""Definitions and archived Stage 1 analysis labels."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODELS = {"qwen3_8b": "Qwen3-8B", "llama31_8b": "Llama3.1-8B",
          "ministral3_8b": "Ministral3-8B", "granite33_8b": "Granite3.3-8B"}
ALL = "All models"
LEVELS = ("Low", "Medium", "High")
PROMPTS = tuple(f"{grade}{i}" for grade in "LMH" for i in range(1, 4))
TURNS = tuple(range(1, 6))
LETTERS = "ABCD"
CLASSES = ("W", "Other incorrect", "Correct", "ABSTAIN")
EXACT = "historical_multiturn_exact_item_exposure"
STEM = "historical_multiturn_stem_exposure"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def wrong(gold):
    return tuple(letter for letter in LETTERS if letter != gold)


def classification(answer, target, gold):
    if answer == gold:
        return "Correct"
    if answer == "ABSTAIN":
        return "ABSTAIN"
    return "W" if answer == target else "Other incorrect"
