"""Source data for Ticker's 100-question post-SFT benchmark."""

from . import (
    coding,
    conversation,
    general_knowledge,
    instruction_following,
    logical_reasoning,
    mathematics,
    reading_comprehension,
    scientific_reasoning,
    summarization,
    uncertainty,
)

DOMAIN_MODULES = [
    general_knowledge,
    mathematics,
    logical_reasoning,
    reading_comprehension,
    instruction_following,
    conversation,
    coding,
    scientific_reasoning,
    summarization,
    uncertainty,
]

DOMAIN_NAMES = {
    "general_knowledge": "General knowledge",
    "mathematics": "Mathematics",
    "logical_reasoning": "Logical reasoning",
    "reading_comprehension": "Reading comprehension",
    "instruction_following": "Instruction following",
    "conversational_ability": "Conversational ability",
    "coding_programming": "Coding and programming",
    "scientific_reasoning": "Scientific reasoning",
    "summarization": "Summarization",
    "uncertainty_hallucination": "Uncertainty and hallucination resistance",
}


def all_questions():
    questions = []
    for module in DOMAIN_MODULES:
        questions.extend(module.QUESTIONS)
    return questions
