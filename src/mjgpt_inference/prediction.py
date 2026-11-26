from dataclasses import dataclass


@dataclass
class Prediction:
    index: int
    probabilities: list[float]
    logits: list[float] | None = None
    input_text: str | None = None
    trimmed_river_entries: int = 0
    elapsed_ms: float = 0
    training_data: dict | None = None

