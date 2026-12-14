"""The unit the assistant reasons over. Every piece of evidence says where it came from."""

from dataclasses import asdict, dataclass

# RECORD      raw dataset transaction(s) or exact aggregates over them
# PREDICTION  model output: risk scores and SHAP reason codes
# ANALYSIS    deterministic computation over records (e.g. detected cycles)
# DOCUMENT    knowledge-base text (typology guidance, procedures, model card)
# SYNTHETIC   template-generated case notes, not real
SOURCE_TYPES = ("RECORD", "PREDICTION", "ANALYSIS", "DOCUMENT", "SYNTHETIC")


@dataclass
class Evidence:
    source_type: str
    source_ref: str  # e.g. "txn:123", "alert:5", "doc:typologies/fan_out.md#0"
    title: str
    content: str
    id: str = ""  # assigned when the prompt is built: E1, E2, ...

    def __post_init__(self):
        if self.source_type not in SOURCE_TYPES:
            raise ValueError(f"unknown source type {self.source_type}")

    def to_dict(self) -> dict:
        return asdict(self)
