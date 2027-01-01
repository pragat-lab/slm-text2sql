"""Small shared types with no heavy imports (no torch), so the API can stay light."""

from dataclasses import dataclass


@dataclass
class Generation:
    text: str          # what the model wrote
    latency_s: float   # how long it took, in seconds
