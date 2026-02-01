from dataclasses import dataclass

@dataclass(frozen=True)
class Columns:
    timestamp: str = "timestamp"
    robot_id: str = "robot_id"
    event_type: str = "event_type"
    risk_score: str = "risk_score"
    features: str = "features"
    feature_dim: int = 16
