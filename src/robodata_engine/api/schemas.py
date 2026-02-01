from pydantic import BaseModel
from typing import Optional, List

class LabelIn(BaseModel):
    timestamp: str
    robot_id: str
    label: str  # normal/anomaly/unknown

class LabelsIn(BaseModel):
    items: List[LabelIn]

class HealthOut(BaseModel):
    status: str
