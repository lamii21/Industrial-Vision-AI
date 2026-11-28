from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Status = Literal["pending_review", "compliant", "non_compliant"]


class InspectionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    original_filename: str
    sha256: str
    width: int
    height: int
    resized: bool
    model_experiment: str
    model_run: str
    model_architecture: str
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]
    warnings: list[str]
    status: Status
    reviewed_class: str | None
    reviewer: str | None
    reviewed_at: datetime | None
    review_comment: str | None


class InspectionList(BaseModel):
    total: int
    items: list[InspectionOut]


class ReviewIn(BaseModel):
    status: Literal["compliant", "non_compliant"]
    reviewed_class: str = Field(description="defect class confirmed or corrected by the operator")
    reviewer: str = Field(min_length=1, max_length=80)
    comment: str | None = Field(default=None, max_length=2000)


class Stats(BaseModel):
    total: int
    by_status: dict[str, int]
    by_predicted_class: dict[str, int]
    reviewed: int
    agreement_rate: float | None = Field(description="share of reviewed inspections where the operator "
                                                     "confirmed the predicted class")
