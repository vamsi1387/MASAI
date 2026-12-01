"""Part D Pydantic schemas, shared by extract_tickets.py and copilot.py."""
from typing import Literal

from pydantic import BaseModel, Field


class TicketRecord(BaseModel):
    """Part D task 3: structured fields extracted from one support ticket."""
    subscriber_id: str | None = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


class RetentionBrief(BaseModel):
    """Part D task 5: one retention brief for an at-risk subscriber."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str
