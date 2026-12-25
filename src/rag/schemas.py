from __future__ import annotations
from pydantic import BaseModel, Field

class RoadmapPhase(BaseModel):
    phase: str
    focus: list[str] = Field(default_factory=list)
    deliverable: str

class CoachingReport(BaseModel):
    grounded_takeaways: list[str] = Field(min_length=1)
    roadmap: list[RoadmapPhase] = Field(min_length=1)
    resume_bullets: list[str] = Field(min_length=1)
    source_ids_used: list[str] = Field(default_factory=list)