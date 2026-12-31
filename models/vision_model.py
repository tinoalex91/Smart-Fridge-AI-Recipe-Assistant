"""Vision-language model call that turns a prepared photo into structured detections."""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from models.llm import call_structured
from prompts.system_prompt import VISION_PROMPT
from services.image_processor import PreparedImage


class VisionItem(BaseModel):
    name: str
    category: str = "Other"
    confidence: float = Field(ge=0, le=1)


class VisionResult(BaseModel):
    """Raw model output. `max_length` caps repetition when it is enforced by constrained decoding."""

    image_quality: Literal["clear", "partly_clear", "unclear"]
    shows_food: bool
    ingredients: list[VisionItem] = Field(default_factory=list, max_length=25)
    additional_observations: list[str] = Field(default_factory=list, max_length=3)


async def detect_ingredients(image: PreparedImage) -> VisionResult:
    messages = [
        SystemMessage(VISION_PROMPT),
        HumanMessage(
            [
                {"type": "text", "text": "List every food ingredient you can recognise in this photo."},
                {"type": "image_url", "image_url": {"url": image.data_url}},
            ]
        ),
    ]
    return await call_structured(messages, VisionResult, role="vision", run_name="vision_ingredient_extraction")
