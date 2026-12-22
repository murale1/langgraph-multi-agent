"""Pydantic schemas describing the sub-agents the supervisor can route to."""

from typing import Literal

from pydantic import BaseModel

# Marker task type for Genie Space agents
GENIE = "genie"


class ServedSubAgent(BaseModel):
    """A sub-agent already deployed to a Databricks Model Serving endpoint."""

    endpoint_name: str
    name: str
    task: Literal["agent/v1/responses", "agent/v1/chat", "agent/v2/chat"]
    description: str


class Genie(BaseModel):
    """A Genie Space exposed to the supervisor as a sub-agent."""

    space_id: str
    name: str
    task: str = GENIE
    description: str


class InCodeSubAgent(BaseModel):
    """A sub-agent created in code from the listed Unity Catalog functions."""

    tools: list[str]
    name: str
    description: str
