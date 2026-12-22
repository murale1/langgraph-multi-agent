"""Configuration for the supervisor, its foundation model, and its sub-agents.

Edit this file to change which LLM powers the supervisor and which
Genie Spaces, served endpoints, or in-code agents it can route to.
"""

from schemas import Genie, InCodeSubAgent, ServedSubAgent  # noqa: F401

# Foundation model endpoint powering the supervisor and all subagents
LLM_ENDPOINT_NAME = "databricks-qwen35-122b-a10b"

# External subagents: Genie Spaces and agents deployed to Model Serving endpoints.
# Descriptions drive supervisor routing quality.
EXTERNALLY_SERVED_AGENTS = [
    Genie(
        space_id="01f1f98082081040b810f74807d20c96",
        name="Supplier Price History and Document Analysis Agent",
        description="This Agent helps track supplier price changes and analyze key sections of supplier documents to inform purchasing and negotiation decisions.",
    ),
    # ServedSubAgent(
    #     endpoint_name="cities-agent",
    #     name="city-agent", # choose a semantically relevant name for your agent
    #     task="agent/v1/responses",
    #     description="This agent can answer questions about the best cities to visit in the world.",
    # ),
]

# Subagents created in code: each gets a LangChain agent whose tools are the listed UC functions
IN_CODE_AGENTS = [
    InCodeSubAgent(
        tools=["system.ai.*"],
        name="code execution agent",
        description="The code execution agent specializes in solving programming challenges, generating code snippets, debugging issues, and explaining complex coding concepts.",
    )
]
