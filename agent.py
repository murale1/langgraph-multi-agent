"""Entry point for the multi-agent system.

Assembles the LangGraph supervisor from `config.py`, wraps it as an MLflow
ResponsesAgent, and registers it with `mlflow.models.set_model` so that
`mlflow.pyfunc.log_model(python_model="agent.py")` picks it up.

Also re-exports the pieces the driver notebook needs for logging and
resource declaration: TOOLS, Genie, and the config values.
"""

import mlflow
from databricks_langchain import ChatDatabricks

from config import EXTERNALLY_SERVED_AGENTS, IN_CODE_AGENTS, LLM_ENDPOINT_NAME
from responses_agent import LangGraphResponsesAgent
from schemas import Genie, InCodeSubAgent, ServedSubAgent  # noqa: F401 (re-exported)
from supervisor import TOOLS, create_langgraph_supervisor  # noqa: F401 (TOOLS re-exported)

# Foundation model powering the supervisor and all subagents
llm = ChatDatabricks(endpoint=LLM_ENDPOINT_NAME)

# Build the supervisor graph from the configured sub-agents
supervisor = create_langgraph_supervisor(llm, EXTERNALLY_SERVED_AGENTS, IN_CODE_AGENTS)

# Set up MLflow tracing and register the model for deployment
mlflow.langchain.autolog()
AGENT = LangGraphResponsesAgent(supervisor)
mlflow.models.set_model(AGENT)
