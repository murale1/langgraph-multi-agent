# langgraph-multi-agent

A LangGraph supervisor multi-agent system for Databricks, combining Genie Space
sub-agents, Model Serving sub-agents, and in-code Unity Catalog tool-calling
sub-agents, logged and deployed with MLflow and Agent Framework.

## Project structure

| File | Purpose |
| --- | --- |
| `schemas.py` | Pydantic models for the three sub-agent types (`Genie`, `ServedSubAgent`, `InCodeSubAgent`) |
| `supervisor.py` | Builds the LangGraph supervisor graph; sets up the UC function client; collects UC tools |
| `responses_agent.py` | `LangGraphResponsesAgent` serving adapter wrapping the graph as an MLflow ResponsesAgent |
| `config.py` | Edit this to change the LLM endpoint, Genie Spaces, served agents, and in-code agents |
| `agent.py` | Entry point: assembles the agent and registers it with `mlflow.models.set_model` |
| `requirements.txt` | Python dependencies |
| `langgraph-multiagent-genie.ipynb` | Driver notebook: tests, logs, evaluates, registers, and deploys the agent |

## Usage

1. Install dependencies: `pip install -r requirements.txt` (or run the `%pip install` cell in the driver notebook).
2. Edit `config.py` to point at your LLM endpoint and sub-agents.
3. Run the driver notebook to test, log, evaluate, register, and deploy the agent.
