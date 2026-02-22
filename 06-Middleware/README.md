# LangChain Middleware Module

Control and customize agent execution at every step using middleware components.

## Overview

Middleware provides a way to more tightly control what happens inside the agent. It allows you to:

- **Track** agent behavior with logging, analytics, and debugging
- **Transform** prompts, tool selection, and output formatting
- **Add** retries, fallbacks, and early termination logic
- **Apply** rate limits, guardrails, and PII detection

## Adding Middleware

Add middleware by passing them to `create_agent`:

```python
from langchain.agents import create_agent

agent = create_agent(
    model=llm,
    tools=[tool1, tool2],
    middleware=[MyMiddleware()]
)
```

---

## Components

### 13-Summarization (`13-Summarization/`)

Token counting and summarization middleware for managing long-running conversations.

**Files:**
- [`test_tokens.py`](06-Middleware/13-Summarization/test_tokens.py) - Token usage tracking examples

**Key Features:**
- Track token counts during agent execution
- Summarize conversation history when limits are reached
- Prevent context overflow in long conversations

---

### 14-Human-in-the-Loop (`14-Human-in-the-Loop/`)

Human feedback integration in agent workflows.

**Files:**
- [`14-HIL_Middleware.py`](06-Middleware/14-Human-in-the-Loop/14-HIL_Middleware.py) - Main middleware implementation
- `helpers.py` - Helper functions
- `aip.md` - Architecture Improvement Proposal documentation

**Key Features:**
- Pause agent execution for human approval
- Allow humans to edit tool inputs before execution
- Approve/reject decisions at critical points
- Human-in-the-loop patterns for production systems

---

### 15-ToDo_Lists (`15-ToDo_Lists/`)

Task management and validation middleware.

**Files:**
- [`15-ToDo_Middleware.py`](06-Middleware/15-ToDo_Lists/15-ToDo_Middleware.py) - Main implementation
- `15-ToDo_Middleware-v2.py` - Version 2 with improvements
- `simple_logging_middleware.py` - Basic logging example
- `simple_validation_middleware.py` - Input validation example

**Key Features:**
- Automatic todo list generation from agent tasks
- Track task completion status (pending/completed)
- Thread-based state persistence for multi-session support
- Custom tool definitions with `@tool` decorator

**Usage Example:**
```python
from langchain.agents import create_agent
from langchain.agents.middleware import TodoListMiddleware

agent = create_agent(
    model=llm,
    tools=[my_tool],
    middleware=[TodoListMiddleware()]
)

response = agent.invoke({"messages": [HumanMessage("Create a todo list for project X")]})
print(response["todos"])  # Access generated tasks
```

---

### 16-File_Search (`16-File_Search/`)

File search tool implementation.

**Files:**
- [`16-file_search.py`](06-Middleware/16-File_Search/16-file_search.py) - Basic file search
- `16-file_search_2.py` - Enhanced version with more features
- `python_test_file.py` - Test utilities

**Key Features:**
- Search files by name or content
- Filter by file type, date modified
- Support for various search patterns

---

### 17-Shell_Tool (`17-Shell_Tool/`)

Shell command execution tool for agents.

**Files:**
- [`17-shell_tool.py`](06-Middleware/17-Shell_Tool/17-shell_tool.py) - Main implementation
- `17-shell_tool.ipynb` - Jupyter notebook with examples

**Key Features:**

1. **Basic Host Access**
   ```python
   ShellToolMiddleware(
       workspace_root="./",
       execution_policy=HostExecutionPolicy(),
   )
   ```

2. **Secure/Restricted Environment**
   ```python
   ShellToolMiddleware(
       workspace_root="./restricted_data",
       env={"API_KEY": "sk-secret"},
       redaction_rules=[RedactionRule(...)],
   )
   ```

3. **Custom Maintenance Shell**
   ```python
   ShellToolMiddleware(
       shell_command="/bin/zsh",
       shutdown_commands=["rm -rf ./temp_logs"],
   )
   ```

**Configuration Options:**
| Parameter | Description |
|-----------|-------------|
| `workspace_root` | Directory where shell session starts |
| `execution_policy` | Host or Docker execution mode |
| `env` | Environment variables to inject |
| `startup_commands` | Commands run at session start |
| `shutdown_commands` | Commands run at session end |
| `redaction_rules` | Regex patterns for PII protection |

---

### 14-Limits_and_Fallbacks (`14-Limits_and_Fallbacks/`)

Rate limiting and fallback handling middleware (under development).

---

## Dependencies

```bash
pip install langchain rich python-dotenv
```

## Related Documentation

- [LangChain Agents](https://python.langchain.com/docs/modules/agents/)
- [Middleware Concepts](https://python.langchain.com/docs/concepts/#middleware)
