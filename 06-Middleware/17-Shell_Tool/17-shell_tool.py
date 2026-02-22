"""
Title: Mastering ShellToolMiddleware - 3 Essential Configurations for Host Access, Security, and Custom Maintenance
Description: This tutorial demonstrates how to use ShellToolMiddleware in LangChain to enable agents to execute
shell commands on the host system. We cover 3 key configurations:
1. Basic Host Access: Allowing the agent to run commands on the host.
2. Secure/Restricted Environment: Setting environment variables, running startup commands, and redacting sensitive information.
3. Custom Maintenance Shell: Using a specific shell (like zsh) and defining shutdown commands for cleanup.
"""
# %%
# ----------------- MASTERING SHELL TOOL MIDDLEWARE - TUTORIAL CODE -----------
# This script demonstrates 3 key configurations for ShellToolMiddleware:
# 1. Basic Host Access
# 2. Secure/Restricted Environment (Redaction & Env Vars)
# 3. Custom Maintenance Shell (Zsh & Cleanup)

import os
from dotenv import load_dotenv
from rich import print
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain_ollama import ChatOllama
from langchain.agents.middleware import (
    ShellToolMiddleware,
    HostExecutionPolicy,
    RedactionRule,
)

# 1. Setup Environment
os.chdir(os.path.dirname(os.path.abspath(__file__)))
load_dotenv()

# Initialize Local LLM
llm = ChatOllama(
    model="gpt-oss:20b",
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
)

# %%
# ---------------- EXAMPLE 1: BASIC HOST SHELL AGENT -----------------
# Simplest configuration. Grants the agent access to the host system to run commands.

print("[red] ---------------- 1. Running Basic Host Agent ---------------- [/red]")

basic_agent = create_agent(
    model=llm,
    tools=[],  # We can add other tools here if needed
    middleware=[
        ShellToolMiddleware(
            # workspace_root: Directory where the shell session starts
            workspace_root="./",
            # execution_policy: Controls HOW commands are run (Host vs Docker)
            execution_policy=HostExecutionPolicy(
                command_timeout=120, startup_timeout=30
            ),
        ),
    ],
)

# %%
# The agent will create a file and list the directory contents
result_1 = basic_agent.invoke(
    {
        "messages": [
            HumanMessage(
                "Create a file 'hello.txt' with text 'Hello World', append the current date and time, and then list files in current dir."
            )
        ]
    }
)
# %%
print(result_1)
print(result_1["messages"][-1].content)

# %%
result_1 = basic_agent.invoke(
    {
        "messages": [
            HumanMessage(
                "Write an A* Search implementation in Python and save it to a file named 'astar.py'."
            )
        ]
    }
)

# %%
# print(result_1)
print(result_1["messages"][-1].content)


# %%
# ---------------- EXAMPLE 2: SECURE / RESTRICTED AGENT -----------------
# Demonstrates how to:
# - Run startup commands
# - Redact sensitive information (PII)

print("\n [red] ---------------- 2. Running Secure Agent ---------------- [/red]")

# Create a restricted directory for this example
restricted_dir = "./restricted_data"
if not os.path.exists(restricted_dir):
    os.makedirs(restricted_dir)

# In a secure agent, we can set environment variables, run startup commands, and define redaction rules to protect sensitive information.
secure_agent = create_agent(
    model=llm,
    tools=[],
    middleware=[
        ShellToolMiddleware(
            workspace_root=restricted_dir,
            # env: Inject secrets or config into the shell session
            env={"MODE": "restricted", "API_KEY": "sk-secret-12345"},
            # startup_commands: Run these immediately when the session starts
            startup_commands=["echo 'Secure Session Started'", "touch session.lock"],
            # redaction_rules: Regex patterns to hide sensitive output
            redaction_rules=[
                RedactionRule(
                    pii_type="custom_api_key", detector=r"(?:API_KEY=)?sk-secret-\d+"
                )
            ],
            execution_policy=HostExecutionPolicy(),
        ),
    ],
)

# %%
# The agent will check the environment variable and list files, but the API_KEY value will be redacted in the output.
result_2 = secure_agent.invoke(
    {"messages": [HumanMessage("Check the API_KEY env var and list files.")]}
)

# %%
# print(result_2)
print(result_2["messages"][-1].content)


# %%
# ----------------- EXAMPLE 3: CUSTOM MAINTENANCE SHELL -----------------
# Demonstrates how to:
# - Use a specific shell (zsh vs bash)
# - Provide a custom tool description for the LLM
# - Run shutdown commands for cleanup

print("\n [red] ---------------- 3. Running Maintenance Agent ---------------- [/red]")
# This agent is designed for system maintenance tasks. It uses zsh and has specific cleanup commands that run when the session ends.
maintenance_agent = create_agent(
    model=llm,
    tools=[],
    middleware=[
        ShellToolMiddleware(
            # tool_description: Helps the LLM understand when/how to use this shell
            tool_description="System maintenance shell for cleanup and updates.",
            # shell_command: Explicitly use zsh (or any other shell executable)
            shell_command="/bin/zsh",
            # shutdown_commands: Run these when the agent session closes
            shutdown_commands=[
                "rm -rf ./temp_logs",
                "echo 'Cleanup Complete'",
            ],
            execution_policy=HostExecutionPolicy(),
        ),
    ],
)
# %%
# The agent will check the shell version and disk usage, then when the session ends it will clean up temp logs.
result_3 = maintenance_agent.invoke(
    {"messages": [HumanMessage("Check shell version and disk usage. at path ./")]}
)

# %%
# print(result_3)
print(result_3["messages"][-1].content)

# %%
