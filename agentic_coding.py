#!/usr/bin/env python3
"""
Agentic Programming System with Multi-LLM Fallback
Supports Claude, Ollama (LLaVA, etc.), and OpenAI-compatible models (Qwen2.5, etc.)
Configuration is read from the LLM_CONFIG environment variable (JSON array).
"""

import asyncio
import json
import os
import re
import subprocess
import sys
import tempfile
from abc import ABC, abstractmethod
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import aiohttp
from anthropic import Anthropic
from dotenv import load_dotenv
from openai import AsyncOpenAI

# Load environment variables from .env
load_dotenv()


# ----------------------------------------------------------------------
# Constants & Enums
# ----------------------------------------------------------------------
class AgentState(Enum):
    """Agent execution states."""
    IDLE = "idle"
    PLANNING = "planning"
    EXECUTING = "executing"
    ANALYZING = "analyzing"
    WAITING_FOR_INPUT = "waiting_for_input"
    COMPLETED = "completed"
    ERROR = "error"


DEFAULT_TIMEOUT = 30
WORKSPACE_DIR = Path("./agent_workspace")


# ----------------------------------------------------------------------
# Data Classes
# ----------------------------------------------------------------------
class Tool:
    """Agent tool definition."""

    def __init__(
        self,
        name: str,
        description: str,
        parameters: Dict[str, Any],
        function: Callable,
        examples: Optional[List[Dict]] = None,
    ):
        self.name = name
        self.description = description
        self.parameters = parameters
        self.function = function
        self.examples = examples or []


class AgentPlan:
    """Agent execution plan."""

    def __init__(self, goal: str, steps: List[Dict[str, Any]]):
        self.goal = goal
        self.steps = steps
        self.current_step = 0
        self.results: Dict[int, Any] = {}


# ----------------------------------------------------------------------
# LLM Abstraction Layer
# ----------------------------------------------------------------------
class LLMClient(ABC):
    """Abstract base for all LLM clients."""

    @abstractmethod
    async def generate(self, prompt: str, max_tokens: int = 1000) -> str:
        """Generate a completion for the given prompt."""
        pass

    @property
    def name(self) -> str:
        """Human-readable client name."""
        return self.__class__.__name__


class ClaudeClient(LLMClient):
    """Client for Anthropic's Claude API."""

    def __init__(self, model: str, api_key: str):
        self.model = model
        self.client = Anthropic(api_key=api_key)

    async def generate(self, prompt: str, max_tokens: int = 1000) -> str:
        loop = asyncio.get_running_loop()
        response = await loop.run_in_executor(
            None,
            lambda: self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
            ),
        )
        return response.content[0].text


class OllamaClient(LLMClient):
    """Client for Ollama models (LLaVA, etc.) via Ollama's HTTP API."""

    def __init__(self, model: str, base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url.rstrip("/")

    async def generate(self, prompt: str, max_tokens: int = 1000) -> str:
        async with aiohttp.ClientSession() as session:
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {"num_predict": max_tokens},
            }
            async with session.post(f"{self.base_url}/api/generate", json=payload) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    return data.get("response", "")
                else:
                    return f"Error: Ollama returned {resp.status}"


class OpenAILikeClient(LLMClient):
    """Client for any OpenAI-compatible API (vLLM, llama.cpp server, etc.)."""

    def __init__(self, model: str, base_url: str, api_key: str = "dummy"):
        self.model = model
        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key)

    async def generate(self, prompt: str, max_tokens: int = 1000) -> str:
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content


def create_llm_clients_from_env() -> List[LLMClient]:
    """
    Parse the LLM_CONFIG environment variable (JSON array) and instantiate
    the corresponding LLM clients in the order they appear.
    Example:
      LLM_CONFIG='[
        {"type": "claude", "model": "claude-3-5-sonnet-20241022", "api_key": "${ANTHROPIC_API_KEY}"},
        {"type": "ollama", "model": "llava", "base_url": "http://localhost:11434"},
        {"type": "openai", "model": "qwen2.5", "base_url": "http://localhost:8000/v1", "api_key": "dummy"}
      ]'
    """
    config_json = os.getenv("LLM_CONFIG")
    if not config_json:
        # Fallback to a single Claude client for backward compatibility
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("No LLM_CONFIG and no ANTHROPIC_API_KEY found")
        return [ClaudeClient("claude-3-5-sonnet-20241022", api_key)]

    # Expand environment variables inside the JSON string (e.g., ${ANTHROPIC_API_KEY})
    # This is a simple replacement; for production, consider a more robust method.
    for key, value in os.environ.items():
        config_json = config_json.replace(f"${{{key}}}", value)

    try:
        configs = json.loads(config_json)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid LLM_CONFIG JSON: {e}")

    clients = []
    for conf in configs:
        typ = conf.get("type")
        if typ == "claude":
            api_key = conf.get("api_key") or os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                raise ValueError("Claude config missing api_key")
            clients.append(ClaudeClient(conf["model"], api_key))
        elif typ == "ollama":
            clients.append(
                OllamaClient(
                    conf["model"],
                    conf.get("base_url", "http://localhost:11434"),
                )
            )
        elif typ == "openai":
            clients.append(
                OpenAILikeClient(
                    conf["model"],
                    conf["base_url"],
                    conf.get("api_key", "dummy"),
                )
            )
        else:
            raise ValueError(f"Unknown LLM type: {typ}")
    return clients


# ----------------------------------------------------------------------
# Main Agent Class
# ----------------------------------------------------------------------
class Agent:
    """Autonomous agent with multi-LLM fallback and tool use."""

    def __init__(self, llm_clients: Optional[List[LLMClient]] = None):
        self.llm_clients = llm_clients or create_llm_clients_from_env()
        if not self.llm_clients:
            raise ValueError("No LLM clients configured")

        self.state = AgentState.IDLE
        self.current_plan: Optional[AgentPlan] = None
        self.context_memory: List[Dict] = []
        self.available_tools: Dict[str, Tool] = {}
        self.workspace_dir = WORKSPACE_DIR
        self.workspace_dir.mkdir(exist_ok=True)

        # Pre-compiled regex for tool call parsing
        self._tool_patterns = [
            re.compile(r, re.IGNORECASE)
            for r in (
                r'TOOL_CALL:\s*(\w+)\s*\n\s*```(?:json)?\s*\n([\s\S]*?)\n\s*```',
                r'Action:\s*(\w+)\s*\n\s*```(?:json)?\s*\n([\s\S]*?)\n\s*```',
                r'Tool:\s*(\w+)\s*\n\s*Arguments:\s*\n\s*```(?:json)?\s*\n([\s\S]*?)\n\s*```',
            )
        ]

        self._register_builtin_tools()

    # ------------------------------------------------------------------
    # LLM Fallback Method
    # ------------------------------------------------------------------
    async def _call_llm(self, prompt: str, max_tokens: int = 1000) -> str:
        """Try each LLM client in order until one succeeds."""
        errors = []
        for client in self.llm_clients:
            try:
                return await client.generate(prompt, max_tokens)
            except Exception as e:
                errors.append(f"{client.name}: {e}")
                continue
        raise RuntimeError("All LLM clients failed:\n" + "\n".join(errors))

    # ------------------------------------------------------------------
    # Tool Registration
    # ------------------------------------------------------------------
    def _register_builtin_tools(self) -> None:
        """Register all built-in tools."""
        self._register_file_tools()
        self._register_code_tools()
        self._register_shell_tool()
        self._register_web_tool()
        self._register_data_tools()
        self._register_plot_tool()
        self._register_user_interaction_tool()
        self._register_planning_tool()

    def _register_file_tools(self) -> None:
        self.register_tool(
            Tool(
                name="read_file",
                description="Read contents of a file",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Path to the file"}
                    },
                    "required": ["path"],
                },
                function=self._tool_read_file,
            )
        )
        self.register_tool(
            Tool(
                name="write_file",
                description="Write content to a file",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Path to write the file"},
                        "content": {"type": "string", "description": "Content to write"},
                        "append": {
                            "type": "boolean",
                            "description": "Append to existing file",
                            "default": False,
                        },
                    },
                    "required": ["path", "content"],
                },
                function=self._tool_write_file,
            )
        )

    def _register_code_tools(self) -> None:
        self.register_tool(
            Tool(
                name="execute_code",
                description="Execute Python code and return result",
                parameters={
                    "type": "object",
                    "properties": {
                        "code": {"type": "string", "description": "Python code to execute"},
                        "timeout": {
                            "type": "integer",
                            "description": "Execution timeout in seconds",
                            "default": DEFAULT_TIMEOUT,
                        },
                    },
                    "required": ["code"],
                },
                function=self._tool_execute_code,
            )
        )

    def _register_shell_tool(self) -> None:
        self.register_tool(
            Tool(
                name="execute_shell",
                description="Execute shell command and return output",
                parameters={
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "description": "Shell command to execute"},
                        "cwd": {
                            "type": "string",
                            "description": "Working directory",
                            "default": ".",
                        },
                    },
                    "required": ["command"],
                },
                function=self._tool_execute_shell,
            )
        )

    def _register_web_tool(self) -> None:
        self.register_tool(
            Tool(
                name="web_search",
                description="Search the web for information (requires internet)",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query"},
                        "num_results": {
                            "type": "integer",
                            "description": "Number of results",
                            "default": 5,
                        },
                    },
                    "required": ["query"],
                },
                function=self._tool_web_search,
            )
        )

    def _register_data_tools(self) -> None:
        self.register_tool(
            Tool(
                name="analyze_data",
                description="Analyze data file (CSV, JSON, etc.)",
                parameters={
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string", "description": "Path to data file"},
                        "analysis_type": {
                            "type": "string",
                            "enum": ["summary", "statistics", "plot", "insights"],
                            "description": "Type of analysis",
                        },
                    },
                    "required": ["file_path", "analysis_type"],
                },
                function=self._tool_analyze_data,
            )
        )

    def _register_plot_tool(self) -> None:
        self.register_tool(
            Tool(
                name="create_plot",
                description="Create visualization from data",
                parameters={
                    "type": "object",
                    "properties": {
                        "data": {"type": "object", "description": "Data to plot (JSON or dict)"},
                        "plot_type": {
                            "type": "string",
                            "enum": ["line", "bar", "scatter", "histogram"],
                            "description": "Type of plot",
                        },
                        "title": {"type": "string", "description": "Plot title"},
                        "output_path": {"type": "string", "description": "Path to save plot"},
                    },
                    "required": ["data", "plot_type"],
                },
                function=self._tool_create_plot,
            )
        )

    def _register_user_interaction_tool(self) -> None:
        self.register_tool(
            Tool(
                name="ask_user",
                description="Ask user for clarification or input",
                parameters={
                    "type": "object",
                    "properties": {
                        "question": {"type": "string", "description": "Question to ask user"}
                    },
                    "required": ["question"],
                },
                function=self._tool_ask_user,
            )
        )

    def _register_planning_tool(self) -> None:
        self.register_tool(
            Tool(
                name="plan_subtask",
                description="Create a sub-plan for complex task",
                parameters={
                    "type": "object",
                    "properties": {
                        "goal": {"type": "string", "description": "Goal of subtask"},
                        "constraints": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Constraints for subtask",
                        },
                    },
                    "required": ["goal"],
                },
                function=self._tool_plan_subtask,
            )
        )

    def register_tool(self, tool: Tool) -> None:
        """Register a new tool for the agent."""
        self.available_tools[tool.name] = tool

    # ------------------------------------------------------------------
    # Tool Implementations (synchronous, but called via run_in_executor)
    # ------------------------------------------------------------------
    def _resolve_path(self, path: str) -> Path:
        p = Path(path)
        return p if p.is_absolute() else self.workspace_dir / p

    def _tool_read_file(self, path: str) -> str:
        try:
            full_path = self._resolve_path(path)
            if not full_path.exists():
                return f"Error: File not found: {full_path}"
            return full_path.read_text(encoding="utf-8")
        except Exception as e:
            return f"Error reading file: {e}"

    def _tool_write_file(self, path: str, content: str, append: bool = False) -> str:
        try:
            full_path = self._resolve_path(path)
            full_path.parent.mkdir(parents=True, exist_ok=True)
            mode = "a" if append else "w"
            full_path.write_text(content, encoding="utf-8")
            return f"Successfully wrote to {full_path}"
        except Exception as e:
            return f"Error writing file: {e}"

    def _tool_execute_code(self, code: str, timeout: int = DEFAULT_TIMEOUT) -> str:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(code)
            temp_file = f.name
        try:
            result = subprocess.run(
                [sys.executable, temp_file],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=self.workspace_dir,
            )
            output = f"Return code: {result.returncode}\n"
            if result.stdout:
                output += f"Stdout:\n{result.stdout}\n"
            if result.stderr:
                output += f"Stderr:\n{result.stderr}\n"
            return output.strip()
        except subprocess.TimeoutExpired:
            return "Error: Code execution timed out"
        except Exception as e:
            return f"Error executing code: {e}"
        finally:
            os.unlink(temp_file)

    def _tool_execute_shell(self, command: str, cwd: str = ".") -> str:
        dangerous = [
            "rm -rf /",
            "sudo",
            "chmod 777",
            ":(){:|:&};:",
            "mkfs",
            "dd if=",
            "> /dev/sda",
            "mv /dev/null",
        ]
        for pattern in dangerous:
            if pattern in command.lower():
                return f"Error: Command contains potentially dangerous pattern: {pattern}"
        try:
            work_dir = Path(cwd) if os.path.isabs(cwd) else self.workspace_dir / cwd
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                cwd=work_dir,
            )
            output = f"Return code: {result.returncode}\n"
            if result.stdout:
                output += f"Stdout:\n{result.stdout}\n"
            if result.stderr:
                output += f"Stderr:\n{result.stderr}\n"
            return output.strip()
        except Exception as e:
            return f"Error executing command: {e}"

    def _tool_web_search(self, query: str, num_results: int = 5) -> str:
        try:
            result = subprocess.run(
                ["ddgr", "--num", str(num_results), query],
                capture_output=True,
                text=True,
            )
            if result.returncode == 0:
                return result.stdout
        except FileNotFoundError:
            pass
        # Fallback simulation
        return (
            f"Web search for: {query}\n"
            f"Results (simulated):\n"
            f"1. {query} - Wikipedia\n"
            f"2. {query} - Tutorial\n"
            f"3. Latest news about {query}"
        )

    def _tool_analyze_data(self, file_path: str, analysis_type: str) -> str:
        try:
            import pandas as pd
        except ImportError:
            return "Error: pandas required for data analysis. Install with: pip install pandas"
        full_path = self._resolve_path(file_path)
        if not full_path.exists():
            return f"Error: File not found: {full_path}"
        try:
            if file_path.endswith(".csv"):
                df = pd.read_csv(full_path)
            elif file_path.endswith(".json"):
                df = pd.read_json(full_path)
            elif file_path.endswith((".xlsx", ".xls")):
                df = pd.read_excel(full_path)
            else:
                return f"Error: Unsupported file format: {file_path}"
        except Exception as e:
            return f"Error reading data file: {e}"

        if analysis_type == "summary":
            lines = [
                f"Data Summary for {file_path}:",
                f"Shape: {df.shape}",
                f"Columns: {list(df.columns)}",
                f"\nFirst 5 rows:\n{df.head().to_string()}",
                f"\nData types:\n{df.dtypes.to_string()}",
                f"\nMissing values:\n{df.isnull().sum().to_string()}",
            ]
            return "\n".join(lines)
        elif analysis_type == "statistics":
            return f"Statistics for {file_path}:\n{df.describe().to_string()}"
        elif analysis_type == "insights":
            lines = [f"Insights for {file_path}:"]
            lines.append(f"Number of records: {len(df)}")
            lines.append(f"Number of columns: {len(df.columns)}")
            missing = df.isnull().sum().sum()
            if missing:
                lines.append(f"Total missing values: {missing}")
            numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
            if numeric_cols:
                lines.append(f"Numeric columns: {numeric_cols}")
            return "\n".join(lines)
        else:
            return f"Analysis type '{analysis_type}' not implemented"

    def _tool_create_plot(
        self,
        data: Dict,
        plot_type: str,
        title: str = "",
        output_path: str = "plot.png",
    ) -> str:
        try:
            import matplotlib.pyplot as plt
            import pandas as pd
        except ImportError:
            return "Error: matplotlib required for plotting. Install with: pip install matplotlib"
        try:
            df = pd.DataFrame(data) if isinstance(data, dict) else pd.DataFrame({"data": data})
        except Exception as e:
            return f"Error converting data to DataFrame: {e}"
        plt.figure(figsize=(10, 6))
        if plot_type == "line":
            for column in df.columns:
                plt.plot(df[column], label=column)
            plt.legend()
        elif plot_type == "bar":
            df.plot(kind="bar")
        elif plot_type == "scatter" and len(df.columns) >= 2:
            plt.scatter(df.iloc[:, 0], df.iloc[:, 1])
        elif plot_type == "histogram":
            df.hist(bins=20)
        else:
            return f"Unsupported plot type: {plot_type}"
        if title:
            plt.title(title)
        plt.tight_layout()
        output_full = self._resolve_path(output_path)
        output_full.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_full)
        plt.close()
        return f"Plot saved to {output_full}"

    def _tool_ask_user(self, question: str) -> str:
        print(f"\n🤔 Agent asks: {question}")
        return input("Your response: ").strip()

    def _tool_plan_subtask(self, goal: str, constraints: List[str] = None) -> str:
        constraints = constraints or []
        prompt = (
            f"Create a detailed plan for subtask:\n"
            f"Goal: {goal}\n"
            f"Constraints: {', '.join(constraints)}\n\n"
            "Provide a step-by-step plan that the agent can execute."
        )
        # Synchronous wrapper around async _call_llm – runs in a new event loop.
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            response = loop.run_until_complete(self._call_llm(prompt, max_tokens=1000))
        finally:
            loop.close()
        return response

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def get_tools_description(self) -> str:
        lines = ["Available tools:\n"]
        for tool in self.available_tools.values():
            lines.append(f"🔧 {tool.name}:")
            lines.append(f"  Description: {tool.description}")
            props = tool.parameters.get("properties", {})
            if props:
                lines.append("  Parameters:")
                for name, info in props.items():
                    required = name in tool.parameters.get("required", [])
                    typ = info.get("type", "any")
                    desc = info.get("description", "")
                    default = info.get("default", "")
                    line = f"    - {name} ({typ})"
                    if required:
                        line += " [REQUIRED]"
                    if default:
                        line += f" [default: {default}]"
                    if desc:
                        line += f": {desc}"
                    lines.append(line)
            if tool.examples:
                lines.append("  Examples:")
                for ex in tool.examples:
                    lines.append(f"    * {json.dumps(ex)}")
            lines.append("")
        return "\n".join(lines)

    def parse_tool_call(self, text: str) -> Optional[Dict[str, Any]]:
        for pattern in self._tool_patterns:
            match = pattern.search(text)
            if match:
                tool_name = match.group(1).strip()
                args_text = match.group(2).strip()
                try:
                    args = json.loads(args_text)
                except json.JSONDecodeError:
                    args = {}
                    for line in args_text.split("\n"):
                        if ":" in line:
                            key, val = line.split(":", 1)
                            args[key.strip()] = val.strip()
                return {"tool": tool_name, "arguments": args}
        return None

    async def execute_agentic_task(self, task: str, max_steps: int = 10) -> Dict[str, Any]:
        self.state = AgentState.PLANNING
        self.context_memory.append(
            {
                "role": "user",
                "content": task,
                "timestamp": datetime.now().isoformat(),
            }
        )

        print(f"🤖 Starting agentic task: {task}")
        print(f"🛠️ Available tools: {len(self.available_tools)}")
        print("-" * 60)

        plan_prompt = (
            f"You are an autonomous AI agent with access to tools. Your task is:\n\n{task}\n\n"
            f"Available tools:\n{self.get_tools_description()}\n\n"
            "Create a step-by-step plan to accomplish this task. For each step, specify:\n"
            "1. Which tool to use\n"
            "2. What arguments to pass\n"
            "3. What you expect to learn/accomplish\n\n"
            "Format your plan as:\n"
            "STEP 1: [Tool Name]\n"
            "Purpose: [What this step accomplishes]\n"
            "Arguments: {\"arg1\": \"value1\", \"arg2\": \"value2\"}\n\n"
            "STEP 2: [Tool Name]\n"
            "... etc.\n\n"
            "Begin your plan:"
        )

        print("📋 Generating execution plan...")
        plan_text = await self._call_llm(plan_prompt, max_tokens=2000)
        print(f"📋 Generated plan:\n{plan_text}")

        steps = self._parse_plan(plan_text)
        self.current_plan = AgentPlan(goal=task, steps=steps)

        results = []
        for idx, step in enumerate(steps[:max_steps]):
            print(f"\n{'='*60}")
            print(f"🔧 Step {idx+1}/{len(steps)}: {step.get('tool', 'Unknown')}")
            print(f"Purpose: {step.get('purpose', 'No purpose specified')}")

            tool_name = step.get("tool")
            arguments = step.get("arguments", {})

            if tool_name not in self.available_tools:
                error = f"Tool not found: {tool_name}"
                print(f"❌ {error}")
                self.current_plan.results[idx] = {"success": False, "error": error}
                continue

            self.state = AgentState.EXECUTING
            tool = self.available_tools[tool_name]

            try:
                loop = asyncio.get_running_loop()
                result = await loop.run_in_executor(
                    None, lambda: tool.function(**arguments)
                )
                print(f"✅ Tool execution successful")
                print(f"Result: {result[:200]}..." if len(str(result)) > 200 else f"Result: {result}")

                self.current_plan.results[idx] = {"success": True, "result": result}
                self.context_memory.append(
                    {
                        "role": "assistant",
                        "content": f"Executed {tool_name} with {arguments}. Result: {result}",
                        "timestamp": datetime.now().isoformat(),
                    }
                )
                results.append(result)
            except Exception as e:
                error_msg = f"Error executing {tool_name}: {e}"
                print(f"❌ {error_msg}")
                self.current_plan.results[idx] = {"success": False, "error": error_msg}
                handling = await self._handle_error(tool_name, arguments, str(e))
                print(f"🔄 Error handling: {handling}")

        self.state = AgentState.ANALYZING
        print(f"\n{'='*60}")
        print("📊 Analyzing results...")
        analysis = await self._analyze_results(task, results)

        self.state = AgentState.COMPLETED
        return {
            "task": task,
            "plan": plan_text,
            "steps_executed": len(steps),
            "successful_steps": sum(
                1 for r in self.current_plan.results.values() if r.get("success")
            ),
            "results": results,
            "analysis": analysis,
            "final_output": await self._generate_final_output(task, results),
        }

    def _parse_plan(self, plan_text: str) -> List[Dict[str, Any]]:
        steps = []
        current_step = None
        lines = plan_text.split("\n")
        for line in lines:
            line = line.strip()
            step_match = re.match(r"STEP\s+(\d+):\s*(.+)", line, re.IGNORECASE)
            if step_match:
                if current_step:
                    steps.append(current_step)
                current_step = {
                    "tool": step_match.group(2).strip(),
                    "purpose": "",
                    "arguments": {},
                }
                continue
            if current_step and line.lower().startswith("purpose:"):
                current_step["purpose"] = line[8:].strip()
                continue
            if current_step and line.lower().startswith("arguments:"):
                arg_text = line[10:].strip()
                if arg_text.startswith("{"):
                    try:
                        current_step["arguments"] = json.loads(arg_text)
                    except json.JSONDecodeError:
                        json_lines = [arg_text]
                        for nxt in lines[lines.index(line) + 1 :]:
                            nxt = nxt.strip()
                            if nxt == "}" or "STEP" in nxt.upper():
                                break
                            json_lines.append(nxt)
                        try:
                            current_step["arguments"] = json.loads("\n".join(json_lines))
                        except json.JSONDecodeError:
                            current_step["arguments"] = {}
        if current_step:
            steps.append(current_step)
        return steps

    async def _handle_error(self, tool_name: str, arguments: Dict, error: str) -> str:
        prompt = (
            f"Tool execution failed:\n\n"
            f"Tool: {tool_name}\n"
            f"Arguments: {arguments}\n"
            f"Error: {error}\n\n"
            "What should I do next? Options:\n"
            "1. Try again with different parameters\n"
            "2. Skip this step and continue\n"
            "3. Ask for user input\n"
            "4. Abort the task\n\n"
            "Provide your recommendation:"
        )
        return await self._call_llm(prompt, max_tokens=500)

    async def _analyze_results(self, task: str, results: List) -> str:
        prompt = (
            f"Analyze the results of this agentic task:\n\n"
            f"Original task: {task}\n\n"
            f"Execution results: {json.dumps(results, indent=2)}\n\n"
            "Provide a summary of what was accomplished, any issues encountered, "
            "and recommendations for next steps."
        )
        return await self._call_llm(prompt, max_tokens=1000)

    async def _generate_final_output(self, task: str, results: List) -> str:
        prompt = (
            f"Based on the execution of this task, provide a final response to the user:\n\n"
            f"Original request: {task}\n\n"
            f"Results from execution: {results}\n\n"
            "Provide a clear, concise summary of what was done and the outcomes."
        )
        return await self._call_llm(prompt, max_tokens=1500)

    async def conversational_agent(self, initial_prompt: str = None) -> None:
        print("\n" + "=" * 60)
        print("🤖 Agentic Programming Interface (Multi-LLM Fallback)")
        print("=" * 60)
        print("Commands:")
        print("  /tools    - List available tools")
        print("  /plan     - Create and execute a plan")
        print("  /execute  - Execute specific tool")
        print("  /state    - Show current agent state")
        print("  /memory   - Show context memory")
        print("  /clear    - Clear memory")
        print("  /quit     - Exit")
        print("=" * 60)

        if initial_prompt:
            print(f"\n💬 User: {initial_prompt}")
            await self._process_conversation(initial_prompt)

        while True:
            try:
                user_input = input("\n💬 You: ").strip()
                if user_input.lower() in ("/quit", "/exit", "quit", "exit"):
                    print("👋 Goodbye!")
                    break
                elif user_input.lower() == "/tools":
                    print("\n" + self.get_tools_description())
                elif user_input.lower() == "/state":
                    print(f"\nCurrent state: {self.state.value}")
                    if self.current_plan:
                        print(f"Current plan: {self.current_plan.goal}")
                        print(f"Steps: {len(self.current_plan.steps)}")
                elif user_input.lower() == "/memory":
                    print(f"\nContext memory ({len(self.context_memory)} items):")
                    for i, item in enumerate(self.context_memory[-5:]):
                        print(f"{i+1}. [{item['role']}] {item['content'][:100]}...")
                elif user_input.lower() == "/clear":
                    self.context_memory.clear()
                    print("🧹 Memory cleared")
                elif user_input.lower() == "/plan":
                    task = input("Enter task for planning: ").strip()
                    if task:
                        result = await self.execute_agentic_task(task)
                        print(f"\n✅ Task completed!")
                        print(f"Results: {json.dumps(result, indent=2)}")
                elif user_input.lower() == "/execute":
                    await self._interactive_execute()
                elif user_input:
                    await self._process_conversation(user_input)
            except KeyboardInterrupt:
                print("\n\n🛑 Interrupted")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}")

    async def _interactive_execute(self) -> None:
        print("\nAvailable tools:")
        tools = list(self.available_tools.keys())
        for i, name in enumerate(tools, 1):
            print(f"  {i}. {name}")
        try:
            choice = int(input("Select tool number: ").strip())
            tool_name = tools[choice - 1]
            tool = self.available_tools[tool_name]
            print(f"\nTool: {tool_name}")
            print(f"Description: {tool.description}")

            args = {}
            for param, info in tool.parameters.get("properties", {}).items():
                val = input(f"Enter '{param}': ").strip()
                if val:
                    try:
                        args[param] = json.loads(val)
                    except json.JSONDecodeError:
                        args[param] = val

            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(None, lambda: tool.function(**args))
            print(f"\n✅ Result: {result}")
        except (ValueError, IndexError):
            print("❌ Invalid selection")

    async def _process_conversation(self, user_input: str) -> None:
        context = "Previous conversation:\n"
        for item in self.context_memory[-10:]:
            context += f"{item['role'].capitalize()}: {item['content']}\n"

        prompt = (
            f"{context}\n"
            f"Current request: {user_input}\n\n"
            f"{self.get_tools_description()}\n"
            "You can either respond directly or use a tool. If you need to use a tool, "
            "format it as:\n\n"
            "TOOL_CALL: [tool_name]\n\n"
            "```json\n"
            "{\n"
            '  "argument1": "value1",\n'
            '  "argument2": "value2"\n'
            "}\n"
            "```\n\n"
            "Otherwise, just respond naturally. What would you like to do?"
        )

        response_text = await self._call_llm(prompt, max_tokens=2000)

        tool_call = self.parse_tool_call(response_text)
        if tool_call and tool_call["tool"] in self.available_tools:
            print(f"\n🔧 Agent using tool: {tool_call['tool']}")
            print(f"Arguments: {tool_call['arguments']}")

            tool = self.available_tools[tool_call["tool"]]
            try:
                loop = asyncio.get_running_loop()
                result = await loop.run_in_executor(
                    None, lambda: tool.function(**tool_call["arguments"])
                )
                print(f"✅ Tool result: {result}")

                self.context_memory.append(
                    {
                        "role": "assistant",
                        "content": f"Used {tool_call['tool']} with {tool_call['arguments']}. Result: {result}",
                        "timestamp": datetime.now().isoformat(),
                    }
                )

                follow_prompt = (
                    f"Tool execution result:\n{result}\n\n"
                    f"Original request: {user_input}\n\n"
                    "Based on this result, what's the next step?"
                )
                follow_response = await self._call_llm(follow_prompt, max_tokens=2000)
                print(f"\n🤖 Agent: {follow_response}")
                self.context_memory.append(
                    {
                        "role": "assistant",
                        "content": follow_response,
                        "timestamp": datetime.now().isoformat(),
                    }
                )
            except Exception as e:
                print(f"❌ Tool error: {e}")
                self.context_memory.append(
                    {
                        "role": "assistant",
                        "content": f"Failed to use {tool_call['tool']}: {e}",
                        "timestamp": datetime.now().isoformat(),
                    }
                )
        else:
            print(f"\n🤖 Agent: {response_text}")
            self.context_memory.append(
                {
                    "role": "assistant",
                    "content": response_text,
                    "timestamp": datetime.now().isoformat(),
                }
            )

        self.context_memory.append(
            {
                "role": "user",
                "content": user_input,
                "timestamp": datetime.now().isoformat(),
            }
        )


# ----------------------------------------------------------------------
# OpenClaw Integration (placeholder)
# ----------------------------------------------------------------------
class OpenClawAgenticSystem:
    """Combines OpenClaw MCP with the multi-LLM agent."""

    def __init__(self):
        self.agent = Agent()
        self.mcp_context = None  # Would connect to your MCP context manager

    async def execute_complex_task(self, task_description: str) -> Dict:
        context_summary = await self._get_context_summary()
        enhanced_prompt = (
            f"Based on our conversation history:\n{context_summary}\n\n"
            f"New task: {task_description}\n\n"
            "Please accomplish this task using the available tools."
        )
        result = await self.agent.execute_agentic_task(enhanced_prompt)
        await self._update_context_with_result(task_description, result)
        return result

    async def _get_context_summary(self) -> str:
        # Placeholder – connect to your MCP context manager
        return "No previous context available."

    async def _update_context_with_result(self, task: str, result: Dict) -> None:
        # Placeholder
        pass


# ----------------------------------------------------------------------
# CLI Entry Point
# ----------------------------------------------------------------------
async def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Agentic Programming System with Multi-LLM Fallback")
    parser.add_argument("--task", help="Task to execute")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive mode")
    parser.add_argument("--tools", action="store_true", help="List available tools")

    args = parser.parse_args()

    agent = Agent()

    if args.tools:
        print(agent.get_tools_description())
        return

    if args.task:
        print(f"🎯 Executing task: {args.task}")
        result = await agent.execute_agentic_task(args.task)
        print(f"\n{'='*60}")
        print("✅ TASK COMPLETED")
        print(f"{'='*60}")
        print(f"Task: {result['task']}")
        print(f"Steps executed: {result['steps_executed']}")
        print(f"Successful steps: {result['successful_steps']}")
        print(f"\n📊 Analysis:")
        print(result["analysis"])
        print(f"\n📄 Final Output:")
        print(result["final_output"])

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_file = f"agent_result_{timestamp}.json"
        with open(out_file, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\n💾 Result saved to {out_file}")

    elif args.interactive or not any(vars(args).values()):
        await agent.conversational_agent(args.task)
    else:
        parser.print_help()


if __name__ == "__main__":
    asyncio.run(main())
