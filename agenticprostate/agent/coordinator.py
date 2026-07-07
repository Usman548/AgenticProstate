"""LLM-guided workflow coordinator for AgenticProstate."""

from __future__ import annotations

import json
import os
from typing import Any

from agenticprostate.config import Config
from agenticprostate.tools.prostate_tools import ProstateTools, TOOL_SCHEMAS


class AgentCoordinator:
    """Orchestrates the prostate imaging workflow via tools."""

    def __init__(self, config: Config | None = None):
        self.config = config or Config()
        self.tools = ProstateTools(self.config)
        self.memory: list[dict[str, Any]] = []

    def _dispatch(self, tool_name: str, arguments: dict | None = None) -> dict:
        arguments = arguments or {}
        if tool_name == "inspect_dataset":
            result = self.tools.inspect_dataset()
        elif tool_name == "run_training":
            result = self.tools.run_training(num_epochs=arguments.get("num_epochs"))
        elif tool_name == "run_evaluation":
            result = self.tools.run_evaluation()
        elif tool_name == "run_test_inference":
            result = self.tools.run_test_inference()
        elif tool_name == "generate_report":
            result = self.tools.generate_report()
        else:
            raise ValueError(f"Unknown tool: {tool_name}")

        self.memory.append({"tool": tool_name, "arguments": arguments, "result": result})
        return result

    def run_full_pipeline(self, num_epochs: int | None = None) -> dict:
        steps = [
            ("inspect_dataset", {}),
            ("run_training", {"num_epochs": num_epochs or self.config.num_epochs}),
            ("run_evaluation", {}),
            ("run_test_inference", {}),
            ("generate_report", {}),
        ]
        for tool_name, args in steps:
            print(f"\n[Agent] Running tool: {tool_name}")
            self._dispatch(tool_name, args)
        return self.tools.generate_report()

    def run_with_llm(self, user_query: str) -> dict:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return self._run_rule_based(user_query)

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("Install openai package to use LLM-guided mode: pip install openai") from exc

        client = OpenAI(api_key=api_key)
        messages = [
            {
                "role": "system",
                "content": (
                    "You are AgenticProstate, an scientific imaging workflow agent for prostate MRI segmentation "
                    "on Task05_Prostate. Use available tools to inspect data, train a 3D U-Net, evaluate, "
                    "predict test cases, and generate a report."
                ),
            },
            {"role": "user", "content": user_query},
        ]

        for _ in range(8):
            response = client.chat.completions.create(
                model=os.getenv("AGENTICPROSTATE_LLM_MODEL", "gpt-4o-mini"),
                messages=messages,
                tools=[{"type": "function", "function": schema} for schema in TOOL_SCHEMAS],
                tool_choice="auto",
            )
            message = response.choices[0].message
            if not message.tool_calls:
                return {"response": message.content, "memory": self.memory}

            messages.append(message)
            for tool_call in message.tool_calls:
                tool_name = tool_call.function.name
                arguments = json.loads(tool_call.function.arguments or "{}")
                result = self._dispatch(tool_name, arguments)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(result),
                    }
                )

        return {"response": "Workflow step limit reached.", "memory": self.memory}

    def _run_rule_based(self, user_query: str) -> dict:
        query = user_query.lower()
        if "inspect" in query or "dataset" in query:
            return self._dispatch("inspect_dataset")
        if "train" in query:
            return self._dispatch("run_training", {})
        if "eval" in query or "validate" in query:
            return self._dispatch("run_evaluation")
        if "predict" in query or "test" in query or "infer" in query:
            return self._dispatch("run_test_inference")
        if "report" in query:
            return self._dispatch("generate_report")
        if "full" in query or "pipeline" in query or "all" in query:
            return self.run_full_pipeline()
        return {
            "response": (
                "No LLM key found. Use keywords: inspect, train, evaluate, predict, report, or full pipeline."
            )
        }
