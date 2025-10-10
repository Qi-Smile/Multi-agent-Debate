"""
Base class for Multi-Agent Debate (MAD) frameworks
Updated for OpenAI API v1.0+ and local model support
"""

import os
import json
import time
import re
from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
from openai import OpenAI


class BaseMADFramework(ABC):
    """Base class for all MAD frameworks"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the MAD framework

        Args:
            config: Configuration dictionary containing model parameters
        """
        # Default configuration
        self.config = {
            "model": "gpt-3.5-turbo",
            "model_type": "api",  # "api" or "local"
            "temperature": 1.0,
            "max_tokens": 1000,
            "top_p": 1.0,
            "max_rounds": 2,
            "num_agents": 3,
            "retries": 3,
            "retry_delay": 5
        }

        # Update with provided config
        if config:
            self.config.update(config)

        # Set up client based on model type
        model_type = self.config.get("model_type", "api")
        # Support both "api" and "online" for backward compatibility
        if model_type == "local":
            # Use local model
            print(f"🔧 MAD Framework: Using LOCAL model {self.config['model']}")
            from local_model_wrapper import get_local_model_wrapper
            self.client = get_local_model_wrapper(
                model_name=self.config["model"],
                device=self.config.get("device", "cuda:0"),
                existing_model=self.config.get("existing_model"),
                existing_tokenizer=self.config.get("existing_tokenizer")
            )
            self.use_local = True
        else:  # "api" or "online"
            # Use OpenAI API
            print(f"🔧 MAD Framework: Using ONLINE API model {self.config['model']}")
            api_key = os.environ.get("API_KEY", "")
            base_url = os.environ.get("BASE_URL", "https://api.openai.com/v1")

            if not api_key:
                raise ValueError("Please set API_KEY environment variable")

            # Initialize OpenAI client with new API
            self.client = OpenAI(
                api_key=api_key,
                base_url=base_url
            )
            self.use_local = False

        # Initialize agents
        self.agents = []
        self.debate_history = []

    def call_llm(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """
        Call the LLM API with retry logic

        Args:
            messages: List of message dictionaries for the chat API
            **kwargs: Additional arguments to override config

        Returns:
            Generated response text
        """
        params = {
            "model": self.config["model"],
            "temperature": self.config["temperature"],
            "max_tokens": self.config["max_tokens"],
            "top_p": self.config.get("top_p", 1.0)
        }
        params.update(kwargs)

        for attempt in range(self.config["retries"]):
            try:
                if self.use_local:
                    # Use local model wrapper
                    response = self.client.chat_completions_create(
                        messages=messages,
                        temperature=params["temperature"],
                        max_tokens=params["max_tokens"]
                    )
                else:
                    # Use OpenAI API
                    response = self.client.chat.completions.create(
                        messages=messages,
                        **params
                    )
                return response.choices[0].message.content
            except Exception as e:
                if attempt < self.config["retries"] - 1:
                    print(f"Attempt {attempt + 1} failed: {e}. Retrying...")
                    time.sleep(self.config["retry_delay"])
                else:
                    raise Exception(f"Failed after {self.config['retries']} attempts: {e}")

        return ""

    def extract_answer(self, response: str) -> str:
        """
        Extract the final answer from a response

        Args:
            response: The full response text

        Returns:
            Extracted answer
        """
        # Try to find explicit answer markers
        patterns = [
            r"answer is \(([A-Z])\)",
            r"answer:\s*\(([A-Z])\)",
            r"final answer:\s*\(([A-Z])\)",
            r"the answer is ([A-Z])\b",
            r"\(([A-Z])\)\s*(?:is|would be|should be)",
        ]

        for pattern in patterns:
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                return match.group(1).upper()

        # Fallback: look for isolated capital letters
        match = re.search(r"\b([A-Z])\b(?![\w\.])", response)
        if match:
            return match.group(1)

        return response.strip()

    @abstractmethod
    def generate_agent_prompts(self) -> List[str]:
        """Generate prompts for each agent"""
        pass

    @abstractmethod
    def run_debate(self, question: str) -> Tuple[str, List[Dict]]:
        """
        Run the debate process

        Args:
            question: The question to debate

        Returns:
            Tuple of (final_answer, debate_history)
        """
        pass

    def save_results(self, question: str, final_answer: str, output_dir: str = "results"):
        """
        Save debate results to JSON file

        Args:
            question: The original question
            final_answer: The final answer from the debate
            output_dir: Directory to save results
        """
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(output_dir, f"{self.__class__.__name__}_{timestamp}.json")

        result = {
            "framework": self.__class__.__name__,
            "timestamp": timestamp,
            "config": self.config,
            "question": question,
            "debate_history": self.debate_history,
            "final_answer": final_answer
        }

        with open(filename, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        print(f"Results saved to {filename}")
        return filename