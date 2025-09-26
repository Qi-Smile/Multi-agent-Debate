"""
Multi-Persona (MP) implementation
Based on the paper appendix specifications
"""

from base_framework import BaseMADFramework
from typing import Dict, List, Any, Optional, Tuple
import json
import re


class MultiPersona(BaseMADFramework):
    """Multi-Persona (MP) framework with angel, devil, and judge agents"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize MP with default configuration

        Args:
            config: Optional configuration overrides
        """
        default_config = {
            "max_rounds": 5,  # Maximum rounds if judge doesn't decide
            "model": "gpt-3.5-turbo",
            "temperature": 1.0,
            "max_tokens": 1000
        }

        if config:
            default_config.update(config)

        super().__init__(default_config)

        # Fixed agents for MP
        self.agents = ["Angel", "Devil", "Judge"]

    def generate_agent_prompts(self) -> Dict[str, str]:
        """Generate system prompts for each agent"""
        prompts = {
            "Angel": "You will now think step by step and provide an answer at the end of your response.",

            "Devil": "You disagree with my answer. Provide your answer and reasons.",

            "Judge": (
                "You, as the moderator, will evaluate both sides' answers and determine if there is a clear "
                "preference for an answer candidate. If so, please summarize your reasons for supporting "
                "affirmative/negative side and give the final answer that you think is correct, and the debate "
                "will conclude. If not, the debate will continue to the next round. Now please output your "
                "answer in json format, with the format as follows: "
                '{"Whether there is a preference": "Yes or No", "Supported Side": "Affirmative or Negative", '
                '"Reason": "", "debate answer": "the answer"}. '
                "Please strictly output in JSON format, do not output irrelevant content."
            )
        }
        return prompts

    def run_debate(self, question: str) -> Tuple[str, List[Dict]]:
        """
        Run the Multi-Persona debate process

        Args:
            question: The question to debate

        Returns:
            Tuple of (final_answer, debate_history)
        """
        self.debate_history = []
        prompts = self.generate_agent_prompts()

        # Track conversation history
        angel_history = []
        devil_history = []

        for round_num in range(self.config["max_rounds"]):
            round_data = {}

            # Step 1: Angel provides initial answer
            angel_messages = [
                {"role": "system", "content": prompts["Angel"]},
                {"role": "user", "content": question}
            ]

            # Add previous history if exists
            for h in angel_history:
                angel_messages.extend(h)

            angel_response = self.call_llm(angel_messages)
            round_data["Angel"] = {
                "solution": angel_response,
                "answer": self.extract_answer(angel_response)
            }

            # Update angel history
            angel_history.append([
                {"role": "assistant", "content": angel_response}
            ])

            # Step 2: Devil disagrees and provides counter-argument
            devil_messages = [
                {"role": "system", "content": prompts["Devil"]},
                {"role": "user", "content": question},
                {"role": "user", "content": f"Angel's answer: {angel_response}"}
            ]

            # Add previous devil history
            for h in devil_history:
                devil_messages.extend(h)

            devil_response = self.call_llm(devil_messages)
            round_data["Devil"] = {
                "solution": devil_response,
                "answer": self.extract_answer(devil_response)
            }

            # Update devil history
            devil_history.append([
                {"role": "assistant", "content": devil_response}
            ])

            # Step 3: Judge evaluates and decides
            judge_messages = [
                {"role": "system", "content": prompts["Judge"]},
                {"role": "user", "content": (
                    f"Question: {question}\n\n"
                    f"Affirmative (Angel) answer: {angel_response}\n\n"
                    f"Negative (Devil) answer: {devil_response}\n\n"
                    "Please evaluate and decide."
                )}
            ]

            judge_response = self.call_llm(judge_messages)
            round_data["Judge"] = {
                "solution": judge_response,
                "answer": ""
            }

            # Parse judge's decision
            try:
                # Extract JSON from judge response
                json_match = re.search(r'\{.*\}', judge_response, re.DOTALL)
                if json_match:
                    judge_decision = json.loads(json_match.group())

                    has_preference = judge_decision.get("Whether there is a preference", "No")
                    final_answer = judge_decision.get("debate answer", "")

                    round_data["Judge"]["answer"] = final_answer
                    round_data["Judge"]["has_preference"] = has_preference

                    self.debate_history.append(round_data)

                    # Check if judge has made a decision
                    if has_preference.lower() == "yes" and final_answer:
                        return final_answer, self.debate_history
                else:
                    # If JSON parsing fails, continue debate
                    round_data["Judge"]["answer"] = "Continue debate"

            except (json.JSONDecodeError, KeyError):
                # If parsing fails, continue debate
                round_data["Judge"]["answer"] = "Continue debate"

            self.debate_history.append(round_data)

        # If max rounds reached, return the judge's last answer or devil's answer
        if self.debate_history:
            last_round = self.debate_history[-1]
            if "Judge" in last_round and last_round["Judge"].get("answer"):
                return last_round["Judge"]["answer"], self.debate_history
            elif "Devil" in last_round:
                return last_round["Devil"]["answer"], self.debate_history
            elif "Angel" in last_round:
                return last_round["Angel"]["answer"], self.debate_history

        return "No consensus reached", self.debate_history

    def run(self, question: str, save_results: bool = False) -> str:
        """
        Main entry point to run MP

        Args:
            question: The question to answer
            save_results: Whether to save results to file

        Returns:
            The final answer
        """
        print(f"Running Multi-Persona debate for up to {self.config['max_rounds']} rounds...")

        final_answer, debate_history = self.run_debate(question)

        if save_results:
            self.save_results(question, final_answer, output_dir="results/MP")

        return final_answer


# Example usage
if __name__ == "__main__":
    # Example question
    question = "What is 2 + 2? Choose from: (A) 3 (B) 4 (C) 5 (D) 6"

    # Initialize MP
    mp = MultiPersona(config={
        "max_rounds": 3,
        "temperature": 0.7
    })

    # Run debate
    answer = mp.run(question, save_results=True)
    print(f"\nFinal Answer: {answer}")