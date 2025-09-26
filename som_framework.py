"""
Society of Minds (SoM) implementation
Based on the paper appendix specifications
"""

from base_framework import BaseMADFramework
from typing import Dict, List, Any, Optional, Tuple
import re


class SocietyOfMinds(BaseMADFramework):
    """Society of Minds (SoM) - the foundational MAD framework"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize SoM with default configuration

        Args:
            config: Optional configuration overrides
        """
        default_config = {
            "num_agents": 3,
            "max_rounds": 2,
            "model": "gpt-3.5-turbo",
            "temperature": 1.0,
            "max_tokens": 1000
        }

        if config:
            default_config.update(config)

        super().__init__(default_config)

        # Initialize agents
        self.agents = [f"Agent{i+1}" for i in range(self.config["num_agents"])]

    def generate_agent_prompts(self) -> List[str]:
        """Generate prompts for each agent - not used in SoM as prompts are dynamic"""
        return []

    def construct_debate_prompt(self, agent_id: str, round_num: int, question: str) -> List[Dict[str, str]]:
        """
        Construct the debate prompt for an agent based on previous solutions

        Args:
            agent_id: The ID of the current agent
            round_num: Current round number (0-indexed)
            question: The original question

        Returns:
            List of message dictionaries for the API call
        """
        messages = []

        if round_num == 0:
            # First round - just answer the question
            messages.append({
                "role": "user",
                "content": question
            })
        else:
            # Subsequent rounds - include other agents' solutions
            debate_prompt = "These are the solutions to the problem from other agents:\n"

            # Get solutions from the previous round
            prev_round = self.debate_history[round_num - 1]
            for other_agent, solution in prev_round.items():
                if other_agent != agent_id:
                    debate_prompt += f"\nOne agent's solution: {solution['solution']}"

            debate_prompt += "\n\nUse these opinions carefully as additional advice, can you provide an updated answer? "
            debate_prompt += "Make sure to state your answer at the end of the response."

            messages.append({
                "role": "user",
                "content": question
            })
            messages.append({
                "role": "assistant",
                "content": prev_round.get(agent_id, {}).get("solution", "Let me think about this problem.")
            })
            messages.append({
                "role": "user",
                "content": debate_prompt
            })

        return messages

    def aggregate_answers(self, round_data: Dict[str, Dict]) -> str:
        """
        Aggregate answers from all agents using majority voting

        Args:
            round_data: Dictionary of agent responses for the round

        Returns:
            The final aggregated answer
        """
        answers = []
        for agent_id, data in round_data.items():
            answer = self.extract_answer(data["solution"])
            if answer:
                answers.append(answer)

        if not answers:
            # If no clear answers extracted, return the first agent's full solution
            return list(round_data.values())[0]["solution"]

        # Majority voting
        from collections import Counter
        vote_counts = Counter(answers)

        # Get the most common answer
        most_common = vote_counts.most_common(1)
        if most_common:
            return most_common[0][0]

        return answers[0]  # Fallback to first answer

    def run_debate(self, question: str) -> Tuple[str, List[Dict]]:
        """
        Run the Society of Minds debate process

        Args:
            question: The question to debate

        Returns:
            Tuple of (final_answer, debate_history)
        """
        self.debate_history = []

        for round_num in range(self.config["max_rounds"]):
            round_data = {}

            # Each agent generates a response
            for agent_id in self.agents:
                messages = self.construct_debate_prompt(agent_id, round_num, question)

                # Generate response
                response = self.call_llm(messages)

                # Store the response
                round_data[agent_id] = {
                    "solution": response,
                    "answer": self.extract_answer(response)
                }

            self.debate_history.append(round_data)

        # Aggregate final answers from the last round
        final_answer = self.aggregate_answers(self.debate_history[-1])

        return final_answer, self.debate_history

    def run(self, question: str, save_results: bool = False) -> str:
        """
        Main entry point to run SoM

        Args:
            question: The question to answer
            save_results: Whether to save results to file

        Returns:
            The final answer
        """
        print(f"Running Society of Minds with {self.config['num_agents']} agents for {self.config['max_rounds']} rounds...")

        final_answer, debate_history = self.run_debate(question)

        if save_results:
            self.save_results(question, final_answer, output_dir="results/SoM")

        return final_answer


# Example usage
if __name__ == "__main__":
    # Example question
    question = "What is the capital of France? Choose from: (A) London (B) Paris (C) Berlin (D) Rome"

    # Initialize SoM
    som = SocietyOfMinds(config={
        "num_agents": 3,
        "max_rounds": 2,
        "temperature": 0.7
    })

    # Run debate
    answer = som.run(question, save_results=True)
    print(f"\nFinal Answer: {answer}")