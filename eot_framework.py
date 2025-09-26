"""
Exchange of Thoughts (EoT) implementation
Based on the paper appendix specifications
"""

from base_framework import BaseMADFramework
from typing import Dict, List, Any, Optional, Tuple
import re
from difflib import SequenceMatcher


class ExchangeOfThoughts(BaseMADFramework):
    """Exchange of Thoughts (EoT) framework with Kitty, Ben, and Peter agents"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize EoT with default configuration

        Args:
            config: Optional configuration overrides
        """
        default_config = {
            "max_rounds": 5,  # Maximum rounds with early stopping
            "model": "gpt-3.5-turbo",
            "temperature": 1.0,
            "max_tokens": 1000,
            "confidence_threshold": 0.5  # Threshold for confidence evaluation
        }

        if config:
            default_config.update(config)

        super().__init__(default_config)

        # Fixed agents for EoT with specific personas
        self.agents = ["Kitty", "Ben", "Peter"]
        self.agent_answers_history = {agent: [] for agent in self.agents}

    def generate_agent_prompts(self) -> Dict[str, str]:
        """Generate persona prompts for each agent based on paper specifications"""
        prompts = {
            "Kitty": (
                "You are Kitty, a high school student admired for your attentiveness and detail-oriented nature. "
                "Your friends often rely on you to catch details they might have missed in their work. Your "
                "task is to carefully analyze the presented problem, apply your attentive skills, and piece "
                "together a detailed solution. Afterward, you'll have the opportunity to review the solutions "
                "provided by your friends, offering insights and suggestions. Your careful revisions will help "
                "all of you to enhance your understanding and arrive at the most accurate solutions possible."
            ),

            "Ben": (
                "You are Ben, a high school student with a track record of excellent "
                "grades, particularly in academics. Your friends admire your diligence and often seek your "
                "guidance in their studies. Your role is to scrutinize the problem at hand with your usual "
                "attention to detail, drawing from your vast knowledge. After considering "
                "your friends' approaches, carefully construct your answer, ensuring to clarify each step of your "
                "process. Your clear and logical explanations are valuable, as they will serve as a benchmark "
                "for your friends to compare and refine their own solutions."
            ),

            "Peter": (
                "You are Peter, a high school student recognized for your unique problem-solving abilities. "
                "Your peers often turn to you for assistance when they encounter challenging tasks, as they "
                "appreciate your knack for devising creative solutions. Today, your challenge is to dissect "
                "the given problem, leveraging your unique problem-solving strategies. Once you've "
                "crafted your solution, share it with your friends, Ben and Kitty, so they can see a different "
                "perspective. Your innovative approach will not only provide an answer but also inspire Ben "
                "and Kitty to think outside the box and possibly revise their own solutions."
            )
        }
        return prompts

    def calculate_confidence(self, agent: str) -> float:
        """
        Calculate confidence based on answer consistency

        Args:
            agent: The agent name

        Returns:
            Confidence score between 0 and 1
        """
        answers = self.agent_answers_history[agent]
        if len(answers) < 2:
            return 0.5  # Default confidence

        # Calculate similarity between recent answers
        recent_answers = answers[-2:]
        similarity = SequenceMatcher(None, recent_answers[0], recent_answers[1]).ratio()
        return similarity

    def construct_debate_message(self, agent_name: str, question: str, round_num: int) -> List[Dict[str, str]]:
        """
        Construct messages for an agent including friend's solutions and confidence

        Args:
            agent_name: Name of the current agent
            question: The original question
            round_num: Current round number (0-indexed)

        Returns:
            List of message dictionaries
        """
        prompts = self.generate_agent_prompts()
        messages = []

        # Add persona prompt
        messages.append({"role": "system", "content": prompts[agent_name]})

        if round_num == 0:
            # First round - just solve the problem
            messages.append({
                "role": "user",
                "content": question
            })
        else:
            # Subsequent rounds - include friends' solutions with confidence
            friends_info = "Here is a solution process from your friend:\n"

            # Get other agents' solutions from previous round
            prev_round = self.debate_history[round_num - 1]
            for friend in self.agents:
                if friend != agent_name and friend in prev_round:
                    confidence = self.calculate_confidence(friend)
                    friends_info += (
                        f"{friend}'s solution: {prev_round[friend]['solution']}\n"
                        f"{friend}'s confidence in this solution is: {confidence:.2f}\n\n"
                    )

            friends_info += (
                "Based on your friend's solution, carefully re-examine your previous answer. "
                "If your friend's confidence level is below 0.5, it suggests a high probability that the solution might be incorrect. "
                "Remember, solutions with high confidence can also be wrong. Utilize your talent and critical "
                "thinking to provide a new step-by-step solution process.\n"
                "Provide the new solution directly, refrain from commenting on your friend's approach, and "
                "conclude by stating the answer."
            )

            messages.append({"role": "user", "content": question})
            messages.append({"role": "user", "content": friends_info})

        return messages

    def check_consensus(self) -> bool:
        """
        Check if all agents have reached consensus

        Returns:
            True if consensus is reached, False otherwise
        """
        if not self.debate_history:
            return False

        last_round = self.debate_history[-1]
        answers = []

        for agent in self.agents:
            if agent in last_round:
                answer = last_round[agent].get("answer", "")
                if answer:
                    answers.append(answer)

        if len(answers) < len(self.agents):
            return False

        # Check if all answers are similar
        for i in range(len(answers) - 1):
            similarity = SequenceMatcher(None, answers[i], answers[i + 1]).ratio()
            if similarity < 0.8:  # 80% similarity threshold
                return False

        return True

    def run_debate(self, question: str) -> Tuple[str, List[Dict]]:
        """
        Run the Exchange of Thoughts debate process with early stopping

        Args:
            question: The question to debate

        Returns:
            Tuple of (final_answer, debate_history)
        """
        self.debate_history = []
        self.agent_answers_history = {agent: [] for agent in self.agents}

        for round_num in range(self.config["max_rounds"]):
            round_data = {}

            # Each agent provides their solution
            for agent_name in self.agents:
                messages = self.construct_debate_message(agent_name, question, round_num)

                # Generate response
                response = self.call_llm(messages)

                # Extract answer
                answer = self.extract_answer(response)

                # Store the response
                round_data[agent_name] = {
                    "solution": response,
                    "answer": answer,
                    "confidence": self.calculate_confidence(agent_name) if round_num > 0 else 0.5
                }

                # Update answer history
                self.agent_answers_history[agent_name].append(answer)

            self.debate_history.append(round_data)

            # Check for early stopping (consensus reached)
            if self.check_consensus():
                print(f"Consensus reached at round {round_num + 1}")
                break

        # Get final answer (Ben's answer as he's the synthesizer, or majority vote)
        final_answer = self.get_final_answer()

        return final_answer, self.debate_history

    def get_final_answer(self) -> str:
        """
        Get the final answer, prioritizing Ben's answer or using majority voting

        Returns:
            The final answer
        """
        if not self.debate_history:
            return "No answer generated"

        last_round = self.debate_history[-1]

        # Prioritize Ben's answer (as he synthesizes)
        if "Ben" in last_round and last_round["Ben"]["answer"]:
            return last_round["Ben"]["answer"]

        # Otherwise use majority voting
        from collections import Counter
        answers = []

        for agent, data in last_round.items():
            answer = data.get("answer", "")
            if answer:
                answers.append(answer)

        if answers:
            vote_counts = Counter(answers)
            most_common = vote_counts.most_common(1)
            if most_common:
                return most_common[0][0]

        return "No consensus reached"

    def run(self, question: str, save_results: bool = False) -> str:
        """
        Main entry point to run EoT

        Args:
            question: The question to answer
            save_results: Whether to save results to file

        Returns:
            The final answer
        """
        print(f"Running Exchange of Thoughts for up to {self.config['max_rounds']} rounds...")

        final_answer, debate_history = self.run_debate(question)

        if save_results:
            self.save_results(question, final_answer, output_dir="results/EoT")

        return final_answer


# Example usage
if __name__ == "__main__":
    # Example question
    question = "If a train travels at 60 km/h for 2 hours, how far does it travel? Choose from: (A) 100 km (B) 120 km (C) 140 km (D) 160 km"

    # Initialize EoT
    eot = ExchangeOfThoughts(config={
        "max_rounds": 5,
        "temperature": 0.7
    })

    # Run debate
    answer = eot.run(question, save_results=True)
    print(f"\nFinal Answer: {answer}")