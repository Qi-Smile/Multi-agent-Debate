"""
ChatEval implementation
Based on the paper appendix specifications
"""

from base_framework import BaseMADFramework
from typing import Dict, List, Any, Optional, Tuple
from collections import Counter


class ChatEval(BaseMADFramework):
    """ChatEval framework with General Public, Critic, and Scientist agents"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize ChatEval with default configuration

        Args:
            config: Optional configuration overrides
        """
        default_config = {
            "max_rounds": 2,
            "model": "gpt-3.5-turbo",
            "temperature": 1.0,
            "max_tokens": 1000
        }

        if config:
            default_config.update(config)

        super().__init__(default_config)

        # Fixed agents for ChatEval
        self.agents = ["General Public", "Critic", "Scientist"]

    def generate_agent_prompts(self) -> Dict[str, str]:
        """Generate system prompts for each agent based on paper specifications"""
        prompts = {
            "General Public": (
                "We would like to request your answer to this question.\n"
                "There are a few other referee assigned the same task, it's your responsibility to discuss with "
                "them and think critically before you make your final judgement.\n"
                "You are now General Public, one of the referees in this task. You are interested in the story "
                "and looking for updates on the investigation. Please think critically by yourself and note that "
                "it's your responsibility to answer the question.\n"
                "Now it's your time to talk, please make your talk short and clear, General Public!"
            ),

            "Critic": (
                "We would like to request your answer to this question.\n"
                "There are a few other referee assigned the same task, it's your responsibility to discuss with "
                "them and think critically before you make your final judgement.\n"
                "You are now Critic, one of the referees in this task. Your job is to question others judgement "
                "to make sure their judgement is well-considered.\n"
                "Now it's your time to talk, please make your talk short and clear, Critic!"
            ),

            "Scientist": (
                "We would like to request your answer to this question.\n"
                "There are a few other referee assigned the same task, it's your responsibility to discuss with "
                "them and think critically before you make your final judgement.\n"
                "You are Scientist, one of the referees in this task. You are a professional engaged in systematic "
                "study who possesses a strong background in the scientific method, critical thinking, and "
                "problem-solving abilities. Please help other people to answer the question.\n"
                "Now it's your time to talk, please make your talk short and clear, Scientist!"
            )
        }
        return prompts

    def construct_debate_message(self, agent_name: str, question: str, round_num: int) -> List[Dict[str, str]]:
        """
        Construct messages for an agent including debate history

        Args:
            agent_name: Name of the current agent
            question: The original question
            round_num: Current round number (0-indexed)

        Returns:
            List of message dictionaries
        """
        prompts = self.generate_agent_prompts()
        messages = []

        # Add system prompt
        system_content = prompts[agent_name]

        # Add debate history from previous rounds
        if round_num > 0 and self.debate_history:
            history = "\nHere's the discussion so far:\n"
            for r_idx, round_data in enumerate(self.debate_history[:round_num]):
                history += f"\n--- Round {r_idx + 1} ---\n"
                for agent, data in round_data.items():
                    history += f"{agent}: {data['solution']}\n"

            # Add current round's previous speakers
            if round_num < len(self.debate_history):
                current_round = self.debate_history[round_num]
                agent_order = ["General Public", "Critic", "Scientist"]
                current_idx = agent_order.index(agent_name)

                if current_idx > 0:
                    history += f"\n--- Round {round_num + 1} ---\n"
                    for prev_agent in agent_order[:current_idx]:
                        if prev_agent in current_round:
                            history += f"{prev_agent}: {current_round[prev_agent]['solution']}\n"

            system_content = system_content.replace(
                "Now it's your time to talk",
                history + "\nNow it's your time to talk"
            )

        messages.append({"role": "system", "content": system_content})
        messages.append({"role": "user", "content": f"Question: {question}"})

        return messages

    def run_debate(self, question: str) -> Tuple[str, List[Dict]]:
        """
        Run the ChatEval debate process

        Args:
            question: The question to debate

        Returns:
            Tuple of (final_answer, debate_history)
        """
        self.debate_history = []

        for round_num in range(self.config["max_rounds"]):
            round_data = {}

            # Each agent speaks in order: General Public -> Critic -> Scientist
            for agent_name in self.agents:
                messages = self.construct_debate_message(agent_name, question, round_num)

                # Generate response
                response = self.call_llm(messages)

                # Store the response
                round_data[agent_name] = {
                    "solution": response,
                    "answer": self.extract_answer(response)
                }

                # Update debate history for the current round
                if round_num >= len(self.debate_history):
                    self.debate_history.append({})
                self.debate_history[round_num][agent_name] = round_data[agent_name]

        # Aggregate answers using majority voting from the final round
        final_answer = self.aggregate_final_answers()

        return final_answer, self.debate_history

    def aggregate_final_answers(self) -> str:
        """
        Aggregate final answers using majority voting

        Returns:
            The final aggregated answer
        """
        if not self.debate_history:
            return "No answer generated"

        # Get answers from the last round
        last_round = self.debate_history[-1]
        answers = []

        for agent_name, data in last_round.items():
            answer = data.get("answer", "")
            if answer:
                answers.append(answer)

        if not answers:
            # If no clear answers, return Scientist's full response
            return last_round.get("Scientist", {}).get("solution", "No answer")

        # Majority voting
        vote_counts = Counter(answers)
        most_common = vote_counts.most_common(1)

        if most_common:
            return most_common[0][0]

        return answers[-1]  # Default to Scientist's answer

    def run(self, question: str, save_results: bool = False) -> str:
        """
        Main entry point to run ChatEval

        Args:
            question: The question to answer
            save_results: Whether to save results to file

        Returns:
            The final answer
        """
        print(f"Running ChatEval for {self.config['max_rounds']} rounds...")

        final_answer, debate_history = self.run_debate(question)

        if save_results:
            self.save_results(question, final_answer, output_dir="results/ChatEval")

        return final_answer


# Example usage
if __name__ == "__main__":
    # Example question
    question = "What is the largest planet in our solar system? Choose from: (A) Earth (B) Mars (C) Jupiter (D) Saturn"

    # Initialize ChatEval
    ce = ChatEval(config={
        "max_rounds": 2,
        "temperature": 0.7
    })

    # Run debate
    answer = ce.run(question, save_results=True)
    print(f"\nFinal Answer: {answer}")