"""
AgentVerse implementation
Based on the paper appendix specifications
"""

from base_framework import BaseMADFramework
from typing import Dict, List, Any, Optional, Tuple
import re


class AgentVerse(BaseMADFramework):
    """AgentVerse framework with dynamic role assignment"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize AgentVerse with default configuration

        Args:
            config: Optional configuration overrides
        """
        default_config = {
            "max_rounds": 3,
            "cnt_critic_agents": 3,  # Number of critic agents
            "model": "gpt-3.5-turbo",
            "temperature": 1.0,
            "max_tokens": 1000
        }

        if config:
            default_config.update(config)

        super().__init__(default_config)

        # AgentVerse has dynamic agents
        self.role_assigner = "Role Assigner"
        self.solver = "Solver"
        self.evaluator = "Evaluator"
        self.critics = []

    def generate_agent_prompts(self) -> Dict[str, str]:
        """Generate prompts for each agent type based on paper specifications"""
        prompts = {
            "Role Assigner": (
                "# Role Description\n"
                "You are the leader of a group, now you are facing a problem:\n"
                "{question}\n"
                "You can recruit {cnt_critic_agents} people to solve the logic problem. What people will you recruit?\n"
                "Here are some suggestions: mathematician, logician, philosopher, scientist, etc.\n"
                "Response Format Guidance\n"
                "You should respond with a list of expert description. For example:\n"
                "1. an electrical engineer specified in the field of xxx.\n"
                "2. an economist who is good at xxx.\n"
                "3. a lawyer with a good knowledge of xxx.\n"
                "...\n"
                "Only respond with the description of each role. Do not include your reason."
            ),

            "Solver": (
                "Using these information, can you provide the correct solution to the problem? "
                "Explain your reasoning and solve the problem step by step. "
                "Your final answer should be a single capital letter, which is the label of choice, "
                "in the form \\boxed{answer}, at the end of your response."
            ),

            "Critic": (
                "You are in a discussion group, aiming to collaborative solve the following logic problem:\n"
                "{question}\n"
                "You are {role_description}. Based on your knowledge, can you check the correctness of the "
                "solutions given above? You should give your correct solution to the problem step by step.\n"
                "When responding, you should follow the following rules:\n"
                "1. Double-check the above solutions, give your critics, then generate the correct solution step by step.\n"
                "2. If the final answer in your solution is the same as the final answer in the above provided "
                "solution, end your response with a special token \"[Agree]\".\n"
                "3. You must highlight your final answer in the form \\boxed{answer} at the end of your response. "
                "The answer must be a single letter.\n"
                "Now give your response."
            ),

            "Evaluator": (
                "Problem:\n"
                "{question}\n"
                "Solution:\n"
                "{solution}\n"
                "You are a logic problem lover. Above is a logic problem and a solution. "
                "Check whether the solution and the deduction is correct. "
                "If the deduction is wrong, you should explain why it is wrong, but do not give your solution. "
                "When it is correct, output a correctness of 1 and why it is correct.\n"
                "You should respond in the following format:\n"
                "Correctness: (0 or 1, 0 is wrong, and 1 is correct)\n"
                "Response: (explain in details why it is wrong or correct. do not provide your solution)"
            )
        }
        return prompts

    def assign_roles(self, question: str) -> List[str]:
        """
        Use Role Assigner to assign critic roles

        Args:
            question: The problem to solve

        Returns:
            List of role descriptions
        """
        prompts = self.generate_agent_prompts()
        # Use safer string replacement to avoid format string issues
        role_prompt = prompts["Role Assigner"].replace(
            "{question}", question
        ).replace(
            "{cnt_critic_agents}", str(self.config["cnt_critic_agents"])
        )

        messages = [
            {"role": "system", "content": role_prompt}
        ]

        response = self.call_llm(messages)

        # Parse role descriptions
        roles = []
        lines = response.split('\n')
        for line in lines:
            # Match numbered list items
            if re.match(r'^\d+\.', line):
                role_desc = re.sub(r'^\d+\.\s*', '', line).strip()
                if role_desc:
                    roles.append(role_desc)

        # Ensure we have the right number of critics
        while len(roles) < self.config["cnt_critic_agents"]:
            roles.append(f"Expert {len(roles) + 1} in problem solving")

        return roles[:self.config["cnt_critic_agents"]]

    def run_debate(self, question: str) -> Tuple[str, List[Dict]]:
        """
        Run the AgentVerse debate process with dynamic role assignment

        Args:
            question: The question to debate

        Returns:
            Tuple of (final_answer, debate_history)
        """
        self.debate_history = []
        prompts = self.generate_agent_prompts()
        correctness_achieved = False

        for round_num in range(self.config["max_rounds"]):
            round_data = {}

            # Step 1: Role Assignment (only in first round)
            if round_num == 0:
                critic_roles = self.assign_roles(question)
                round_data["Role Assigner"] = {
                    "solution": "\n".join([f"{i+1}. {role}" for i, role in enumerate(critic_roles)]),
                    "answer": "Roles assigned"
                }
            else:
                # Use previous round's roles
                critic_roles = self.critics

            self.critics = critic_roles

            # Step 2: Solver provides initial solution
            solver_messages = [
                {"role": "system", "content": prompts["Solver"]},
                {"role": "user", "content": question}
            ]

            solver_response = self.call_llm(solver_messages)
            solver_answer = self.extract_answer_boxed(solver_response)

            round_data["Solver"] = {
                "solution": solver_response,
                "answer": solver_answer
            }

            # Step 3: Critics review and provide feedback
            all_agree = True
            for i, role_desc in enumerate(critic_roles):
                # Use safer string replacement to avoid format string issues
                critic_prompt = prompts["Critic"].replace("{question}", question).replace("{role_description}", role_desc)

                critic_messages = [
                    {"role": "system", "content": critic_prompt},
                    {"role": "user", "content": f"Solver's solution: {solver_response}"}
                ]

                critic_response = self.call_llm(critic_messages)
                critic_answer = self.extract_answer_boxed(critic_response)

                # Check if critic agrees
                agrees = "[Agree]" in critic_response

                round_data[f"Critic {i+1}"] = {
                    "solution": critic_response,
                    "answer": critic_answer,
                    "agrees": agrees,
                    "role": role_desc
                }

                if not agrees:
                    all_agree = False

            # Step 4: Evaluator assesses the solutions
            # Get the best solution (from solver or a disagreeing critic)
            best_solution = solver_response
            if not all_agree:
                # Use the first critic's solution that disagrees
                for i in range(len(critic_roles)):
                    if f"Critic {i+1}" in round_data and not round_data[f"Critic {i+1}"]["agrees"]:
                        best_solution = round_data[f"Critic {i+1}"]["solution"]
                        break

            # Use safer string replacement to avoid format string issues
            evaluator_prompt = prompts["Evaluator"].replace(
                "{question}", question
            ).replace(
                "{solution}", best_solution
            )

            evaluator_messages = [
                {"role": "system", "content": evaluator_prompt}
            ]

            evaluator_response = self.call_llm(evaluator_messages)

            # Parse correctness
            correctness_match = re.search(r'Correctness:\s*(\d)', evaluator_response)
            correctness = int(correctness_match.group(1)) if correctness_match else 0

            extracted_answer = ""
            if correctness == 1:
                extracted_answer = self.extract_answer_boxed(best_solution)
                if not extracted_answer:
                    # Fallback: try to extract from evaluator response
                    extracted_answer = self.extract_answer_boxed(evaluator_response)

            round_data["Evaluator"] = {
                "solution": evaluator_response,
                "answer": extracted_answer,
                "correctness": correctness
            }

            self.debate_history.append(round_data)

            # Check for early stopping
            if correctness == 1:
                correctness_achieved = True
                break

        # Determine final answer
        final_answer = self.get_final_answer()

        return final_answer, self.debate_history

    def extract_answer_boxed(self, response: str) -> str:
        """
        Extract answer from boxed format

        Args:
            response: The response containing boxed answer

        Returns:
            The extracted answer
        """
        # Look for \boxed{answer} format
        match = re.search(r'\\boxed\{([^}]+)\}', response)
        if match:
            return match.group(1).strip()

        # Fallback to standard extraction
        return self.extract_answer(response)

    def get_final_answer(self) -> str:
        """
        Get the final answer from the debate history

        Returns:
            The final answer
        """
        if not self.debate_history:
            return "No answer generated"

        # Look for the last round with correctness = 1
        for round_data in reversed(self.debate_history):
            if "Evaluator" in round_data and round_data["Evaluator"].get("correctness") == 1:
                # First try to get the stored answer
                answer = round_data["Evaluator"].get("answer", "")
                if answer:
                    return answer

                # Fallback: extract from the evaluator's solution
                evaluator_solution = round_data["Evaluator"].get("solution", "")
                if evaluator_solution:
                    extracted = self.extract_answer_boxed(evaluator_solution)
                    if extracted:
                        return extracted

        # If no correct answer, use the last solver's answer
        for round_data in reversed(self.debate_history):
            if "Solver" in round_data:
                # Try to get stored answer first
                answer = round_data["Solver"].get("answer", "")
                if answer:
                    return answer

                # Fallback: extract from solver's solution
                solver_solution = round_data["Solver"].get("solution", "")
                if solver_solution:
                    extracted = self.extract_answer_boxed(solver_solution)
                    if extracted:
                        return extracted

        return "No consensus reached"

    def run(self, question: str, save_results: bool = False) -> str:
        """
        Main entry point to run AgentVerse

        Args:
            question: The question to answer
            save_results: Whether to save results to file

        Returns:
            The final answer
        """
        print(f"Running AgentVerse with {self.config['cnt_critic_agents']} critics for up to {self.config['max_rounds']} rounds...")

        final_answer, debate_history = self.run_debate(question)

        if save_results:
            self.save_results(question, final_answer, output_dir="results/AgentVerse")

        return final_answer


# Example usage
if __name__ == "__main__":
    # Example question
    question = "A farmer has 17 sheep. All but 9 die. How many are left? Choose from: (A) 8 (B) 9 (C) 17 (D) 0"

    # Initialize AgentVerse
    av = AgentVerse(config={
        "max_rounds": 3,
        "cnt_critic_agents": 2,
        "temperature": 0.7
    })

    # Run debate
    answer = av.run(question, save_results=True)
    print(f"\nFinal Answer: {answer}")