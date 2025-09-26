"""
Main script to run all MAD frameworks
Supports running individual frameworks or comparing all frameworks
"""

import os
import sys
import json
from typing import Dict, Optional, List
from datetime import datetime

# Import all MAD frameworks
from som_framework import SocietyOfMinds
from mp_framework import MultiPersona
from chateval_framework import ChatEval
from eot_framework import ExchangeOfThoughts
from agentverse_framework import AgentVerse


class MADRunner:
    """Main runner for all MAD frameworks"""

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize MAD runner

        Args:
            config: Global configuration for all frameworks
        """
        self.global_config = config or {}

        # Available frameworks
        self.frameworks = {
            "SoM": SocietyOfMinds,
            "MP": MultiPersona,
            "ChatEval": ChatEval,
            "EoT": ExchangeOfThoughts,
            "AgentVerse": AgentVerse
        }

        self.results = {}

    def run_single_framework(self, framework_name: str, question: str,
                            config: Optional[Dict] = None, save_results: bool = False) -> str:
        """
        Run a single MAD framework

        Args:
            framework_name: Name of the framework to run
            question: The question to answer
            config: Framework-specific configuration
            save_results: Whether to save results to file

        Returns:
            The final answer from the framework
        """
        if framework_name not in self.frameworks:
            print(f"Error: Framework '{framework_name}' not found")
            print(f"Available frameworks: {', '.join(self.frameworks.keys())}")
            return ""

        print(f"\n{'='*60}")
        print(f"Running {framework_name}")
        print(f"{'='*60}")

        # Merge configurations
        framework_config = self.global_config.copy()
        if config:
            framework_config.update(config)

        # Initialize and run framework
        try:
            framework_class = self.frameworks[framework_name]
            framework = framework_class(config=framework_config)
            answer = framework.run(question, save_results=save_results)

            print(f"Answer from {framework_name}: {answer}")
            return answer

        except Exception as e:
            print(f"Error running {framework_name}: {e}")
            return ""

    def run_all_frameworks(self, question: str, save_results: bool = False) -> Dict[str, str]:
        """
        Run all available MAD frameworks on the same question

        Args:
            question: The question to answer
            save_results: Whether to save results to file

        Returns:
            Dictionary of framework names to their answers
        """
        print(f"\n{'#'*60}")
        print("Running all MAD frameworks")
        print(f"Question: {question}")
        print(f"{'#'*60}")

        results = {}

        for framework_name in self.frameworks.keys():
            answer = self.run_single_framework(
                framework_name,
                question,
                save_results=save_results
            )
            results[framework_name] = answer

        # Save comparison results
        if save_results:
            self.save_comparison_results(question, results)

        return results

    def save_comparison_results(self, question: str, results: Dict[str, str]):
        """
        Save comparison results to JSON file

        Args:
            question: The original question
            results: Dictionary of framework results
        """
        output_dir = "results/comparisons"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(output_dir, f"comparison_{timestamp}.json")

        comparison_data = {
            "timestamp": timestamp,
            "question": question,
            "results": results,
            "summary": self.analyze_results(results)
        }

        with open(filename, "w", encoding="utf-8") as f:
            json.dump(comparison_data, f, ensure_ascii=False, indent=2)

        print(f"\nComparison results saved to {filename}")

    def analyze_results(self, results: Dict[str, str]) -> Dict:
        """
        Analyze and summarize the results from all frameworks

        Args:
            results: Dictionary of framework results

        Returns:
            Analysis summary
        """
        from collections import Counter

        # Count answer frequencies
        answer_counts = Counter(results.values())

        # Find consensus
        most_common = answer_counts.most_common(1)
        consensus_answer = most_common[0][0] if most_common else "No consensus"
        consensus_count = most_common[0][1] if most_common else 0

        # Calculate agreement rate
        total_frameworks = len(results)
        agreement_rate = consensus_count / total_frameworks if total_frameworks > 0 else 0

        summary = {
            "total_frameworks": total_frameworks,
            "unique_answers": len(answer_counts),
            "consensus_answer": consensus_answer,
            "consensus_count": consensus_count,
            "agreement_rate": f"{agreement_rate:.2%}",
            "answer_distribution": dict(answer_counts)
        }

        return summary

    def interactive_mode(self):
        """
        Run in interactive mode where user can input questions
        """
        print("\n" + "="*60)
        print("MAD Framework Runner - Interactive Mode")
        print("="*60)
        print("\nAvailable frameworks:")
        for i, name in enumerate(self.frameworks.keys(), 1):
            print(f"  {i}. {name}")
        print(f"  {len(self.frameworks) + 1}. Run all frameworks")
        print("\n" + "="*60)

        while True:
            print("\nEnter your question (or 'quit' to exit):")
            question = input(">>> ").strip()

            if question.lower() in ['quit', 'exit', 'q']:
                print("\nThank you for using MAD Framework Runner!")
                break

            if not question:
                print("Please enter a valid question.")
                continue

            print("\nSelect framework(s) to run:")
            print("Enter number(s) separated by comma, or 'all' for all frameworks:")
            choice = input(">>> ").strip()

            # Ask for max_rounds
            print("\nEnter max debate rounds (press Enter for default):")
            max_rounds_input = input(">>> ").strip()

            # Create framework-specific config
            framework_config = {}
            if max_rounds_input:
                try:
                    framework_config["max_rounds"] = int(max_rounds_input)
                    print(f"Using max_rounds: {framework_config['max_rounds']}")
                except ValueError:
                    print("Invalid max_rounds value, using defaults")

            if choice.lower() == 'all':
                self.run_all_frameworks(question, save_results=True)
            else:
                try:
                    choices = [int(c.strip()) for c in choice.split(',')]
                    framework_names = list(self.frameworks.keys())

                    for idx in choices:
                        if 1 <= idx <= len(framework_names):
                            framework_name = framework_names[idx - 1]
                            self.run_single_framework(
                                framework_name,
                                question,
                                config=framework_config,
                                save_results=True
                            )
                        elif idx == len(framework_names) + 1:
                            self.run_all_frameworks(question, save_results=True)
                        else:
                            print(f"Invalid choice: {idx}")

                except (ValueError, IndexError) as e:
                    print(f"Invalid input: {e}")

            print("\n" + "-"*60)


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description="Run MAD frameworks")
    parser.add_argument("--framework", "-f", type=str,
                       help="Framework to run (SoM, MP, ChatEval, EoT, AgentVerse)")
    parser.add_argument("--question", "-q", type=str,
                       help="Question to answer")
    parser.add_argument("--all", "-a", action="store_true",
                       help="Run all frameworks")
    parser.add_argument("--interactive", "-i", action="store_true",
                       help="Run in interactive mode")
    parser.add_argument("--save", "-s", action="store_true",
                       help="Save results to file")
    parser.add_argument("--model", "-m", type=str, default="gpt-3.5-turbo",
                       help="Model to use (default: gpt-3.5-turbo)")
    parser.add_argument("--temperature", "-t", type=float, default=0.7,
                       help="Temperature for generation (default: 0.7)")
    parser.add_argument("--max_rounds", "-r", type=int, default=None,
                       help="Maximum number of debate rounds (default: framework-specific)")

    args = parser.parse_args()

    # Check environment variables
    if not os.environ.get("API_KEY"):
        print("Error: Please set API_KEY environment variable")
        print("Example: export API_KEY='your-api-key'")
        return

    # Set up global configuration
    global_config = {
        "model": args.model,
        "temperature": args.temperature
    }

    # Add max_rounds if specified
    if args.max_rounds is not None:
        global_config["max_rounds"] = args.max_rounds

    runner = MADRunner(config=global_config)

    if args.interactive:
        runner.interactive_mode()
    elif args.all and args.question:
        results = runner.run_all_frameworks(args.question, save_results=args.save)
        print("\n" + "="*60)
        print("Summary of Results:")
        print("="*60)
        for framework, answer in results.items():
            print(f"{framework:12} : {answer}")
    elif args.framework and args.question:
        runner.run_single_framework(
            args.framework,
            args.question,
            save_results=args.save
        )
    else:
        # Default to interactive mode
        print("No arguments provided. Starting interactive mode...")
        runner.interactive_mode()


if __name__ == "__main__":
    main()