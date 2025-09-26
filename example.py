"""
Example script showing how to use the MAD frameworks
"""

import os
from som_framework import SocietyOfMinds
from mp_framework import MultiPersona
from chateval_framework import ChatEval
from eot_framework import ExchangeOfThoughts
from agentverse_framework import AgentVerse

def run_example():
    """Run a simple example with all frameworks"""

    # Make sure API_KEY is set
    if not os.environ.get("API_KEY"):
        print("Error: Please set API_KEY environment variable")
        print("Example: export API_KEY='your-api-key'")
        return

    # Example question (multiple choice format works best)
    question = """
    What is the primary purpose of the 'finally' block in Python's try-except statement?

    (A) To catch all exceptions that were not caught by except blocks
    (B) To define code that must be executed regardless of whether an exception occurred
    (C) To raise a new exception after catching one
    (D) To retry the code in the try block if an exception occurred
    """

    # Configuration for all frameworks
    config = {
        "model": "gpt-3.5-turbo",  # or any other model you prefer
        "temperature": 0.7,
        "max_tokens": 500,
        "max_rounds": 2  # Keep it short for the example
    }

    print("="*60)
    print("Multi-Agent Debate Framework Example")
    print("="*60)
    print(f"\nQuestion: {question.strip()}")
    print("\n" + "="*60)

    # Dictionary to store results
    results = {}

    # 1. Society of Minds
    print("\n1. Running Society of Minds (SoM)...")
    try:
        som = SocietyOfMinds(config={**config, "num_agents": 3})
        som_answer = som.run(question)
        results["SoM"] = som_answer
        print(f"   Answer: {som_answer}")
    except Exception as e:
        print(f"   Error: {e}")
        results["SoM"] = "Error"

    # 2. Multi-Persona
    print("\n2. Running Multi-Persona (MP)...")
    try:
        mp = MultiPersona(config={**config, "max_rounds": 3})
        mp_answer = mp.run(question)
        results["MP"] = mp_answer
        print(f"   Answer: {mp_answer}")
    except Exception as e:
        print(f"   Error: {e}")
        results["MP"] = "Error"

    # 3. ChatEval
    print("\n3. Running ChatEval...")
    try:
        ce = ChatEval(config=config)
        ce_answer = ce.run(question)
        results["ChatEval"] = ce_answer
        print(f"   Answer: {ce_answer}")
    except Exception as e:
        print(f"   Error: {e}")
        results["ChatEval"] = "Error"

    # 4. Exchange of Thoughts
    print("\n4. Running Exchange of Thoughts (EoT)...")
    try:
        eot = ExchangeOfThoughts(config={**config, "max_rounds": 3})
        eot_answer = eot.run(question)
        results["EoT"] = eot_answer
        print(f"   Answer: {eot_answer}")
    except Exception as e:
        print(f"   Error: {e}")
        results["EoT"] = "Error"

    # 5. AgentVerse
    print("\n5. Running AgentVerse...")
    try:
        av = AgentVerse(config={**config, "cnt_critic_agents": 2})
        av_answer = av.run(question)
        results["AgentVerse"] = av_answer
        print(f"   Answer: {av_answer}")
    except Exception as e:
        print(f"   Error: {e}")
        results["AgentVerse"] = "Error"

    # Summary
    print("\n" + "="*60)
    print("Summary of Results:")
    print("="*60)
    for framework, answer in results.items():
        print(f"{framework:12} : {answer}")

    # Find consensus
    from collections import Counter
    valid_answers = [a for a in results.values() if a != "Error"]
    if valid_answers:
        consensus = Counter(valid_answers).most_common(1)[0]
        print("\n" + "="*60)
        print(f"Most common answer: {consensus[0]} (chosen by {consensus[1]} frameworks)")
        print("="*60)

    print("\nNote: The correct answer is (B) - To define code that must be executed regardless of whether an exception occurred")


if __name__ == "__main__":
    run_example()