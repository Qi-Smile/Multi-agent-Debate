# Multi-Agent Debate (MAD) Framework Implementation

This project implements multiple Multi-Agent Debate (MAD) frameworks based on the paper "If Multi-Agent Debate is the Answer, What is the Question?" These implementations follow the specifications provided in the paper's appendix.

## Implemented Frameworks

1. **Society of Minds (SoM)** - The foundational MAD framework with multiple agents debating and using majority voting
2. **Multi-Persona (MP)** - Angel vs Devil debate with a Judge moderator
3. **ChatEval** - General Public, Critic, and Scientist agents with different perspectives
4. **Exchange of Thoughts (EoT)** - Kitty, Ben, and Peter with distinct personas and confidence evaluation
5. **AgentVerse** - Dynamic role assignment with solver, critics, and evaluator

## Installation

1. Clone or download this repository
2. Install required dependencies:
```bash
pip install openai>=1.0.0
```

3. Set environment variables for OpenAI API:
```bash
# Linux/Mac
export API_KEY="your-openai-api-key"
export BASE_URL="https://api.openai.com/v1"  # Optional, defaults to OpenAI

# Windows
set API_KEY=your-openai-api-key
set BASE_URL=https://api.openai.com/v1
```

## Usage

### Interactive Mode

The easiest way to use the frameworks is through the interactive mode:

```bash
python mad_runner.py --interactive
```

This will start an interactive session where you can:
- Input questions
- Choose which framework(s) to run
- Compare results across all frameworks

### Command Line Usage

Run a single framework:
```bash
python mad_runner.py --framework SoM --question "What is 2+2? (A) 3 (B) 4 (C) 5" --save

# With custom max_rounds
python mad_runner.py --framework SoM --question "What is 2+2?" --max_rounds 3 --save
```

Run all frameworks and compare:
```bash
python mad_runner.py --all --question "What is the capital of France?" --save

# With custom max_rounds for all frameworks
python mad_runner.py --all --question "What is the capital of France?" --max_rounds 3 --save
```

### Programmatic Usage

You can also use the frameworks directly in your Python code:

```python
from som_framework import SocietyOfMinds
from mp_framework import MultiPersona
from chateval_framework import ChatEval
from eot_framework import ExchangeOfThoughts
from agentverse_framework import AgentVerse

# Example: Using Society of Minds
som = SocietyOfMinds(config={
    "num_agents": 3,
    "max_rounds": 2,
    "temperature": 0.7,
    "model": "gpt-3.5-turbo"
})

question = "What is 2+2? Choose from: (A) 3 (B) 4 (C) 5 (D) 6"
answer = som.run(question, save_results=True)
print(f"Answer: {answer}")
```

## Command Line Arguments

- `--framework, -f`: Framework to run (SoM, MP, ChatEval, EoT, AgentVerse)
- `--question, -q`: Question to answer
- `--all, -a`: Run all frameworks
- `--interactive, -i`: Run in interactive mode
- `--save, -s`: Save results to file
- `--model, -m`: Model to use (default: gpt-3.5-turbo)
- `--temperature, -t`: Temperature for generation (default: 0.7)
- `--max_rounds, -r`: Maximum number of debate rounds (overrides framework defaults)

## Configuration

Each framework can be configured with the following parameters:

- `model`: The OpenAI model to use (default: "gpt-3.5-turbo")
- `temperature`: Generation temperature (0.0-1.0, default: 1.0)
- `max_tokens`: Maximum tokens per response (default: 1000)
- `max_rounds`: Maximum debate rounds (varies by framework)
- Framework-specific parameters (e.g., `num_agents` for SoM, `cnt_critic_agents` for AgentVerse)

## File Structure

```
MAD/
├── base_framework.py         # Base class for all MAD frameworks
├── som_framework.py          # Society of Minds implementation
├── mp_framework.py           # Multi-Persona implementation
├── chateval_framework.py     # ChatEval implementation
├── eot_framework.py          # Exchange of Thoughts implementation
├── agentverse_framework.py   # AgentVerse implementation
├── mad_runner.py            # Main runner script
└── results/                 # Output directory for results
    ├── SoM/                 # SoM results
    ├── MP/                  # MP results
    ├── ChatEval/            # ChatEval results
    ├── EoT/                 # EoT results
    ├── AgentVerse/          # AgentVerse results
    └── comparisons/         # Comparison results
```

## Output Format

Results are saved in JSON format with the following structure:

```json
{
  "framework": "Framework Name",
  "timestamp": "20240101_120000",
  "config": {
    "model": "gpt-3.5-turbo",
    "temperature": 0.7,
    ...
  },
  "question": "The original question",
  "debate_history": [
    {
      "Agent1": {
        "solution": "Full response",
        "answer": "Extracted answer"
      },
      ...
    }
  ],
  "final_answer": "The final answer"
}
```

## Framework Differences

### Society of Minds (SoM)
- Multiple identical agents (default: 3)
- Agents share solutions and refine answers
- Final answer by majority voting

### Multi-Persona (MP)
- Fixed roles: Angel (affirmative), Devil (negative), Judge
- Early stopping when Judge reaches decision
- Maximum 5 rounds

### ChatEval
- Three distinct personas: General Public, Critic, Scientist
- Sequential speaking order
- Fixed number of rounds (default: 2)

### Exchange of Thoughts (EoT)
- Three students with different strengths: Kitty (detail-oriented), Ben (synthesizer), Peter (creative)
- Confidence-based evaluation
- Early stopping on consensus

### AgentVerse
- Dynamic role assignment based on question
- Solver generates initial solution
- Critics review and provide feedback
- Evaluator determines correctness

## Notes

- Ensure your API key has sufficient quota for multiple LLM calls
- Results are automatically saved to the `results/` directory when `--save` flag is used
- The frameworks follow the original paper's specifications as closely as possible
- Temperature and other parameters can significantly affect results

## Citation

If you use this implementation, please cite the original paper:
```
If Multi-Agent Debate is the Answer, What is the Question?
[Authors and publication details from the paper]
```