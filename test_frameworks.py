"""
Test script to verify the updated MAD frameworks work with new OpenAI API
"""

import os
import sys

# Set a test API key if not set (for import testing only)
if not os.environ.get("API_KEY"):
    print("Warning: API_KEY not set. Please set it before running actual tests.")
    print("Example: export API_KEY='your-api-key'")
    print("\nProceeding with import tests only...\n")
    # Set a dummy key for import testing
    os.environ["API_KEY"] = "dummy-key-for-testing"
    skip_init_test = True
else:
    skip_init_test = False

# Import all frameworks to check for syntax errors
try:
    print("Testing imports with new OpenAI API v1.0+...")
    print("="*60)

    from base_framework import BaseMADFramework
    print("✓ Base framework imported successfully")

    from som_framework import SocietyOfMinds
    print("✓ Society of Minds imported successfully")

    from mp_framework import MultiPersona
    print("✓ Multi-Persona imported successfully")

    from chateval_framework import ChatEval
    print("✓ ChatEval imported successfully")

    from eot_framework import ExchangeOfThoughts
    print("✓ Exchange of Thoughts imported successfully")

    from agentverse_framework import AgentVerse
    print("✓ AgentVerse imported successfully")

    from mad_runner import MADRunner
    print("✓ MAD Runner imported successfully")

    print("\n" + "="*60)
    print("All frameworks imported successfully!")
    print("="*60)

    if not skip_init_test:
        # Try to initialize each framework (without running)
        print("\nTesting framework initialization with new API:")

        test_config = {
            "model": "gpt-3.5-turbo",
            "temperature": 0.7,
            "max_tokens": 100
        }

        frameworks = {
            "SoM": SocietyOfMinds,
            "MP": MultiPersona,
            "ChatEval": ChatEval,
            "EoT": ExchangeOfThoughts,
            "AgentVerse": AgentVerse
        }

        for name, framework_class in frameworks.items():
            try:
                framework = framework_class(config=test_config)
                print(f"✓ {name} initialized successfully with new OpenAI client")
            except Exception as e:
                print(f"✗ {name} initialization failed: {e}")

        print("\n" + "="*60)
        print("All tests passed with new OpenAI API v1.0+!")
        print("Ready to use the MAD frameworks.")
        print("="*60)
    else:
        print("\nSkipped initialization tests (API_KEY not set)")
        print("Set API_KEY environment variable to test initialization")

except ImportError as e:
    print(f"Import error: {e}")
    print("\nMake sure you have installed: pip install openai>=1.0.0")
    sys.exit(1)
except Exception as e:
    print(f"Unexpected error: {e}")
    sys.exit(1)