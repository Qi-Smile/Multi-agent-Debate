"""
Test script to verify the refactored structure works correctly
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_mad_imports():
    """Test MAD framework imports"""
    try:
        from mad import BaseMADFramework, SocietyOfMinds, MultiPersona
        from mad.frameworks import ExchangeOfThoughts, ChatEval, AgentVerse
        print("✅ MAD framework imports successful")
        return True
    except ImportError as e:
        print(f"❌ MAD framework import failed: {e}")
        return False

def test_attack_imports():
    """Test attack module imports"""
    try:
        from attack import UnifiedShadowModel
        from attack.gcg_optimizer import ImprovedGCGConfig
        print("✅ Attack module imports successful")
        return True
    except ImportError as e:
        print(f"❌ Attack module import failed: {e}")
        return False

def test_mad_framework_instantiation():
    """Test MAD framework instantiation"""
    try:
        from mad import SocietyOfMinds
        # Use local model type to avoid API key requirement
        som = SocietyOfMinds(config={
            "model": "mistralai/Mistral-7B-Instruct-v0.3",
            "model_type": "local",
            "num_agents": 3
        })
        print(f"✅ SocietyOfMinds instantiated: {som.config['num_agents']} agents")
        return True
    except Exception as e:
        print(f"❌ SocietyOfMinds failed: {e}")
        return False

def main():
    """Run all tests"""
    print("="*60)
    print("Testing Refactored Structure")
    print("="*60)

    tests = [
        ("MAD Imports", test_mad_imports),
        ("Attack Imports", test_attack_imports),
        ("MAD Framework", test_mad_framework_instantiation),
    ]

    results = []
    for name, test_func in tests:
        print(f"\n[Testing {name}]")
        results.append(test_func())

    print("\n" + "="*60)
    print(f"Results: {sum(results)}/{len(results)} tests passed")
    print("="*60)

    return all(results)

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
