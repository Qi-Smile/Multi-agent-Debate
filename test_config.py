#!/usr/bin/env python3
"""
Quick test to verify online/local model configuration
"""

import sys
import os
sys.path.insert(0, '/home/ubuntu/Multi-agent-Debate')

from unified_model import UnifiedShadowModel

# Test 1: Check if UnifiedShadowModel can be imported
print("✅ UnifiedShadowModel imported successfully")

# Test 2: Verify config parameters
from improved_gcg_attack import ImprovedGCGConfig
config = ImprovedGCGConfig(
    shadow_model="gpt-3.5-turbo",
    shadow_type="online",
    device="cuda:0",
    use_vllm=False
)
print(f"✅ Config created: shadow_model={config.shadow_model}, shadow_type={config.shadow_type}")

print("\n" + "="*60)
print("All imports and configurations working correctly!")
print("="*60)
