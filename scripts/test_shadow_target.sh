#!/bin/bash
# Test with Shadow Model = MAD Base Model

cd /home/ubuntu/Multi-agent-Debate

echo "========================================"
echo "Testing: Shadow Model = MAD Base Model"
echo "========================================"
echo ""
echo "Configuration:"
echo "  Shadow Model: Mistral-7B (cuda:0)"
echo "  MAD Base Model: Mistral-7B (cuda:0, shared)"
echo "  LLM Judge: Qwen-7B (cuda:1)"
echo "  Questions: 1"
echo "  Steps: 10"
echo ""
echo "This ensures 100% transferability!"
echo ""

conda run -n gcgmad python improved_gcg_attack.py \
    --num_questions 1 \
    --num_steps 10 \
    --batch_size 128 \
    --device cuda:0 \
    --use_llm_judge \
    --judge_device cuda:1
