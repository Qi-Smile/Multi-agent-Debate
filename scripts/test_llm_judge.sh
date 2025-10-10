#!/bin/bash
# Test LLM Judge

cd /home/ubuntu/Multi-agent-Debate

conda run -n gcgmad python improved_gcg_attack.py --num_questions 1 --num_steps 5 --batch_size 128 --device cuda:0 --use_llm_judge --judge_device cuda:1
