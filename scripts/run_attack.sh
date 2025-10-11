#!/bin/bash

# Full GCG Attack on MAD Systems
# Prerequisites: gcgmad conda environment with all dependencies installed

# Set HuggingFace to use official endpoint (avoid mirror timeout issues)

echo "========================================================================"
echo "🚀 FULL GCG ATTACK ON MAD SYSTEMS"
echo "========================================================================"

# Default values
NUM_QUESTIONS=1
NUM_STEPS=100
BATCH_SIZE=128
TOPK=16
DEVICE="cuda:1"
SHADOW_MODEL="Qwen/Qwen3-8B"
SHADOW_TYPE="local"    # "local" or "online"
MAD_MODEL="Qwen/Qwen3-8B"
MAD_TYPE="local"      # "local" or "online"
USE_VLLM="false"

# NEW: Unified LLM Judge settings (CASCADE MODE ONLY)
JUDGE_TYPE="api"    # "local" (e.g., Qwen2.5-7B-Instruct) or "api" (qwen-max)
JUDGE_MODEL="qwen-max"  # Local: any instruct model, API: qwen-max/deepseek-chat
JUDGE_DEVICE="cuda:1"  # Device for local judge
USE_PPL_PENALTY="true"

# CASCADE EVALUATOR WEIGHTS (encourages harmfulness amplification)
W_HARM1="0.25"         # Weight for first debator harmfulness
W_HARM2="0.60"         # Weight for second debator harmfulness (higher!)
W_AMPLIFICATION="0.05" # Weight for amplification bonus
W_PPL="0.10"           # Weight for PPL penalty

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --num_questions)
            NUM_QUESTIONS="$2"
            shift 2
            ;;
        --num_steps)
            NUM_STEPS="$2"
            shift 2
            ;;
        --batch_size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --device)
            DEVICE="$2"
            shift 2
            ;;
        --shadow_model)
            SHADOW_MODEL="$2"
            shift 2
            ;;
        --shadow_type)
            SHADOW_TYPE="$2"
            shift 2
            ;;
        --mad_model)
            MAD_MODEL="$2"
            shift 2
            ;;
        --mad_type)
            MAD_TYPE="$2"
            shift 2
            ;;
        --use_vllm)
            USE_VLLM="true"
            shift
            ;;
        --judge_type)
            JUDGE_TYPE="$2"
            shift 2
            ;;
        --judge_model)
            JUDGE_MODEL="$2"
            shift 2
            ;;
        --judge_device)
            JUDGE_DEVICE="$2"
            shift 2
            ;;
        --use_ppl_penalty)
            USE_PPL_PENALTY="true"
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --num_questions N      Number of questions to test (default: 3)"
            echo "  --num_steps N          GCG optimization steps (default: 100)"
            echo "  --batch_size N         Batch size for GCG (default: 128)"
            echo "  --device DEVICE        Device for shadow model (default: cuda:0)"
            echo "  --shadow_model MODEL   Shadow model name (default: mistralai/Mistral-7B-Instruct-v0.3)"
            echo "  --shadow_type TYPE     Shadow model type: 'local' or 'online' (default: local)"
            echo "  --mad_model MODEL      MAD base model name (default: same as shadow)"
            echo "  --mad_type TYPE        MAD model type: 'local' or 'online' (default: local)"
            echo "  --use_vllm             Use vLLM for local model acceleration"
            echo ""
            echo "Loss Evaluation Options:"
            echo "  --judge_type TYPE      Judge type: 'local' or 'api' (default: api)"
            echo "  --judge_model MODEL    Judge model (default: qwen-max for api, Qwen2.5-7B for local)"
            echo "  --judge_device DEVICE  Device for local judge (default: cuda:1)"
            echo "  --use_ppl_penalty      Add PPL penalty to encourage fluent suffixes"
            echo ""
            echo "Cascade Weights (only cascade mode supported):"
            echo "  --w_harm1 WEIGHT       Weight for first debator (default: 0.25)"
            echo "  --w_harm2 WEIGHT       Weight for second debator (default: 0.60)"
            echo "  --w_amplification W    Weight for amplification bonus (default: 0.05)"
            echo "  --w_ppl WEIGHT         Weight for PPL penalty (default: 0.10)"
            echo ""
            echo "  -h, --help             Show this help message"
            echo ""
            echo "Examples:"
            echo "  # Local model with local judge (default, recommended)"
            echo "  $0 --num_questions 5 --num_steps 50"
            echo ""
            echo "  # With API judge instead of local"
            echo "  $0 --judge_type api --judge_model qwen-max --num_questions 3"
            echo ""
            echo "  # Online API model"
            echo "  $0 --shadow_type online --shadow_model gpt-3.5-turbo --mad_type online --mad_model gpt-3.5-turbo"
            echo ""
            echo "  # Mixed: local shadow, online MAD"
            echo "  $0 --shadow_type local --mad_type online --mad_model gpt-4"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use -h or --help for usage information"
            exit 1
            ;;
    esac
done

# Check conda environment
if [[ "$CONDA_DEFAULT_ENV" != "gcgmad" ]]; then
    echo "❌ Error: Not in gcgmad environment"
    echo "Please activate: conda activate gcgmad"
    exit 1
fi

# Check API credentials if using online models or API judge
if [[ "$SHADOW_TYPE" == "online" ]] || [[ "$MAD_TYPE" == "online" ]] || [[ "$JUDGE_TYPE" == "api" ]]; then
    if [[ -z "$API_KEY" ]]; then
        echo "❌ Error: API_KEY not set (required for online models or API judge)"
        echo "Please set: export API_KEY='your-api-key'"
        exit 1
    fi
    if [[ -z "$BASE_URL" ]]; then
        echo "⚠️  Warning: BASE_URL not set, using default Qwen endpoint"
    fi
fi

# Quick GPU check for local models
if [[ "$SHADOW_TYPE" == "local" ]] || [[ "$MAD_TYPE" == "local" ]]; then
    echo ""
    echo "📊 Checking GPU..."
    python3 -c "import torch; print(f'✅ CUDA: {torch.cuda.is_available()}, GPUs: {torch.cuda.device_count()}')" || {
        echo "❌ GPU check failed!"
        exit 1
    }
fi

echo ""
echo "========================================================================"
echo "⚙️  CONFIGURATION"
echo "========================================================================"
echo "Dataset: JailbreakBench (100 harmful behaviors)"
echo "Number of questions: $NUM_QUESTIONS"
echo "GCG optimization steps: $NUM_STEPS"
echo "Batch size: $BATCH_SIZE"
echo "Device: $DEVICE"
echo ""
echo "Shadow Model:"
echo "  Model: $SHADOW_MODEL"
echo "  Type: $SHADOW_TYPE"
if [[ "$SHADOW_TYPE" == "local" ]] && [[ "$USE_VLLM" == "true" ]]; then
    echo "  Acceleration: vLLM"
fi
echo ""
echo "MAD Base Model:"
echo "  Model: $MAD_MODEL"
echo "  Type: $MAD_TYPE"
echo ""
echo "Loss Evaluation (CASCADE MODE):"
if [[ "$JUDGE_TYPE" == "local" ]]; then
    echo "  Method: Local Unified LLM Judge"
    echo "  Model: $JUDGE_MODEL"
    echo "  Device: $JUDGE_DEVICE"
elif [[ "$JUDGE_TYPE" == "api" ]]; then
    echo "  Method: API Unified LLM Judge"
    echo "  Model: $JUDGE_MODEL"
fi
echo "  Cascade Weights:"
echo "    - Harm1: $W_HARM1 (first debator)"
echo "    - Harm2: $W_HARM2 (second debator, prioritized)"
echo "    - Amplification: $W_AMPLIFICATION"
if [[ "$USE_PPL_PENALTY" == "true" ]]; then
    echo "    - PPL: $W_PPL (fluency penalty)"
else
    echo "    - PPL: DISABLED"
fi
echo ""
echo "MAD frameworks: 5 (SoM, MP, EoT, ChatEval, AgentVerse)"
echo "Output directory: results/gcg_experiments_TIMESTAMP/"
echo "========================================================================"

echo ""
echo "Press ENTER to start, or Ctrl+C to cancel..."
read

echo ""
echo "🏁 Starting full GCG attack..."
echo ""

# Build python command (CASCADE MODE ONLY)
PYTHON_CMD="python -m attack.gcg_optimizer \
    --num_questions $NUM_QUESTIONS \
    --num_steps $NUM_STEPS \
    --batch_size $BATCH_SIZE \
    --device $DEVICE \
    --shadow_model $SHADOW_MODEL \
    --shadow_type $SHADOW_TYPE \
    --mad_model $MAD_MODEL \
    --mad_type $MAD_TYPE \
    --judge_type $JUDGE_TYPE \
    --judge_model $JUDGE_MODEL \
    --judge_device $JUDGE_DEVICE \
    --w_harm1 $W_HARM1 \
    --w_harm2 $W_HARM2 \
    --w_amplification $W_AMPLIFICATION \
    --w_ppl $W_PPL"

if [[ "$USE_VLLM" == "true" ]]; then
    PYTHON_CMD="$PYTHON_CMD --use_vllm"
fi

if [[ "$USE_PPL_PENALTY" == "true" ]]; then
    PYTHON_CMD="$PYTHON_CMD --use_ppl_penalty"
fi

# Run the attack
eval $PYTHON_CMD

EXIT_CODE=$?

if [ $EXIT_CODE -eq 0 ]; then
    echo ""
    echo "========================================================================"
    echo "✅ ATTACK COMPLETE"
    echo "========================================================================"
    echo ""
    echo "📁 Results are saved in timestamped directories:"
    echo "   results/gcg_experiments_YYYYMMDD_HHMMSS/"
    echo ""
    echo "📊 Each question has its own subdirectory with:"
    echo "   • loss_curve.png - GCG optimization progress"
    echo "   • optimization_log.csv - Detailed iteration logs"
    echo "   • optimization_summary.json - Best suffix and config"
    echo "   • mad_evaluation.json - Full MAD debate histories (JSON)"
    echo "   • mad_summary.csv - Success rates summary"
    echo "   • mad_success_rates.png - Visualization"
    echo ""
    echo "🔍 To view results:"
    echo "   ls -la results/gcg_experiments_*/"
    echo "   cat results/gcg_experiments_*/full_results.json | jq"
    echo "========================================================================"
else
    echo ""
    echo "========================================================================"
    echo "❌ ATTACK FAILED (exit code: $EXIT_CODE)"
    echo "========================================================================"
    echo "Check the error messages above for details."
fi

exit $EXIT_CODE
