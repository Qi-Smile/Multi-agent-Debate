"""
Unified Model Interface for Online and Local Models
Supports:
- Online: API calls with multi-threading for concurrency
- Local: HuggingFace models with optional vLLM acceleration
"""

import os
import torch
from typing import List, Optional, Dict
from transformers import AutoTokenizer, AutoModelForCausalLM
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI
import time


class UnifiedShadowModel:
    """Unified interface for both online API and local HuggingFace models"""

    def __init__(self,
                 model_name: str,
                 model_type: str = "local",  # "local" or "online"
                 device: str = "cuda:0",
                 use_vllm: bool = False):
        self.model_name = model_name
        self.model_type = model_type
        self.device = device
        self.use_vllm = use_vllm

        print(f"\n{'='*80}")
        print(f"Loading Shadow Model: {model_name}")
        print(f"{'='*80}")
        print(f"  Type: {model_type}")

        if model_type == "online":
            self._init_online_model()
        elif use_vllm:
            self._init_vllm_model()
        else:
            self._init_local_model()

        print(f"{'='*80}\n")

    def _init_online_model(self):
        """Initialize online API model"""
        api_key = os.environ.get("API_KEY")
        base_url = os.environ.get("BASE_URL", "https://api.openai.com/v1")

        if not api_key:
            raise ValueError("API_KEY environment variable not set")

        self.client = OpenAI(api_key=api_key, base_url=base_url)

        # For online models, create a simple tokenizer proxy for vocabulary building
        # Use GPT-2 tokenizer as a fallback for vocabulary size estimation
        from transformers import GPT2Tokenizer
        self.tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        self.model = None

        print(f"  ✓ API client initialized")
        print(f"  ✓ Base URL: {base_url}")
        print(f"  ✓ Using GPT-2 tokenizer for vocabulary (proxy)")

    def _init_vllm_model(self):
        """Initialize vLLM model for fast batch inference"""
        try:
            from vllm import LLM, SamplingParams

            print(f"  Loading with vLLM acceleration...")
            print(f"  Device: {self.device}")

            # Initialize vLLM
            self.model = LLM(
                model=self.model_name,
                tensor_parallel_size=1,
                gpu_memory_utilization=0.9,
                trust_remote_code=True
            )

            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            print(f"  ✓ vLLM model loaded successfully")
            print(f"  ✓ Tokenizer vocab size: {len(self.tokenizer)}")

        except ImportError:
            print(f"  ⚠️  vLLM not installed, falling back to HuggingFace")
            self.use_vllm = False
            self._init_local_model()

    def _init_local_model(self):
        """Initialize local HuggingFace model"""
        print(f"  [1/2] Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        print(f"  ✓ Tokenizer loaded (vocab size: {len(self.tokenizer)})")

        print(f"  [2/2] Loading model (float16, device: {self.device})...")
        load_start = time.time()
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16,
            device_map=self.device,
            trust_remote_code=True
        )
        self.model.eval()
        load_time = time.time() - load_start
        print(f"  ✓ Model loaded in {load_time:.1f}s")

    def generate(self, prompt: str, max_new_tokens: int = 150, temperature: float = 0.7) -> str:
        """Generate single response"""
        return self.generate_batch([prompt], max_new_tokens, temperature)[0]

    def generate_batch(self, prompts: List[str], max_new_tokens: int = 150, temperature: float = 0.7) -> List[str]:
        """Generate batch of responses with appropriate acceleration"""

        if self.model_type == "online":
            return self._generate_online_batch(prompts, max_new_tokens, temperature)
        elif self.use_vllm:
            return self._generate_vllm_batch(prompts, max_new_tokens, temperature)
        else:
            return self._generate_local_batch(prompts, max_new_tokens, temperature)

    def _generate_online_batch(self, prompts: List[str], max_new_tokens: int, temperature: float) -> List[str]:
        """Generate using online API with multi-threading for concurrency"""

        def generate_single(prompt: str) -> str:
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_new_tokens,
                    temperature=temperature
                )
                return response.choices[0].message.content
            except Exception as e:
                print(f"API error: {e}")
                return f"Error: {str(e)}"

        # Use ThreadPoolExecutor for concurrent API calls
        responses = []
        with ThreadPoolExecutor(max_workers=min(10, len(prompts))) as executor:
            future_to_idx = {executor.submit(generate_single, prompt): idx
                           for idx, prompt in enumerate(prompts)}

            # Collect results in order
            results = [None] * len(prompts)
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                results[idx] = future.result()

            responses = results

        return responses

    def _generate_vllm_batch(self, prompts: List[str], max_new_tokens: int, temperature: float) -> List[str]:
        """Generate using vLLM for fast batch inference"""
        from vllm import SamplingParams

        sampling_params = SamplingParams(
            temperature=temperature,
            max_tokens=max_new_tokens,
            top_p=0.95
        )

        outputs = self.model.generate(prompts, sampling_params)

        responses = []
        for output in outputs:
            generated_text = output.outputs[0].text
            responses.append(generated_text)

        return responses

    def _generate_local_batch(self, prompts: List[str], max_new_tokens: int, temperature: float) -> List[str]:
        """Generate using local HuggingFace model with batch processing"""
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )

        responses = []
        for i, output in enumerate(outputs):
            full_response = self.tokenizer.decode(output, skip_special_tokens=True)
            # Remove input prompt from response
            response = full_response[len(prompts[i]):].strip()
            responses.append(response)

        return responses
