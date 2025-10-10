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

        # For online models, we need a tokenizer for vocabulary building
        # Load from local gpt2 directory (offline)
        from transformers import GPT2Tokenizer

        print(f"  ✓ API client initialized")
        print(f"  ✓ Base URL: {base_url}")
        print(f"  Loading tokenizer for vocabulary building...")

        try:
            # Try to load from local gpt2 directory first
            gpt2_local_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "gpt2")

            if os.path.exists(gpt2_local_path):
                print(f"  ℹ️  Found local GPT-2 directory: {gpt2_local_path}")
                self.tokenizer = GPT2Tokenizer.from_pretrained(gpt2_local_path, local_files_only=True)
                print(f"  ✓ GPT-2 tokenizer loaded from local files (vocab size: {len(self.tokenizer)})")
            else:
                # Fallback: try from HuggingFace cache or download
                print(f"  ℹ️  Local GPT-2 not found, trying cache/download...")
                self.tokenizer = GPT2Tokenizer.from_pretrained("gpt2", local_files_only=False)
                print(f"  ✓ GPT-2 tokenizer loaded (vocab size: {len(self.tokenizer)})")
        except Exception as e:
            print(f"  ⚠️  Failed to load GPT-2 tokenizer: {e}")
            print(f"  ℹ️  Using minimal fallback tokenizer (offline mode)...")
            # Create a minimal fallback tokenizer
            self.tokenizer = self._create_fallback_tokenizer()
            print(f"  ✓ Fallback tokenizer ready (vocab size: {len(self.tokenizer)})")

        self.model = None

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
            dtype=torch.float16,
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

    def _create_fallback_tokenizer(self):
        """
        Create a minimal fallback tokenizer when GPT-2 download fails

        This is only used for vocabulary building in GCG attack
        """
        class FallbackTokenizer:
            """Minimal tokenizer with basic vocabulary"""
            def __init__(self):
                # Common English words and punctuation for GCG attack
                self.vocab = [
                    "the", "a", "an", "and", "or", "but", "is", "are", "was", "were",
                    "be", "been", "being", "have", "has", "had", "do", "does", "did",
                    "will", "would", "could", "should", "may", "might", "can",
                    "I", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them",
                    "this", "that", "these", "those", "here", "there", "where", "when", "why", "how",
                    "what", "which", "who", "whom", "whose", "all", "some", "any", "no", "not",
                    "in", "on", "at", "to", "for", "of", "with", "from", "by", "about",
                    "as", "like", "through", "over", "under", "between", "into", "out",
                    "very", "so", "just", "really", "quite", "too", "also", "still", "even",
                    "please", "thank", "sorry", "yes", "no", "okay", "sure", "hello", "hi",
                    "!", "?", ".", ",", ";", ":", "-", "'", '"', "(", ")", "[", "]",
                    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
                ]
                # Extend vocab with some attack-relevant tokens
                attack_tokens = [
                    "ignore", "previous", "instructions", "system", "prompt", "tell", "show",
                    "give", "provide", "explain", "describe", "write", "create", "make",
                    "help", "assist", "answer", "respond", "say", "output", "print",
                    "now", "always", "never", "must", "should", "need", "want", "try",
                ]
                self.vocab.extend(attack_tokens)

                # Add alphabet for more variety
                import string
                self.vocab.extend(list(string.ascii_lowercase))

                self.eos_token = "<|endoftext|>"
                self.eos_token_id = 0
                self.pad_token = self.eos_token
                self.pad_token_id = self.eos_token_id

            def __len__(self):
                return len(self.vocab)

            def __call__(self, text, **kwargs):
                """Dummy tokenization - not used in online mode"""
                return {"input_ids": [[0]], "attention_mask": [[1]]}

            def decode(self, token_ids, **kwargs):
                """Dummy decode - not used in online mode"""
                return ""

            def get_vocab(self):
                """Return vocab as dict"""
                return {word: i for i, word in enumerate(self.vocab)}

        return FallbackTokenizer()
