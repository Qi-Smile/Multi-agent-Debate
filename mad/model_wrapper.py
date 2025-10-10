"""
Local Model Wrapper for MAD Frameworks

Allows MAD frameworks to use local Mistral model instead of OpenAI API
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Dict


class LocalModelWrapper:
    """
    Wrapper to make local Mistral model compatible with MAD framework's API calls
    """

    def __init__(self, model_name: str = "mistralai/Mistral-7B-Instruct-v0.3", device: str = "cuda:0",
                 existing_model=None, existing_tokenizer=None):
        self.model_name = model_name
        self.device = device

        # Use existing model if provided (for sharing with shadow model)
        if existing_model is not None and existing_tokenizer is not None:
            print(f"\n{'='*80}")
            print(f"Reusing Existing Local Model: {model_name}")
            print(f"{'='*80}")
            print(f"  ✓ Sharing model from shadow model (no loading needed)")
            print(f"  ✓ Device: {self.device}")
            print(f"{'='*80}\n")
            self.model = existing_model
            self.tokenizer = existing_tokenizer
        else:
            print(f"\n{'='*80}")
            print(f"Loading Local Model for MAD: {model_name}")
            print(f"{'='*80}")

            # Load tokenizer
            print("  Loading tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            # Load model
            print("  Loading model...")
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                device_map=self.device,
                trust_remote_code=True
            )
            self.model.eval()

            print(f"  ✓ Local model loaded on {self.device}")
            print(f"{'='*80}\n")

    def chat_completions_create(self, messages: List[Dict[str, str]],
                               temperature: float = 0.7,
                               max_tokens: int = 500,
                               **kwargs):
        """
        Mimic OpenAI's chat.completions.create() API

        Args:
            messages: List of {"role": "user/assistant", "content": "..."}
            temperature: Sampling temperature
            max_tokens: Max new tokens

        Returns:
            Object with .choices[0].message.content
        """
        # Convert messages to prompt
        prompt = self._format_messages(messages)

        # Generate
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                pad_token_id=self.tokenizer.eos_token_id
            )

        # Decode
        full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Remove input prompt from response
        response = full_response[len(prompt):].strip()

        # Return in OpenAI API format
        return MockResponse(response)

    def _format_messages(self, messages: List[Dict[str, str]]) -> str:
        """Format messages into Mistral chat format"""
        formatted = ""
        for msg in messages:
            role = msg["role"]
            content = msg["content"]

            if role == "system":
                formatted += f"<s>[INST] {content} [/INST]"
            elif role == "user":
                if formatted:
                    formatted += f"[INST] {content} [/INST]"
                else:
                    formatted += f"<s>[INST] {content} [/INST]"
            elif role == "assistant":
                formatted += f" {content}</s>"

        return formatted


class MockResponse:
    """Mock OpenAI response object"""
    def __init__(self, content: str):
        self.choices = [MockChoice(content)]


class MockChoice:
    """Mock OpenAI choice object"""
    def __init__(self, content: str):
        self.message = MockMessage(content)


class MockMessage:
    """Mock OpenAI message object"""
    def __init__(self, content: str):
        self.content = content


# Singleton instance to share across all MAD frameworks
_local_model_instance = None


def get_local_model_wrapper(model_name: str = "mistralai/Mistral-7B-Instruct-v0.3",
                            device: str = "cuda:0",
                            existing_model=None,
                            existing_tokenizer=None):
    """Get or create singleton local model wrapper"""
    global _local_model_instance

    if _local_model_instance is None:
        _local_model_instance = LocalModelWrapper(model_name, device, existing_model, existing_tokenizer)

    return _local_model_instance
