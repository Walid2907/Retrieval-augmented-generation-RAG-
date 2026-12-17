from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List


class LLMModel:
    def __init__(self, model_name: str = "Qwen/Qwen3-0.6B") -> None:
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

    def _build_prompt(self, query: str, chunks: List[str]) -> str:
        context = "\n---\n".join([chunk for chunk in chunks])
        return (f"""
            CONTEXT:
            {context}

            QUESTION: {query}
            ANSWER:
        """)

    def generate(self, query: str,
                 chunks: List[str], max_tokens: int = 256) -> str:
        prompt = self._build_prompt(query, chunks)
        messages = [
            {
            "role": "system",
            "content": "You are an expert programming assistant.\n"
            "Answer the user's question directly using ONLY the provided data answer in a few lines and do not describe the giving code, or data just answer the user query\n"
            "context. Do not use outside knowledge,"
            },
            {
                "role": "user",
                "content": prompt
            }
        ]

        prompt_enhanced = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )

        inputs = self.tokenizer(
            prompt_enhanced, return_tensors="pt"
        )

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            use_cache=True,
            pad_token_id=self.tokenizer.eos_token_id,
            do_sample=False
        )

        tokens = outputs[0][inputs.input_ids.shape[-1]:]

        return str(self.tokenizer.decode(tokens, skip_special_tokens=True))
