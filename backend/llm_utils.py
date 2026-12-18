
"""Small helper to run free open-source chat LLMs (Hugging Face transformers) with an invoke() interface."""
import gc
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Models are loaded once and cached, because loading a multi-GB model for every request would be far too slow
_CACHE = {}


def load_llm(model_name, load_in_4bit=False):
    """Download (first time) and load a causal LM. Uses the GPU in fp16 if available, else the CPU in bfloat16."""
    key = (model_name, bool(load_in_4bit) and torch.cuda.is_available())
    if key in _CACHE:
        return _CACHE[key]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    kwargs = {}
    if torch.cuda.is_available():
        kwargs["device_map"] = "auto"
        if key[1]:
            # 4-bit quantisation keeps a 7B model inside the free T4 memory
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
            )
        else:
            kwargs["dtype"] = torch.float16
    else:
        kwargs["dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model.eval()
    _CACHE[key] = (model, tokenizer)
    return _CACHE[key]


def free_models():
    """Release all cached models (used to free GPU memory before starting the backend inside Colab)."""
    _CACHE.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class LLMResponse:
    """Holds the generated text in .content, like a LangChain response."""
    def __init__(self, content):
        self.content = content


class LocalLLM:
    """Chat LLM wrapper. temperature=0 means greedy decoding (fully repeatable answers)."""
    def __init__(self, model_name, temperature=0.0, top_p=1.0, max_tokens=512, load_in_4bit=False):
        self.model_name = model_name
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.load_in_4bit = load_in_4bit

    def invoke(self, prompt):
        model, tokenizer = load_llm(self.model_name, self.load_in_4bit)
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(model.device)

        gen_args = {"max_new_tokens": int(self.max_tokens), "pad_token_id": tokenizer.eos_token_id}
        if self.temperature and self.temperature > 0:
            gen_args.update(do_sample=True, temperature=float(self.temperature), top_p=float(self.top_p))
        else:
            gen_args.update(do_sample=False, temperature=None, top_p=None, top_k=None)

        with torch.no_grad():
            output = model.generate(**inputs, **gen_args)
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        return LLMResponse(tokenizer.decode(new_tokens, skip_special_tokens=True).strip())
