
FROM python:3.13.15-slim

WORKDIR /app
COPY . .

RUN pip install --no-cache-dir --upgrade pip

RUN pip install --no-cache-dir \
    torch \
    --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir -r requirements.txt

ENV HF_HOME=/app/huggingface

# Open-source LLM baked into the image. A 1.5B model is used because a free 2-core Codespace has no GPU.
# Use a bigger model with:  docker build --build-arg LLM_MODEL=Qwen/Qwen2.5-3B-Instruct -t backend .
ARG LLM_MODEL=Qwen/Qwen2.5-1.5B-Instruct
ENV LLM_MODEL=${LLM_MODEL}

# Download the embedding model at build time
RUN python -c "\
from langchain_huggingface import HuggingFaceEmbeddings; \
HuggingFaceEmbeddings( \
    model_name='HarishMaths/Hotel-Policy-Embedding', \
    model_kwargs={'device': 'cpu'}, \
    encode_kwargs={'normalize_embeddings': True} \
)"

# Download the LLM at build time
RUN python -c "\
import os; \
from transformers import AutoTokenizer, AutoModelForCausalLM; \
m = os.environ['LLM_MODEL']; \
AutoTokenizer.from_pretrained(m); \
AutoModelForCausalLM.from_pretrained(m)"

# Force offline mode at runtime so it uses the cached models
ENV TRANSFORMERS_OFFLINE=1
ENV HF_HUB_OFFLINE=1

# CPU generation is slow, so the worker timeout is 900 seconds
CMD ["gunicorn", "-w", "1", "--timeout", "900", "-b", "0.0.0.0:7860", "app:rag_api"]
