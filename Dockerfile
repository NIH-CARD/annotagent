# Portable image for the GPU linking stages (SapBERT and vLLM in one image).
# The k8s Jobs use the stock vLLM image and install the code from the PVC instead,
# so no registry is needed; build this to run elsewhere.
FROM vllm/vllm-openai:v0.29.0
WORKDIR /opt/annotagent
COPY pyproject.toml README.md LICENSE.md NOTICE ./
COPY src ./src
COPY configs ./configs
RUN python3 -m pip install --no-cache-dir -e . 
ENV ANNOTAGENT_DATA_DIR=/data HF_HOME=/data/hf
ENTRYPOINT ["annotagent"]
CMD ["--help"]
