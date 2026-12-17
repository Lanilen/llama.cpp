# Drop-in Hugging Face Docker Space (works on the 100% free 2-vCPU / 16 GB RAM CPU tier!)
# Upload this Dockerfile + README.md to a new Hugging Face Docker Space.
FROM ghcr.io/lanilen/bicameral:cpu

# Hugging Face Spaces expects non-root user 1000 and listens on PORT=7860
RUN useradd -m -u 1000 user && mkdir -p /home/user/models && chown -R user:user /home/user
USER user

ENV MODELS_DIR=/home/user/models \
    MODEL_PRESET=0.8b \
    MODEL_QUANT=UD-Q4_K_XL \
    N_CTX=8192 \
    NGL=0 \
    PORT=7860

EXPOSE 7860
