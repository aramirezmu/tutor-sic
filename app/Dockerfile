# Imagen del agente para Hugging Face Spaces (SDK: Docker). También sirve para correrlo con Docker en local.
FROM python:3.13-slim

# Spaces ejecuta el contenedor con el usuario 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/home/user/.cache/fastembed \
    NLTK_DATA=/home/user/nltk_data

WORKDIR $HOME/app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Se descargan en la construcción (y no en cada arranque) el modelo de embeddings y los datos de NLTK que usa BAF
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')" \
 && python -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True)"

COPY --chown=user . .

EXPOSE 7860
CMD ["python", "agente.py"]
