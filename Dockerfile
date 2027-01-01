FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg git unzip libsndfile1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cpu
RUN git clone --depth 1 https://github.com/IAHispano/Applio.git /app/Applio
WORKDIR /app/Applio
RUN sed -i '/^torch/d; /^torchaudio/d; /^torchvision/d; /^--extra-index-url/d' requirements.txt && \
    pip install --no-cache-dir -r requirements.txt fastapi uvicorn python-multipart gdown
RUN python core.py prerequisites --models
RUN mkdir -p logs/SardarYadav && \
    gdown 1rTmf-hN6dGUAC1W7VzZ6Gb5QtsXohlQR -O /tmp/model.zip && \
    unzip -o /tmp/model.zip -d logs/SardarYadav/ && rm /tmp/model.zip
COPY server.py /app/Applio/server.py
EXPOSE 8000
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
