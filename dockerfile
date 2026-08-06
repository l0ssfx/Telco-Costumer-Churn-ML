#let's use lightweight base image
FROM python:3.11-slim

#Set working inside container
WORKDIR /app

COPY requirements.txt .

RUN pip install --upgrade pip \
    && pip install -r requirements.txt \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Let's copy the prjoect into image 
COPY . .

#Explicity copy of the model
#Needs to match INFERENCE.PY path
COPY src/serving/model /app/src/serving/model

#Copy MlFlow run
COPY src/serving/model/d80b3f5dd5e844148a0daf0348cf4188/artifacts/model /app/model
COPY src/serving/model/d80b3f5dd5e844148a0daf0348cf4188/artifacts/feature_columns.txt /app/model/feature_columns.txt
COPY src/serving/model/d80b3f5dd5e844148a0daf0348cf4188/artifacts/preprocessing.pkl /app/model/preprocessing.pkl

# Force real-time Python logging and include src in PYTHONPATH
ENV PYTHONUNBUFFERED=1 \ 
    PYTHONPATH=/app/src


# FastAPI port
EXPOSE 8000

# For running the API when container starts
CMD ["python", "-m", "uvicorn", "src.app.main:app", "--host", "0.0.0.0", "--port", "8000"]


