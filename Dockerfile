FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python src/generate_data.py && python src/load_db.py && python src/train_model.py
EXPOSE 8501 8000
# Dashboard:  docker run -p 8501:8501 <image>
# API:        docker run -p 8000:8000 <image> uvicorn api.main:app --host 0.0.0.0 --port 8000
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
