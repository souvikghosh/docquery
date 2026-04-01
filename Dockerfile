FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml .
RUN pip install --no-cache-dir -e .

COPY . .

EXPOSE 8000

# Run FastAPI server
CMD ["uvicorn", "docquery.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
