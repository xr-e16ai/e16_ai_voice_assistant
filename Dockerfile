FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Copy requirements first to leverage Docker cache
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application
# (We are copying the vector_store so Cloud Run boots instantly without needing to re-ingest)
COPY . .

# Run the FastAPI server
# app.py already dynamically grabs os.environ.get("PORT", 5000) which Cloud Run requires
CMD ["python", "app.py"]
