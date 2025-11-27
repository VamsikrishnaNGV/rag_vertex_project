FROM python:3.11-slim

# system deps for pdfplumber
RUN apt-get update && apt-get install -y \
    build-essential \
    libpoppler-cpp-dev \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# download nltk punkt on build to avoid first-run download
RUN python -c "import nltk; nltk.download('punkt')"

ENV PORT 8080
EXPOSE 8080

# start with gunicorn for Cloud Run
CMD exec gunicorn -b :$PORT app:app --timeout 120 --workers 1
