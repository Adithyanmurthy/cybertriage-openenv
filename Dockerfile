FROM python:3.11-slim

LABEL maintainer="Framework Flux (Adithya N Murthy & Elwin Gonsalves)"
LABEL description="CyberTriage AI — OpenEnv Environment for Cyber Fraud Complaint Triage"

# Create non-root user
RUN useradd --create-home --shell /bin/bash appuser

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY cybertriage_env.py .
COPY inference.py .
COPY openenv.yaml .
COPY README.md .
COPY configs/ ./configs/
COPY data/ ./data/

RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 7860

ENV PORT=7860
ENV ENABLE_WEB_INTERFACE=false

CMD ["python", "cybertriage_env.py"]
