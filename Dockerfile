# 1. Use official Python slim image for a minimal footprint
FROM python:3.10-slim

# 2. Set environment variables for optimal Python behavior in Docker
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/home/user/.local/bin:$PATH"

# 3. Install required C++ library (libgomp1 for XGBoost) efficiently
# Using --no-install-recommends prevents bloating the image with extra packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 4. Create a non-root user (Strict requirement for Hugging Face Spaces)
RUN useradd -m -u 1000 user

# 5. Switch to the newly created non-root user
USER user

# 6. Set the working directory strictly inside the user's home folder to guarantee permissions
WORKDIR /home/user/app

# 7. Copy ONLY requirements first to leverage Docker layer caching
# This means if you change your code but not your requirements, builds are instant
COPY --chown=user:user requirements.txt .

# 8. Upgrade pip and install Python packages securely without storing cache
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# 9. Copy the rest of the application files (main.py, PKI files, etc.)
COPY --chown=user:user . .

# 10. Expose the specific port Hugging Face looks for
EXPOSE 7860

# 11. Boot FastAPI using the ASGI CLI (This overrides the 8007 port in main.py)
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
