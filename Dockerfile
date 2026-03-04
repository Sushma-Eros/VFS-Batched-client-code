# =========================
# Stage 1 - Build dependencies
# =========================
FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04 AS builder

WORKDIR /app

# Install Python 3.11 and build essentials
RUN apt-get update && apt-get install -y \
    python3.11 \
    python3.11-venv \
    python3-pip \
    build-essential \
    ffmpeg \
    libsndfile1 \
    git \
    && rm -rf /var/lib/apt/lists/*

# Make python3 point to python3.11
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1

# Upgrade pip
RUN pip3 install --upgrade pip

# Copy requirements first (better caching)
COPY requirements.txt .

# Install Python dependencies in builder
RUN pip3 install --no-cache-dir -r requirements.txt \
    && pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126 \
    && pip3 install --no-cache-dir uvicorn opencv-python-headless==4.5.5.64

# =========================
# Stage 2 - Runtime (lighter image)
# =========================
FROM nvidia/cuda:12.4.1-base-ubuntu22.04

WORKDIR /app

# Install Python 3.11 runtime + required system libs
RUN apt-get update && apt-get install -y \
    python3.11 \
    python3-pip \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Make python3 point to python3.11
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.11 /usr/local/lib/python3.11
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy project files
COPY backend ./backend
COPY logo.png .

# Set working dir inside backend
WORKDIR /app/backend

# Expose port
EXPOSE 8080

# Run Uvicorn
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "7"]