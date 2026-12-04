# StockWise AI dashboard image (Level 4).
# Build from the project root:  docker build -f deploy/Dockerfile -t stockwise-dashboard .
# Run:                          docker run -d -p 8501:8501 stockwise-dashboard
FROM python:3.12-slim

WORKDIR /app

# 1. Debian security fixes released after the base image was built
#    (the ECR scan of image 77d957f found HIGH findings in openssl 3.5.9; Debian has 3.5.10)
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get upgrade -y \
 && rm -rf /var/lib/apt/lists/*

# 2. Libraries (this layer is cached when only the code changes)
COPY deploy/requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

# 3. The dashboard code and its result files (dashboard.py reads ROOT / "reports")
COPY app/ app/
COPY deploy/data/ reports/

EXPOSE 8501

# Docker checks every 30 s that the app answers (docker ps shows "healthy" or "unhealthy").
# Health check by Adham.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)"

# websocketPingInterval=20: Streamlit pings the browser every 20 s (default 30 s), so the
# live connection is never silent long enough for CloudFront (30 s) or the ALB (60 s) to cut it.
CMD ["streamlit", "run", "app/dashboard.py", \
     "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.headless=true", "--browser.gatherUsageStats=false", \
     "--server.websocketPingInterval=20"]
