FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PRISM_REPORTS_DIR=/app/reports
ENV TERM=xterm-256color
ENV COLORTERM=truecolor

VOLUME ["/app/reports"]

ENTRYPOINT ["python" , "app.py"]
