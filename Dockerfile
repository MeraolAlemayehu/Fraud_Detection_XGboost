FROM python:3.12-slim
RUN apt-get update && apt-get install -y libgomp1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python -m fraud.train --trials 30
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
