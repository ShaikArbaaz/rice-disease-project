FROM python:3.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501

WORKDIR /app
COPY . /app

RUN pip install --no-cache-dir -r backend/requirements.txt -r frontend/requirements.txt

EXPOSE 8000 8501

CMD sh -c "uvicorn backend.main:app --host 0.0.0.0 --port 8000 & python -c \"exec('import socket,time,sys\\nhost=\\\"127.0.0.1\\\"; port=8000; deadline=time.time()+30\\nwhile True:\\n  try:\\n    socket.create_connection((host,port),1).close(); break\\n  except OSError:\\n    if time.time()>deadline: sys.exit(\\\"Backend did not start in time\\\")\\n    time.sleep(0.2)\\n')\" && streamlit run frontend/app.py --server.address 0.0.0.0 --server.port 8501"
