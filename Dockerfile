FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 只拷代码，不拷 .env。密钥在 docker run 时用 -e 传进去，
# 一旦打进镜像，推到任何仓库都等于公开了。
COPY duanju/ ./duanju/
COPY server.py .

EXPOSE 8000

# 注意：uvicorn 本身不限制单请求时长，60 秒超时通常来自前面的 Nginx/网关，
# 部署时要把那边的 proxy_read_timeout 调到 180s 以上。
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
