# 单阶段构建：依赖少，不需要多阶段（镜像约 300MB）
FROM python:3.12-slim

# 1) 环境变量：不写 .pyc、日志不缓冲（docker logs 能实时看到）
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# 2) 先装依赖再拷代码：改代码时不会重新装依赖，构建更快
COPY pyproject.toml README.md ./
COPY app ./app
RUN pip install --no-cache-dir .

# 3) 非 root 运行：容器逃逸时降低影响面
RUN useradd -m -u 10001 appuser && chown -R appuser:appuser /app
USER appuser

# 4) 索引目录做成数据卷，重建容器不用重新向量化
VOLUME ["/app/.index"]
EXPOSE 8000

# 5) 健康检查：K8s / compose 都靠这个判断实例是否可用
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"

# 6) --factory：由 uvicorn 调 create_app()，索引在 lifespan 里构建
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
