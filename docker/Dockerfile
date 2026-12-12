# CPU image for training and evaluation (headless rendering through EGL).
#   docker build -f docker/Dockerfile -t arm-push .
#   docker run --rm -v "$PWD/results:/arm-push/results" arm-push                       # benchmark
#   docker run --rm -v "$PWD/checkpoints:/arm-push/checkpoints" arm-push python -m rl.train_ppo
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 MPLBACKEND=Agg MUJOCO_GL=egl
RUN apt-get update && apt-get install -y --no-install-recommends libegl1 libgl1 libglvnd0 fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /arm-push

RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml requirements.txt README.md ./
COPY assets ./assets
COPY env ./env
COPY expert ./expert
COPY models ./models
COPY bc ./bc
COPY rl ./rl
COPY eval ./eval
RUN pip install -e ".[dev]"

COPY tests ./tests
COPY checkpoints ./checkpoints

CMD ["python", "-m", "eval.benchmark"]
