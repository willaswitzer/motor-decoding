# FALCON M2 arms (a)-(d) (specs falcon-m2-v2 packaging, v3 arm (d)). Build from the context made by
# falcon/build_context.sh, for linux/amd64:
#   docker buildx build --platform linux/amd64 --load --build-arg ARM=<a|b|c|d> -t falcon-m2-<arm>:<commit> <context>
# numpy 1.26.4 (EvalAI's scorer unpickles predictions with numpy 1.x); slim CPU base; models only as exports.
FROM python:3.12.1-slim
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt /opt/requirements.txt
RUN pip install --no-cache-dir -r /opt/requirements.txt && python -c "import numpy; assert numpy.__version__ == '1.26.4', numpy.__version__"
COPY falcon_pkg /opt/falcon
RUN pip install --no-cache-dir --no-deps /opt/falcon
WORKDIR /workspace
COPY decoders decoders
COPY experiments experiments
COPY falcon falcon
ARG ARM
COPY exports exports
ENV ARM=${ARM}
ENV PREDICTION_PATH="/submission/submission.csv"
ENV PREDICTION_PATH_LOCAL="/tmp/submission.pkl"
ENV GT_PATH="/tmp/ground_truth.pkl"
ENV EVALUATION_LOC=remote
ENV PHASE="auto"                  # one image for both phases: run_m2.py reads the phase from the mounted data
ENV EVAL_DATA_PATH="/dataset/evaluation_data"
ENV PYTHONUNBUFFERED=1
CMD ["/bin/bash", "-c", "python falcon/run_m2.py --arm $ARM --exports exports --evaluation $EVALUATION_LOC --phase $PHASE"]
