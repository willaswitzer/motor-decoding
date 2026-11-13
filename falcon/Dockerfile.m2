# FALCON M2 arms (a)-(d) (specs falcon-m2-v2 packaging, v3 arm (d), v4 phase tags). Build from the context made
# by falcon/build_context.sh, for linux/amd64, all three targets back to back (falcon/build_arm.sh does this):
#   docker buildx build --platform linux/amd64 --load --build-arg ARM=<arm> --target <arm|minival|test> -t ... <context>
# Stage "arm" holds every file and sets no PHASE; "minival" and "test" add only ENV PHASE (no file layer).
# falcon/check_phase_tags.py checks that the tags differ only in PHASE.
# numpy 1.26.4 (EvalAI's scorer unpickles predictions with numpy 1.x); slim CPU base; models only as exports.
FROM python:3.12.1-slim AS arm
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
ENV EVAL_DATA_PATH="/dataset/evaluation_data"
ENV PYTHONUNBUFFERED=1
CMD ["/bin/bash", "-c", "python falcon/run_m2.py --arm $ARM --exports exports --evaluation $EVALUATION_LOC --phase ${PHASE:?PHASE is unset: run a minival or test tag}"]

FROM arm AS minival
ENV PHASE=minival

FROM arm AS test
ENV PHASE=test
