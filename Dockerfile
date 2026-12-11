FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime
WORKDIR /opt/nscogmem
COPY third_party ./third_party
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY *.py ./
CMD ["python", "run.py", "--help"]
