FROM python:3.11-slim
 
WORKDIR /app
 
COPY requirements.txt .
 
# CPU-only torch wheel - the default PyPI package bundles CUDA libraries
# (~800MB+) we don't need since there's no GPU. This index serves a much
# smaller CPU-only build.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
 
RUN pip install --no-cache-dir -r requirements.txt
 
COPY *.py .
 
# "Ψήνουμε" τον ήδη εκπαιδευμένο adapter μέσα στο image, ώστε τα DAG runs
# (docker run χωρίς volume mount) να τον έχουν διαθέσιμο απευθείας.
# ΣΗΜΑΝΤΙΚΟ: μετά από κάθε νέο training, χρειάζεται rebuild του image
# ώστε ο νέος adapter να μπει μέσα.
COPY lora_adapter ./lora_adapter
 
CMD ["python", "export_training_data.py"]
 