"""Phần riêng còn lại của image-only. seed_all, seed_worker, write_json, save_checkpoint nay ở src/a3/engine.py."""
from src.a3.engine import classification_metrics, confusion_matrix


def metrics(y,p,n):
    # Chỉ lấy accuracy và macro_f1 để cột của history.csv giữ nguyên; ra đúng từng bit như sklearn.
    m=classification_metrics(confusion_matrix(y,p,n))
    return {'accuracy':m['accuracy'], 'macro_f1':m['macro_f1']}
