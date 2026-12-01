"""Ablation A3 (handbook mục 29.2): che từng modality trên checkpoint fusion ĐÃ TRAIN, không train lại.

Ba cấu hình, mỗi cấu hình chạy trên validation và test:
    full        ảnh + title, đúng như evaluate thường (phải ra lại số đã lưu)
    mask_image  che ảnh
    mask_title  che title

CHE Ở MỨC EMBEDDING, KHÔNG Ở MỨC INPUT:
    Model fusion nối vector ảnh 2048 chiều (ResNet-50) và vector title 768 chiều (DistilBERT, mean pooling)
    rồi đưa qua head. Ở cấu hình che, vector của modality bị che được thay bằng vector 0 (encoder của modality
    đó không chạy). Lý do chọn mức embedding:
      - Đúng câu hỏi của ablation: head chỉ còn nhận thông tin từ modality kia. Lớp Linear đầu của head nhân
        khối bị che với 0, nên phần đóng góp của modality đó vào logits bị bỏ hẳn (chỉ còn bias).
      - Che ở mức input không bỏ được thông tin: ảnh toàn 0 sau normalize là một ảnh màu xám, ResNet vẫn sinh
        ra một vector khác 0; title rỗng vẫn sinh vector của [CLS]/[SEP]. Kết quả khi đó lẫn với việc encoder
        phản ứng thế nào với input lạ.
    Hạn chế: vector 0 nằm ngoài phân phối mà head đã thấy khi train (vector ResNet sau ReLU luôn không âm và
    hiếm khi bằng 0), nên mức giảm đo được là mức giảm khi model MẤT HẲN một modality mà không được train để
    xử lý việc đó. Đây không phải độ chính xác của một model đơn modality.

Mọi thứ khác giữ nguyên như scripts/a3_evaluate_fusion.py: config lưu trong checkpoint, split, tiền xử lý,
batch size, seed, AMP, cùng hàm run_epoch (fusion_engine) để tính metric.

Chạy từ thư mục gốc repo:
    python -m scripts.a3_ablation_mask <đường dẫn best.pt của fusion>
Tokenizer mặc định đọc từ <thư mục chứa best.pt>/tokenizer, nếu không có thì dùng
outputs/a3_fusion/concat_seed42/tokenizer (đã có trong repo). Kết quả ghi vào results/a3/ablation/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from transformers import AutoTokenizer

from src.a3.data import repo_path
from src.a3.fusion_engine import (choose_device, load_checkpoint, load_fusion_splits, make_loader, run_epoch,
                                  seed_all, write_csv, write_json)

SPLITS = ("validation", "test")
CONFIGS = {
    "full": "Đầy đủ ảnh + title",
    "mask_image": "Che ảnh (vector ảnh 2048 chiều = 0)",
    "mask_title": "Che title (vector title 768 chiều = 0)",
}
DEFAULT_TOKENIZER = "outputs/a3_fusion/concat_seed42/tokenizer"
# Tiêu chí kết luận, đặt trước khi chạy.
DROP_THRESHOLD = 0.01   # che một modality làm macro-F1 giảm >= 1 điểm phần trăm thì coi là modality đó có đóng góp


class MaskedFusion(nn.Module):
    """Bọc FusionClassifier: thay vector của modality bị che bằng 0 rồi đưa qua đúng head đã train.

    Encoder của modality bị che không chạy (không cần tính một vector sẽ bị bỏ đi), nên thời gian suy luận
    của cấu hình che chỉ gồm phần còn chạy (vẫn gồm thời gian đọc dữ liệu của DataLoader).
    """

    def __init__(self, base, mask):
        super().__init__()
        if mask not in ("image", "title"):
            raise ValueError(mask)
        self.base, self.mask = base, mask

    def forward(self, batch):
        if self.mask == "image":
            text = self.base.text_encoder(batch["input_ids"], batch["attention_mask"])
            image = text.new_zeros(text.shape[0], self.base.image_dim)
        else:
            image = self.base.image_encoder(batch["images"])
            text = image.new_zeros(image.shape[0], self.base.text_dim)
        return self.base.head(torch.cat((image, text), dim=-1))


def stored_metrics(checkpoint_dir):
    """Số đã lưu khi evaluate/train fusion trước đây (nếu có file), để đối chiếu cấu hình full."""
    found = {}
    for split, rel in (("test", "evaluation_best_test/metrics.json"), ("validation", "best_validation_metrics.json")):
        for folder in (checkpoint_dir, repo_path("outputs/a3_fusion/concat_seed42")):
            path = Path(folder) / rel
            if path.is_file():
                m = json.loads(path.read_text(encoding="utf-8"))
                found[split] = {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "source": str(path)}
                break
    return found


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--tokenizer", help=f"Mặc định <thư mục checkpoint>/tokenizer, rồi {DEFAULT_TOKENIZER}")
    p.add_argument("--image-root", help="Ghi đè data.image_root trong config của checkpoint")
    p.add_argument("--data-dir", help="Thư mục split khác (cùng nội dung)")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="results/a3/ablation")
    p.add_argument("--image-ref", default=IMAGE_REF, help="test_metrics.json của image-only dùng để so trong README")
    p.add_argument("--text-ref", default=TEXT_REF, help="result.json hoặc metrics.json của text-only dùng để so trong README")
    args = p.parse_args()

    checkpoint = repo_path(args.checkpoint)
    model, ck = load_checkpoint(checkpoint, data_dir=args.data_dir)   # kiểm tra fingerprint split và nhãn
    cfg = ck["config"]
    if args.image_root:
        cfg["data"]["image_root"] = args.image_root
    if args.data_dir:
        cfg["data"]["dir"] = args.data_dir
    seed_all(cfg["seed"])
    splits, labels = load_fusion_splits(cfg)
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    tok_dir = Path(args.tokenizer) if args.tokenizer else checkpoint.parent / "tokenizer"
    if not tok_dir.is_dir():
        tok_dir = repo_path(DEFAULT_TOKENIZER)
    tokenizer = AutoTokenizer.from_pretrained(tok_dir, local_files_only=True)
    device = choose_device(args.device)
    model.to(device)
    amp = cfg["train"]["amp"]
    runs = {"full": model, "mask_image": MaskedFusion(model, "image"), "mask_title": MaskedFusion(model, "title")}

    results, per_class, predictions = {}, [], {}

    def evaluate(name, split):
        loader = make_loader(cfg, splits[split], tokenizer, device)
        metrics, preds = run_epoch(runs[name], loader, device, amp=amp)
        results[(name, split)] = metrics
        predictions[(name, split)] = {p_["item_id"]: p_ for p_ in preds}
        for row in metrics["per_class"]:
            per_class.append({"config": name, "split": split, "class": names[row["label"]], **row})
        print(f"{split:10s} {name:11s} acc {metrics['accuracy']:.4f}  macro-F1 {metrics['macro_f1']:.4f}  "
              f"{metrics['seconds']:.1f}s", flush=True)

    # Làm nóng GPU một batch cho mỗi cấu hình (không tính giờ, không tính metric), để lần đo đầu tiên không
    # bị cộng thời gian khởi động CUDA/cuDNN.
    warm = next(iter(make_loader(cfg, splits["validation"], tokenizer, device)))
    warm = {k: v.to(device) if torch.is_tensor(v) else v for k, v in warm.items()}
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                         enabled=amp and device.type == "cuda"):
        for net in runs.values():
            net.eval()
            net(warm)

    # Bước 1: cấu hình full trên cả hai split, đối chiếu với số đã lưu. Accuracy phải bằng đúng; macro-F1 được
    # lệch tối đa 1 bit cuối (bản cũ lấy trung bình bằng torch.mean, engine.py dùng numpy.mean).
    # Lệch thì dừng, chưa chạy cấu hình che nào.
    for split in SPLITS:
        evaluate("full", split)
    stored = stored_metrics(checkpoint.parent)
    if not stored:
        raise SystemExit("DỪNG: không tìm thấy số đã lưu của fusion để đối chiếu cấu hình full.")
    check = {}
    for split, ref in stored.items():
        got = results[("full", split)]
        check[split] = {**ref, "got_accuracy": got["accuracy"], "got_macro_f1": got["macro_f1"],
                        "accuracy_equal": got["accuracy"] == ref["accuracy"],
                        "macro_f1_abs_diff": abs(got["macro_f1"] - ref["macro_f1"])}
        check[split]["matches"] = check[split]["accuracy_equal"] and check[split]["macro_f1_abs_diff"] <= 2.3e-16
        print(f"Đối chiếu {split}: đã lưu {ref['accuracy']:.6f} / {ref['macro_f1']:.6f}, chạy lại "
              f"{got['accuracy']:.6f} / {got['macro_f1']:.6f} -> {'KHỚP' if check[split]['matches'] else 'LỆCH'}")
    if not all(c["matches"] for c in check.values()):
        raise SystemExit("DỪNG: cấu hình full không ra đúng số đã lưu; chưa chạy các cấu hình che.")

    # Bước 2: các cấu hình che.
    for split in SPLITS:
        for name in ("mask_image", "mask_title"):
            evaluate(name, split)

    table = []
    for split in SPLITS:
        full = results[("full", split)]
        full_pred = predictions[("full", split)]
        for name in CONFIGS:
            m = results[(name, split)]
            pred = predictions[(name, split)]
            lost = sum(1 for i, q in full_pred.items() if q["prediction"] == q["label"] and pred[i]["prediction"] != q["label"])
            gained = sum(1 for i, q in full_pred.items() if q["prediction"] != q["label"] and pred[i]["prediction"] == q["label"])
            table.append({"config": name, "description": CONFIGS[name], "split": split, "samples": m["samples"],
                          "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                          "delta_accuracy": m["accuracy"] - full["accuracy"],
                          "delta_macro_f1": m["macro_f1"] - full["macro_f1"],
                          "correct_to_wrong_vs_full": lost, "wrong_to_correct_vs_full": gained,
                          "seconds": m["seconds"], "ms_per_sample": 1000 * m["seconds"] / m["samples"],
                          "loss": m["loss"]})

    out = repo_path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "ablation_table.csv", table)
    write_csv(out / "per_class_f1.csv", per_class)
    for (name, split), preds in predictions.items():
        write_csv(out / f"predictions_{split}_{name}.csv", [
            {**q, "true_class": names[q["label"]], "predicted_class": names[q["prediction"]],
             "correct": q["prediction"] == q["label"]} for q in preds.values()])
    env = {"device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
           "amp_enabled": amp and device.type == "cuda", "torch": torch.__version__,
           "batch_size": cfg["train"]["batch_size"], "workers": cfg["data"]["workers"], "seed": cfg["seed"],
           "checkpoint": str(checkpoint), "checkpoint_epoch": ck["epoch"], "tokenizer": str(tok_dir)}
    write_json(out / "ablation_results.json", {"environment": env, "check_full_vs_stored": check,
                                               "table": table, "drop_threshold": DROP_THRESHOLD})
    write_report(out / "README.md", table, check, env, names, per_class,
                 uni=unimodal_reference(args.image_ref, args.text_ref))
    print((out / "README.md").read_text(encoding="utf-8"))


IMAGE_REF, TEXT_REF = "results/a3_image_only/resnet50/test_metrics.json", "results/a3/text_only_seed42/result.json"


def unimodal_reference(image=IMAGE_REF, text=TEXT_REF):
    """Test macro-F1 đã lưu của model đơn modality (nếu có file), để so với fusion bị che.
    image: test_metrics.json của image-only; text: result.json (test_f1) hoặc metrics.json (macro_f1) của text-only."""
    image, text = repo_path(image), repo_path(text)
    if not (image.is_file() and text.is_file()):
        return None
    t = json.loads(text.read_text(encoding="utf-8"))
    return {"image": json.loads(image.read_text(encoding="utf-8"))["macro_f1"], "text": t.get("test_f1", t.get("macro_f1")),
            "image_source": str(image), "text_source": str(text)}


def write_report(path, table, check, env, names, per_class, uni=None):
    rows = {(r["config"], r["split"]): r for r in table}
    t = lambda c: rows[(c, "test")]
    def verdict(c):
        drop = -t(c)["delta_macro_f1"]
        change = f"giảm {drop * 100:.2f}" if drop >= 0 else f"tăng {-drop * 100:.2f}"
        if drop >= DROP_THRESHOLD:
            return f"macro-F1 test {change} điểm (≥ {DROP_THRESHOLD * 100:.0f} điểm): modality này có đóng góp"
        return f"macro-F1 test {change} điểm (không giảm đủ {DROP_THRESHOLD * 100:.0f} điểm): chưa đủ để nói modality này có đóng góp"
    lines = [
        "# Ablation: che từng modality trên checkpoint simple fusion (seed 42)", "",
        "Tạo bởi `scripts/a3_ablation_mask.py`. Không train lại: cùng một checkpoint, chỉ thay đổi đầu vào của head.", "",
        "## Thiết kế thí nghiệm", "",
        "- **Giả thuyết:** cả hai modality đều đóng góp vào dự đoán của fusion, trong đó title đóng góp nhiều hơn "
        "(text-only mạnh hơn image-only ở M2: test macro-F1 0.9357 so với 0.9061). Vì vậy che title sẽ làm "
        "macro-F1 giảm nhiều hơn che ảnh.",
        "- **Yếu tố thay đổi:** modality nào được giữ: (a) cả hai, (b) che ảnh, (c) che title. Che ở mức embedding: "
        "vector của modality bị che thay bằng vector 0 trước khi nối và đưa vào head (lý do ở đầu script).",
        "- **Yếu tố cố định:** checkpoint (epoch tốt nhất theo val macro-F1), trọng số encoder và head, split "
        "train/validation/test, tiền xử lý ảnh (letterbox 224, normalize ImageNet), tokenizer và max_length 96, "
        f"batch size {env['batch_size']}, seed {env['seed']}, AMP {'bật' if env['amp_enabled'] else 'tắt'}, "
        "cùng hàm tính metric.",
        "- **Metric:** accuracy, macro-F1 (chính), F1 theo lớp, số item chuyển đúng→sai và sai→đúng so với (a), "
        "thời gian suy luận (gồm đọc dữ liệu).",
        f"- **Tiêu chí kết luận (đặt trước khi chạy):** một modality được coi là có đóng góp nếu che nó làm macro-F1 "
        f"test giảm ít nhất {DROP_THRESHOLD * 100:.0f} điểm phần trăm so với (a); modality nào làm giảm nhiều hơn là "
        "modality fusion dựa vào nhiều hơn. Kết quả trên validation dùng để xem xu hướng có nhất quán không.", "",
        "## Đối chiếu cấu hình (a) với số đã lưu", "",
        "| Split | Đã lưu (acc / macro-F1) | Chạy lại (acc / macro-F1) | Khớp |", "|---|---|---|---|",
        *[f"| {s} | {c['accuracy']:.6f} / {c['macro_f1']:.6f} | {c['got_accuracy']:.6f} / {c['got_macro_f1']:.6f} | "
          f"{'có' if c['matches'] else 'KHÔNG'} |" for s, c in check.items()], "",
        "## Kết quả", "",
        "| Cấu hình | Split | Accuracy | Macro-F1 | Δ macro-F1 so với (a) | Đúng→sai | Sai→đúng | Thời gian (s) | ms/mẫu |",
        "|---|---|---|---|---|---|---|---|---|",
        *[f"| {r['config']} | {r['split']} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | {r['delta_macro_f1'] * 100:+.2f} | "
          f"{r['correct_to_wrong_vs_full']} | {r['wrong_to_correct_vs_full']} | {r['seconds']:.1f} | {r['ms_per_sample']:.2f} |"
          for r in table], "",
        "F1 theo lớp (test):", "",
        "| Lớp | (a) đầy đủ | (b) che ảnh | (c) che title |", "|---|---|---|---|",
    ]
    f1 = {(r["config"], r["class"]): r["f1"] for r in per_class if r["split"] == "test"}
    lines += [f"| {c} | {f1[('full', c)]:.3f} | {f1[('mask_image', c)]:.3f} | {f1[('mask_title', c)]:.3f} |" for c in names]
    def larger(split):
        img, txt = -rows[("mask_image", split)]["delta_macro_f1"], -rows[("mask_title", split)]["delta_macro_f1"]
        return ("title" if txt > img else "ảnh"), img, txt
    lt, lt_img, lt_txt = larger("test")
    lv, lv_img, lv_txt = larger("validation")
    consistent = lt == lv
    lines += ["", "## Kết luận theo tiêu chí", "",
              f"- Che ảnh: {verdict('mask_image')}.",
              f"- Che title: {verdict('mask_title')}.",
              f"- Fusion dựa vào modality nào nhiều hơn: trên test, che {lt} làm giảm nhiều hơn "
              f"(che ảnh −{lt_img * 100:.2f}, che title −{lt_txt * 100:.2f} điểm); trên validation, che {lv} làm giảm "
              f"nhiều hơn (che ảnh −{lv_img * 100:.2f}, che title −{lv_txt * 100:.2f} điểm). "
              + ("Hai split nhất quán." if consistent else
                 "Hai split cho thứ tự NGƯỢC nhau, nên với một seed chưa kết luận được fusion dựa vào modality nào "
                 "nhiều hơn; giả thuyết 'title đóng góp nhiều hơn' chỉ được test ủng hộ, validation thì không."), ""]
    if uni:
        lines += [f"So với model đơn modality đã train riêng (test macro-F1): image-only {uni['image']:.4f}, "
                  f"text-only {uni['text']:.4f}. Fusion che title (chỉ còn ảnh) đạt "
                  f"{rows[('mask_title', 'test')]['macro_f1']:.4f}, che ảnh (chỉ còn title) đạt "
                  f"{rows[('mask_image', 'test')]['macro_f1']:.4f}"
                  + (", đều thấp hơn model đơn modality tương ứng. "
                     if rows[('mask_title', 'test')]['macro_f1'] < uni['image'] and rows[('mask_image', 'test')]['macro_f1'] < uni['text']
                     else " (không phải cả hai đều thấp hơn model đơn modality tương ứng). ")
                  + "Head của fusion chưa từng thấy vector 0 khi train, nên kết quả che đo mức fusion phụ thuộc vào từng "
                  "modality, không phải fusion có thể thay một model đơn modality khi thiếu dữ liệu. "
                  f"(Nguồn số đơn modality: `{uni['image_source']}`, `{uni['text_source']}`.)", ""]
    lines += [
              f"Môi trường: {env['device']} ({env['gpu']}), torch {env['torch']}, checkpoint epoch {env['checkpoint_epoch']}. "
              + ("Cấu hình full khớp đúng từng bit với số đã lưu trên cả hai split. "
                 if all(c["macro_f1_abs_diff"] == 0 for c in check.values()) else
                 "Macro-F1 chạy lại lệch 1 bit cuối (~1e-16) so với số đã lưu, vì bản cũ lấy trung bình "
                 "bằng torch.mean còn engine.py dùng numpy.mean như sklearn; accuracy bằng đúng. ") +
              "Thời gian đo sau một batch làm nóng GPU, gồm cả đọc và tiền xử lý dữ liệu của DataLoader "
              f"(workers = {env['workers']}); ở cấu hình che, encoder bị che không chạy. "
              "Mỗi lần chạy script là một checkpoint (một seed); khoảng dao động giữa các seed cần tổng hợp nhiều lần chạy.", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
