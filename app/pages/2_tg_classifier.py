import json
from pathlib import Path

import re
import torch
import torch.nn as nn
import streamlit as st
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModel

# -------------------- Конфиг/девайс --------------------
DEVICE = torch.device('mps' if hasattr(torch, "mps") and torch.mps.is_available() else 'cpu')
EXPORT_DIR = Path("export/bert_tiny_cls")  # папка, куда ты сохранил модель/токенизатор

# -------------------- Текстовая очистка --------------------
try:
    import emoji
except ImportError:
    emoji = None

def clean_text(text: str, keep_markers: bool = True) -> str:
    # HTML
    text = re.sub(r"<.*?>", " ", text)
    if keep_markers:
        text = re.sub(r"http\S+|www\S+", " [URL] ", text)
        text = re.sub(r"@\w+", " [USER] ", text)
        if emoji is not None:
            text = emoji.replace_emoji(text, " [EMOJI] ")
    else:
        text = re.sub(r"http\S+|www\S+", " ", text)
        text = re.sub(r"@\w+", " ", text)
        if emoji is not None:
            text = emoji.replace_emoji(text, " ")
    # невидимые символы
    text = re.sub(r"[\u200B-\u200D\uFEFF]", "", text)
    # пробелы
    text = re.sub(r"\s+", " ", text).strip()
    return text

# -------------------- Модель (архитектура как при обучении) --------------------
class MyPersonalTinyBert(nn.Module):
    def __init__(self, model_name: str, num_classes: int, head_in: int):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.head = nn.Sequential(
            nn.Linear(head_in, 256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, 64),      nn.GELU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        x = out.last_hidden_state                 # [B,T,H]
        cls = x[:, 0, :]                          # [B,H]
        mask = attention_mask.unsqueeze(-1).float()
        mean = (x * mask).sum(1) / mask.sum(1).clamp(min=1e-9)  # [B,H]
        feat = torch.cat([cls, mean], dim=-1)     # [B,2H]
        logits = self.head(feat)                  # [B,C]
        return logits

# -------------------- Загрузка артефактов --------------------
@st.cache_resource(show_spinner=False)
def load_all(export_dir: Path):
    # tokenizer с добавленными спецтокенами
    tokenizer = AutoTokenizer.from_pretrained(export_dir)

    # конфиг + маппинг меток
    with open(export_dir / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(export_dir / "label_map.json", "r", encoding="utf-8") as f:
        lm = json.load(f)

    id2label = {int(k): v for k, v in lm["id2label"].items()}
    num_labels = len(id2label)

    # создаём модель с теми же размерами головы
    model = MyPersonalTinyBert(
        model_name=cfg["model_name"],
        num_classes=num_labels,
        head_in=cfg["head"]["in"]  # должно быть 2*hidden_size
    ).to(DEVICE)

    # критично: подогнать эмбеддинги под длину токенизатора из папки экспорта
    model.bert.resize_token_embeddings(len(tokenizer))

    # --- Robust weights loading ---
    from pathlib import Path

    # Prefer safetensors if available
    st_safe = export_dir / "model_state.safetensors"
    st_pt   = export_dir / "model_state.pt"

    state = None

    if st_safe.exists():
        try:
            from safetensors.torch import load_file as load_safetensors
            state = load_safetensors(str(st_safe))  # returns a pure state_dict
        except Exception as e:
            raise RuntimeError(f"Failed to load safetensors weights: {st_safe}: {e}")

    if state is None:
        ckpt_path = st_pt if st_pt.exists() else st_safe  # best-effort
        if ckpt_path is None or not ckpt_path.exists():
            raise FileNotFoundError("No weights found. Expected 'model_state.pt' or 'model_state.safetensors' in export dir.")

        # PyTorch 2.6: default weights_only=True. Try safe path first.
        try:
            state = torch.load(ckpt_path, map_location=DEVICE)  # weights_only=True by default in torch>=2.6
        except TypeError:
            # Older torch without weights_only kw
            state = torch.load(ckpt_path, map_location=DEVICE)
        except Exception:
            # Fallback to legacy pickle path (only for trusted local files)
            state = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)

        # If it's a full checkpoint dict, extract the actual state_dict
        if isinstance(state, dict):
            for key in ("state_dict", "model_state_dict", "model", "model_state"):
                if key in state and isinstance(state[key], dict):
                    state = state[key]
                    break

    if not isinstance(state, dict):
        # Last resort: detect wrong file type (e.g., npz/html)
        # Read first bytes to hint the user
        try:
            p = st_pt if st_pt.exists() else st_safe
            with open(p, 'rb') as fh:
                magic = fh.read(8)
        except Exception:
            magic = b''
        raise RuntimeError(f"Loaded weights are not a dict (state_dict). File may be corrupted or wrong format. Magic={magic!r}")

    model.load_state_dict(state, strict=True)

    model.eval()

    max_len = int(cfg.get("max_length", 256))
    return tokenizer, model, id2label, max_len

tokenizer, model, id2label, MAX_LEN = load_all(EXPORT_DIR)

# -------------------- Предсказание --------------------
@torch.no_grad()
def predict(text: str):
    text = clean_text(text, keep_markers=True)
    enc = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=MAX_LEN,
        return_tensors="pt"
    )
    input_ids = enc["input_ids"].to(DEVICE)
    attention_mask = enc["attention_mask"].to(DEVICE)
    logits = model(input_ids=input_ids, attention_mask=attention_mask)  # [1,C]
    probs = torch.softmax(logits, dim=-1).cpu().numpy().reshape(-1)
    pred_id = int(probs.argmax())
    pred_label = id2label[pred_id]
    return pred_label, probs

# -------------------- UI --------------------
st.set_page_config(page_title="ruBERT-tiny2 Классификация", layout="centered")

st.title("Классификация текста")

sample = "Технологические тренды: ИИ, большие языковые модели, Python и ML-оптимизация."
text = st.text_area("Вставьте текст", value=sample, height=180)

col1, col2 = st.columns([1, 2])
with col1:
    max_len_ui = st.number_input("max_length при токенизации", min_value=32, max_value=512, value=MAX_LEN, step=32)
with col2:
    show_topk = st.slider("Показать Top-K", min_value=1, max_value=len(id2label), value=min(5, len(id2label)))

btn = st.button("Предсказать", type="primary", use_container_width=True)

if btn and text.strip():
    # локально переопределим MAX_LEN, если нужно
    MAX_LEN = int(max_len_ui)
    label, probs = predict(text)

    st.subheader(f"Класс: {label}")

    # Таблица вероятностей (Top-K)
    labels = [id2label[i] for i in range(len(id2label))]
    df = pd.DataFrame({"label": labels, "prob": probs})
    df = df.sort_values("prob", ascending=False).reset_index(drop=True)
    st.dataframe(df.head(show_topk), use_container_width=True)

    # Прогресс-бары
    st.write("Вероятности по классам:")
    for _, row in df.head(show_topk).iterrows():
        st.progress(min(max(float(row["prob"]), 0.0), 1.0), text=f'{row["label"]}: {row["prob"]:.3f}')