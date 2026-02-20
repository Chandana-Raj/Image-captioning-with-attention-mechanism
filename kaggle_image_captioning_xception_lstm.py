#!/usr/bin/env python3
"""
Image Captioning on Flickr8k using Xception + LSTM + Bahdanau Attention.

Designed for Kaggle Notebook / Script usage.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras import layers
from tensorflow.keras.applications.xception import Xception, preprocess_input
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from tqdm.auto import tqdm


# ---------------------------
# Configuration
# ---------------------------
@dataclass
class Config:
    dataset_root: str = "/kaggle/input/flickr8k"
    image_dir_name: str = "Images"
    captions_file_name: str = "captions.txt"  # fallback to Flickr8k.token.txt if missing
    train_split_file: str = "Flickr_8k.trainImages.txt"
    val_split_file: str = "Flickr_8k.devImages.txt"
    test_split_file: str = "Flickr_8k.testImages.txt"
    output_dir: str = "/kaggle/working/captioning_xception_lstm"

    image_size: int = 299
    batch_size: int = 32
    buffer_size: int = 1000
    embedding_dim: int = 256
    units: int = 512
    num_epochs: int = 20
    max_vocab_size: int = 10000
    min_caption_len: int = 3
    max_caption_len: int = 40

    learning_rate: float = 1e-3
    val_fraction_if_no_split_files: float = 0.2
    random_seed: int = 42


# ---------------------------
# Utilities
# ---------------------------
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def clean_caption(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def maybe_get_path(base: Path, candidates: Sequence[str]) -> Path | None:
    for rel in candidates:
        p = base / rel
        if p.exists():
            return p
    return None


# ---------------------------
# Data loading
# ---------------------------
def load_caption_map(dataset_root: Path, captions_file_name: str) -> Dict[str, List[str]]:
    """Load captions from captions.txt or Flickr8k.token.txt into image->captions dict."""
    cap_file = maybe_get_path(dataset_root, [captions_file_name, "Flickr8k.token.txt"])
    if cap_file is None:
        raise FileNotFoundError(
            f"Could not find captions file in {dataset_root}. Expected {captions_file_name} or Flickr8k.token.txt"
        )

    mapping: Dict[str, List[str]] = {}
    with cap_file.open("r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    # Supports both formats:
    # 1) image,caption (with header)
    # 2) image#0\tcaption
    if lines and lines[0].startswith("image") and "," in lines[0]:
        for line in lines[1:]:
            parts = line.split(",", maxsplit=1)
            if len(parts) != 2:
                continue
            image_name, caption = parts
            caption = clean_caption(caption)
            if not caption:
                continue
            mapping.setdefault(image_name, []).append(f"<start> {caption} <end>")
    else:
        for line in lines:
            if "\t" not in line:
                continue
            image_id, caption = line.split("\t", maxsplit=1)
            image_name = image_id.split("#")[0]
            caption = clean_caption(caption)
            if not caption:
                continue
            mapping.setdefault(image_name, []).append(f"<start> {caption} <end>")

    # Basic cleaning
    filtered = {}
    for img, caps in mapping.items():
        uniq = []
        for c in caps:
            wc = len(c.split())
            if wc < 3:
                continue
            uniq.append(c)
        if uniq:
            filtered[img] = list(dict.fromkeys(uniq))

    if not filtered:
        raise ValueError("No captions loaded after preprocessing.")

    return filtered


def load_image_splits(dataset_root: Path, caption_map: Dict[str, List[str]], cfg: Config) -> Tuple[List[str], List[str], List[str]]:
    all_images = sorted(caption_map.keys())

    train_file = maybe_get_path(dataset_root, [cfg.train_split_file])
    val_file = maybe_get_path(dataset_root, [cfg.val_split_file])
    test_file = maybe_get_path(dataset_root, [cfg.test_split_file])

    if train_file and test_file:
        def read_names(path: Path) -> List[str]:
            names = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            return [n for n in names if n in caption_map]

        train = read_names(train_file)
        test = read_names(test_file)
        val = read_names(val_file) if val_file else []

        # If val split is unavailable, carve from train.
        if not val:
            n_val = max(1, int(len(train) * cfg.val_fraction_if_no_split_files))
            val = train[:n_val]
            train = train[n_val:]

        return train, val, test

    # fallback split
    rng = random.Random(cfg.random_seed)
    shuffled = all_images[:]
    rng.shuffle(shuffled)

    n_total = len(shuffled)
    n_test = max(1, int(0.1 * n_total))
    n_val = max(1, int(cfg.val_fraction_if_no_split_files * n_total))

    test = shuffled[:n_test]
    val = shuffled[n_test:n_test + n_val]
    train = shuffled[n_test + n_val:]
    return train, val, test


# ---------------------------
# Feature extraction
# ---------------------------
def build_xception_encoder() -> tf.keras.Model:
    base = Xception(weights="imagenet", include_top=False)
    return tf.keras.Model(base.input, base.output)


def load_and_preprocess_image(path: str, image_size: int) -> tf.Tensor:
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (image_size, image_size))
    img = preprocess_input(img)
    return img


def extract_image_features(
    image_paths: Sequence[str],
    encoder: tf.keras.Model,
    image_size: int,
    cache_path: Path,
    batch_size: int = 32,
) -> Dict[str, np.ndarray]:
    if cache_path.exists():
        with cache_path.open("rb") as f:
            return pickle.load(f)

    features: Dict[str, np.ndarray] = {}
    unique_paths = sorted(set(image_paths))

    for i in tqdm(range(0, len(unique_paths), batch_size), desc="Extracting CNN features"):
        batch_paths = unique_paths[i:i + batch_size]
        imgs = tf.stack([load_and_preprocess_image(p, image_size) for p in batch_paths], axis=0)
        cnn_feats = encoder(imgs, training=False)  # (B, H, W, C)
        b, h, w, c = cnn_feats.shape
        cnn_feats = tf.reshape(cnn_feats, (b, h * w, c))  # (B, num_features, channels)
        cnn_feats = cnn_feats.numpy().astype(np.float32)

        for p, feat in zip(batch_paths, cnn_feats):
            features[p] = feat

    with cache_path.open("wb") as f:
        pickle.dump(features, f)

    return features


# ---------------------------
# Tokenizer and datasets
# ---------------------------
def build_tokenizer(caption_map: Dict[str, List[str]], max_vocab_size: int) -> Tokenizer:
    all_caps = [c for caps in caption_map.values() for c in caps]
    tokenizer = Tokenizer(
        num_words=max_vocab_size,
        oov_token="<unk>",
        filters='!"#$%&()*+.,-/:;=?@[\\]^_`{|}~\t\n',
    )
    tokenizer.fit_on_texts(all_caps)

    # Ensure pad token is index 0.
    tokenizer.word_index["<pad>"] = 0
    tokenizer.index_word[0] = "<pad>"

    return tokenizer


def captions_to_sequences(
    image_names: Sequence[str],
    caption_map: Dict[str, List[str]],
    tokenizer: Tokenizer,
    max_len: int,
) -> Tuple[List[str], np.ndarray]:
    image_names_out: List[str] = []
    seqs: List[List[int]] = []

    for name in image_names:
        for c in caption_map[name]:
            s = tokenizer.texts_to_sequences([c])[0]
            if len(s) < 2:
                continue
            if len(s) > max_len:
                s = s[:max_len]
                s[-1] = tokenizer.word_index.get("<end>", s[-1])
            image_names_out.append(name)
            seqs.append(s)

    padded = pad_sequences(seqs, maxlen=max_len, padding="post", truncating="post")
    return image_names_out, padded.astype(np.int32)


def make_tf_dataset(
    image_names: Sequence[str],
    caption_seqs: np.ndarray,
    image_dir: Path,
    features_cache: Dict[str, np.ndarray],
    batch_size: int,
    shuffle: bool,
    buffer_size: int,
) -> tf.data.Dataset:
    image_paths = [str(image_dir / n) for n in image_names]
    feats = np.stack([features_cache[p] for p in image_paths], axis=0)

    ds = tf.data.Dataset.from_tensor_slices((feats, caption_seqs))
    if shuffle:
        ds = ds.shuffle(min(buffer_size, len(image_names)), reshuffle_each_iteration=True)
    ds = ds.batch(batch_size, drop_remainder=False)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


# ---------------------------
# Model (Bahdanau attention + LSTM decoder)
# ---------------------------
class BahdanauAttention(layers.Layer):
    def __init__(self, units: int):
        super().__init__()
        self.W1 = layers.Dense(units)
        self.W2 = layers.Dense(units)
        self.V = layers.Dense(1)

    def call(self, features: tf.Tensor, hidden: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        # features: (batch, num_features, feat_dim)
        # hidden:   (batch, hidden_dim)
        hidden_time = tf.expand_dims(hidden, axis=1)
        score = self.V(tf.nn.tanh(self.W1(features) + self.W2(hidden_time)))
        attention_weights = tf.nn.softmax(score, axis=1)
        context_vector = attention_weights * features
        context_vector = tf.reduce_sum(context_vector, axis=1)
        return context_vector, attention_weights


class CNNEncoder(layers.Layer):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.fc = layers.Dense(embedding_dim)

    def call(self, x: tf.Tensor) -> tf.Tensor:
        return tf.nn.relu(self.fc(x))


class RNNDecoder(layers.Layer):
    def __init__(self, embedding_dim: int, units: int, vocab_size: int):
        super().__init__()
        self.units = units
        self.attention = BahdanauAttention(units)
        self.embedding = layers.Embedding(vocab_size, embedding_dim, mask_zero=True)
        self.lstm_cell = layers.LSTMCell(units)
        self.fc1 = layers.Dense(units)
        self.fc2 = layers.Dense(vocab_size)

    def call(
        self,
        x: tf.Tensor,
        features: tf.Tensor,
        hidden: tf.Tensor,
        cell: tf.Tensor,
    ) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
        context_vector, attention_weights = self.attention(features, hidden)

        x = self.embedding(x)  # (batch, 1, embed)
        x = tf.squeeze(x, axis=1)  # (batch, embed)

        x = tf.concat([context_vector, x], axis=-1)
        output, [hidden, cell] = self.lstm_cell(x, states=[hidden, cell])

        x = self.fc1(output)
        x = tf.nn.relu(x)
        x = self.fc2(x)
        return x, hidden, cell, attention_weights


class CaptionModel(tf.keras.Model):
    def __init__(self, embedding_dim: int, units: int, vocab_size: int):
        super().__init__()
        self.encoder = CNNEncoder(embedding_dim)
        self.decoder = RNNDecoder(embedding_dim, units, vocab_size)
        self.loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, reduction="none")

    def train_step(self, data):
        img_tensor, target = data
        batch_size = tf.shape(target)[0]
        max_len = tf.shape(target)[1]

        hidden = tf.zeros((batch_size, self.decoder.units))
        cell = tf.zeros((batch_size, self.decoder.units))

        dec_input = tf.expand_dims(target[:, 0], 1)
        total_loss = 0.0
        total_tokens = 0.0

        with tf.GradientTape() as tape:
            features = self.encoder(img_tensor)
            for t in tf.range(1, max_len):
                predictions, hidden, cell, _ = self.decoder(dec_input, features, hidden, cell)
                y_true = target[:, t]
                mask = tf.cast(tf.not_equal(y_true, 0), tf.float32)
                step_loss = self.loss_fn(y_true, predictions) * mask
                total_loss += tf.reduce_sum(step_loss)
                total_tokens += tf.reduce_sum(mask)
                dec_input = tf.expand_dims(y_true, 1)

            avg_loss = total_loss / (total_tokens + 1e-8)

        train_vars = self.trainable_variables
        grads = tape.gradient(avg_loss, train_vars)
        self.optimizer.apply_gradients(zip(grads, train_vars))

        self.compiled_metrics.update_state(avg_loss)
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        img_tensor, target = data
        batch_size = tf.shape(target)[0]
        max_len = tf.shape(target)[1]

        hidden = tf.zeros((batch_size, self.decoder.units))
        cell = tf.zeros((batch_size, self.decoder.units))
        dec_input = tf.expand_dims(target[:, 0], 1)

        total_loss = 0.0
        total_tokens = 0.0
        features = self.encoder(img_tensor)
        for t in tf.range(1, max_len):
            predictions, hidden, cell, _ = self.decoder(dec_input, features, hidden, cell)
            y_true = target[:, t]
            mask = tf.cast(tf.not_equal(y_true, 0), tf.float32)
            step_loss = self.loss_fn(y_true, predictions) * mask
            total_loss += tf.reduce_sum(step_loss)
            total_tokens += tf.reduce_sum(mask)
            dec_input = tf.expand_dims(y_true, 1)

        avg_loss = total_loss / (total_tokens + 1e-8)
        self.compiled_metrics.update_state(avg_loss)
        return {m.name: m.result() for m in self.metrics}


# ---------------------------
# Inference + attention visualization
# ---------------------------
def idx_to_word(idx: int, tokenizer: Tokenizer) -> str:
    return tokenizer.index_word.get(idx, "<unk>")


def generate_caption(
    model: CaptionModel,
    tokenizer: Tokenizer,
    image_feature: np.ndarray,
    max_len: int,
) -> Tuple[str, List[np.ndarray], List[str]]:
    start_id = tokenizer.word_index.get("<start>")
    end_id = tokenizer.word_index.get("<end>")

    if start_id is None or end_id is None:
        raise ValueError("Tokenizer must contain <start> and <end> tokens.")

    features = tf.convert_to_tensor(image_feature[None, ...], dtype=tf.float32)
    features = model.encoder(features)

    hidden = tf.zeros((1, model.decoder.units))
    cell = tf.zeros((1, model.decoder.units))
    dec_input = tf.constant([[start_id]], dtype=tf.int32)

    result_words: List[str] = []
    attention_maps: List[np.ndarray] = []

    for _ in range(max_len):
        preds, hidden, cell, attention_weights = model.decoder(dec_input, features, hidden, cell)
        pred_id = int(tf.argmax(preds[0]).numpy())
        word = idx_to_word(pred_id, tokenizer)

        if pred_id == end_id:
            break
        if word not in {"<start>", "<pad>"}:
            result_words.append(word)
            attention_maps.append(attention_weights[0, :, 0].numpy())

        dec_input = tf.constant([[pred_id]], dtype=tf.int32)

    caption = " ".join(result_words)
    return caption, attention_maps, result_words


def plot_attention_heatmap(
    image_path: str,
    words: Sequence[str],
    attention_maps: Sequence[np.ndarray],
    save_path: str | None = None,
) -> None:
    img = Image.open(image_path).convert("RGB")
    img_arr = np.array(img)
    h, w = img_arr.shape[:2]

    cols = 3
    rows = math.ceil((len(words) + 1) / cols)
    plt.figure(figsize=(5 * cols, 4 * rows))

    for i, word in enumerate(words):
        ax = plt.subplot(rows, cols, i + 1)
        ax.set_title(word)
        ax.imshow(img_arr)

        attn = attention_maps[i]
        side = int(math.sqrt(attn.shape[0]))
        if side * side != attn.shape[0]:
            # fallback reshape for non-square spatial dims
            side = int(np.sqrt(attn.shape[0]))
            attn2d = attn[: side * side].reshape((side, side))
        else:
            attn2d = attn.reshape((side, side))

        attn_img = Image.fromarray((attn2d / (attn2d.max() + 1e-9) * 255).astype(np.uint8)).resize((w, h))
        attn_arr = np.array(attn_img) / 255.0

        heatmap = cm.jet(attn_arr)[:, :, :3]
        overlay = 0.5 * img_arr / 255.0 + 0.5 * heatmap
        ax.imshow(overlay, alpha=0.85)
        ax.axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()


# ---------------------------
# Training / Evaluation Pipeline
# ---------------------------
def train_pipeline(cfg: Config) -> None:
    seed_everything(cfg.random_seed)

    dataset_root = Path(cfg.dataset_root)
    image_dir = dataset_root / cfg.image_dir_name
    out_dir = Path(cfg.output_dir)
    ensure_dir(out_dir)

    caption_map = load_caption_map(dataset_root, cfg.captions_file_name)
    train_imgs, val_imgs, test_imgs = load_image_splits(dataset_root, caption_map, cfg)

    print(f"Total images with captions: {len(caption_map)}")
    print(f"Train/Val/Test images: {len(train_imgs)}/{len(val_imgs)}/{len(test_imgs)}")

    tokenizer = build_tokenizer(caption_map, cfg.max_vocab_size)
    vocab_size = min(cfg.max_vocab_size, len(tokenizer.word_index) + 1)

    train_names, train_seq = captions_to_sequences(train_imgs, caption_map, tokenizer, cfg.max_caption_len)
    val_names, val_seq = captions_to_sequences(val_imgs, caption_map, tokenizer, cfg.max_caption_len)
    test_names, test_seq = captions_to_sequences(test_imgs, caption_map, tokenizer, cfg.max_caption_len)

    print(f"Train samples: {len(train_names)} | Val samples: {len(val_names)} | Test samples: {len(test_names)}")
    print(f"Vocab size: {vocab_size}")

    xception_encoder = build_xception_encoder()

    all_image_paths = [str(image_dir / n) for n in caption_map.keys()]
    feature_cache_path = out_dir / "xception_features.pkl"
    features_cache = extract_image_features(
        all_image_paths,
        encoder=xception_encoder,
        image_size=cfg.image_size,
        cache_path=feature_cache_path,
        batch_size=cfg.batch_size,
    )

    train_ds = make_tf_dataset(train_names, train_seq, image_dir, features_cache, cfg.batch_size, True, cfg.buffer_size)
    val_ds = make_tf_dataset(val_names, val_seq, image_dir, features_cache, cfg.batch_size, False, cfg.buffer_size)
    test_ds = make_tf_dataset(test_names, test_seq, image_dir, features_cache, cfg.batch_size, False, cfg.buffer_size)

    model = CaptionModel(cfg.embedding_dim, cfg.units, vocab_size)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.learning_rate),
        metrics=[tf.keras.metrics.Mean(name="loss")],
    )

    ckpt_path = out_dir / "caption_model.weights.h5"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
    ]

    model.fit(train_ds, validation_data=val_ds, epochs=cfg.num_epochs, callbacks=callbacks)

    test_metrics = model.evaluate(test_ds, return_dict=True)
    print("Test metrics:", test_metrics)

    # Save tokenizer and config for inference
    with (out_dir / "tokenizer.pkl").open("wb") as f:
        pickle.dump(tokenizer, f)
    with (out_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)

    # Qualitative examples
    print("\nSample predictions:")
    for sample_img in random.sample(test_imgs, k=min(3, len(test_imgs))):
        p = str(image_dir / sample_img)
        cap, _, _ = generate_caption(model, tokenizer, features_cache[p], cfg.max_caption_len)
        print(f"{sample_img}: {cap}")

    print(f"\nTraining complete. Artifacts saved to: {out_dir}")


# ---------------------------
# User image prediction API
# ---------------------------
def load_trained_for_inference(output_dir: str) -> Tuple[CaptionModel, Tokenizer, Config, tf.keras.Model]:
    out_dir = Path(output_dir)
    cfg = Config(**json.loads((out_dir / "config.json").read_text(encoding="utf-8")))

    with (out_dir / "tokenizer.pkl").open("rb") as f:
        tokenizer: Tokenizer = pickle.load(f)

    vocab_size = min(cfg.max_vocab_size, len(tokenizer.word_index) + 1)
    model = CaptionModel(cfg.embedding_dim, cfg.units, vocab_size)

    # Build variables before loading weights
    dummy_feats = tf.zeros((1, 100, 2048), dtype=tf.float32)
    _ = model.encoder(dummy_feats)
    hidden = tf.zeros((1, model.decoder.units))
    cell = tf.zeros((1, model.decoder.units))
    dummy_token = tf.constant([[tokenizer.word_index.get("<start>", 1)]], dtype=tf.int32)
    _ = model.decoder(dummy_token, model.encoder(dummy_feats), hidden, cell)

    model.load_weights(str(out_dir / "caption_model.weights.h5"))
    xception_encoder = build_xception_encoder()

    return model, tokenizer, cfg, xception_encoder


def extract_single_feature(image_path: str, xception_encoder: tf.keras.Model, image_size: int) -> np.ndarray:
    img = load_and_preprocess_image(image_path, image_size)
    img = tf.expand_dims(img, axis=0)
    feat = xception_encoder(img, training=False)
    _, h, w, c = feat.shape
    feat = tf.reshape(feat, (1, h * w, c))
    return feat.numpy()[0]


def predict_user_image(
    image_path: str,
    output_dir: str,
    save_attention_to: str | None = None,
) -> Tuple[str, List[str]]:
    model, tokenizer, cfg, xception_encoder = load_trained_for_inference(output_dir)
    image_feat = extract_single_feature(image_path, xception_encoder, cfg.image_size)
    caption, attention_maps, words = generate_caption(model, tokenizer, image_feat, cfg.max_caption_len)

    print("Predicted caption:")
    print(caption)

    if attention_maps and words:
        plot_attention_heatmap(image_path, words, attention_maps, save_path=save_attention_to)

    # During testing, show image + predicted caption.
    img = Image.open(image_path).convert("RGB")
    plt.figure(figsize=(8, 6))
    plt.imshow(np.array(img))
    plt.title(f"Predicted: {caption}")
    plt.axis("off")
    plt.show()

    return caption, words


# ---------------------------
# CLI
# ---------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Xception + LSTM + Bahdanau Attention for Flickr8k image captioning")
    sub = parser.add_subparsers(dest="mode", required=True)

    p_train = sub.add_parser("train", help="Train caption model")
    p_train.add_argument("--dataset-root", type=str, default=Config.dataset_root)
    p_train.add_argument("--output-dir", type=str, default=Config.output_dir)
    p_train.add_argument("--epochs", type=int, default=Config.num_epochs)
    p_train.add_argument("--batch-size", type=int, default=Config.batch_size)
    p_train.add_argument("--max-len", type=int, default=Config.max_caption_len)

    p_pred = sub.add_parser("predict", help="Predict caption for a user-supplied image")
    p_pred.add_argument("--image-path", type=str, required=True)
    p_pred.add_argument("--output-dir", type=str, default=Config.output_dir)
    p_pred.add_argument("--save-attention", type=str, default=None)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.mode == "train":
        cfg = Config(
            dataset_root=args.dataset_root,
            output_dir=args.output_dir,
            num_epochs=args.epochs,
            batch_size=args.batch_size,
            max_caption_len=args.max_len,
        )
        train_pipeline(cfg)
    elif args.mode == "predict":
        predict_user_image(args.image_path, args.output_dir, args.save_attention)


if __name__ == "__main__":
    main()
