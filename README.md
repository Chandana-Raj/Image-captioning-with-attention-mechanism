# Image Captioning with Xception + LSTM + Bahdanau Attention (Flickr8k)

This repository provides a **complete Kaggle-ready pipeline** for image captioning using:
- **Pretrained Xception** CNN as image feature extractor
- **LSTM decoder** for word generation
- **Bahdanau Attention** to focus on relevant image regions
- **Attention heatmap visualization** over image regions
- **User image prediction** (input your own image and get caption output)

## File
- `kaggle_image_captioning_xception_lstm.py`: End-to-end code for training and inference.

## Kaggle dataset layout expected
Set `--dataset-root` to your Flickr8k input directory. The script supports:
- `captions.txt` or `Flickr8k.token.txt`
- `Images/`
- Optional split files:
  - `Flickr_8k.trainImages.txt`
  - `Flickr_8k.devImages.txt`
  - `Flickr_8k.testImages.txt`

If split files are missing, the script auto-creates train/val/test splits.

## Train
```bash
python kaggle_image_captioning_xception_lstm.py train \
  --dataset-root /kaggle/input/flickr8k \
  --output-dir /kaggle/working/captioning_xception_lstm \
  --epochs 20 \
  --batch-size 32 \
  --max-len 40
```

Outputs:
- Model weights: `caption_model.weights.h5`
- Cached Xception features: `xception_features.pkl`
- Tokenizer: `tokenizer.pkl`
- Config: `config.json`

## Predict on a user image
```bash
python kaggle_image_captioning_xception_lstm.py predict \
  --image-path /kaggle/input/your-image.jpg \
  --output-dir /kaggle/working/captioning_xception_lstm \
  --save-attention /kaggle/working/attention_heatmap.png
```

During prediction, code displays:
1. The image
2. Predicted caption
3. Attention heatmaps for generated words

## Model details
- Xception (ImageNet pretrained, `include_top=False`) gives spatial feature map
- Feature map is flattened to region vectors
- Bahdanau attention computes context per decoding step
- LSTMCell predicts next token with teacher forcing during training

## Suggested datasets
You asked for Flickr8k, which is great for fast experimentation. If you need better caption quality/generalization, consider:
1. **Flickr30k** (larger than Flickr8k, same style)
2. **MS COCO captions** (much larger and more diverse)
3. **Conceptual Captions** (very large, noisier web captions)

## Notes for Kaggle optimization
- Keep feature caching enabled (`xception_features.pkl`) to avoid repeated CNN extraction
- Use mixed precision on GPU (optional enhancement)
- Increase `embedding_dim`, `units`, and epochs for better captions if GPU budget allows
- For stronger language quality, add beam search at inference
