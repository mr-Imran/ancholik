---
title: Ancholik
emoji: 🗣️
colorFrom: green
colorTo: yellow
sdk: static
pinned: false
license: cc-by-nc-sa-4.0
thumbnail: https://huggingface.co/spaces/__SPACE_REPO__/resolve/main/og-image.png
short_description: Standard Bangla to Rangpuri and Noakhali, in your browser
models:
  - __MODEL_REPO__
custom_headers:
  cross-origin-embedder-policy: credentialless
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

# ancholik · শুদ্ধ → আঞ্চলিক

Translates শুদ্ধ (standard) Bangla into আঞ্চলিক (regional) Bangla. The measured dialects are **Rangpur (রংপুরী)** and **Noakhali (নোয়াখালী)**; 12 more dialects are in the menu but their quality has not been measured.

```
আমি ভাত খাব  →  মুই ভাত খাইম     (Rangpur)
আমি ভাত খাব  →  আই ভাত খাইতাম    (Noakhali)
```

The translator runs inside your browser. The first visit downloads the model (about 265 MB) and saves it; after that the page opens quickly, and the text you type never leaves your device.

- Model: [__MODEL_REPO__](https://huggingface.co/__MODEL_REPO__)
- First version: it handles everyday sentences best, and dialect spelling varies. Check important text with a native speaker.

## Credits and licence

Fine-tuned from [BanglaT5](https://huggingface.co/csebuetnlp/banglat5) (BUET CSE NLP Group, CC BY-NC-SA 4.0) on three public datasets:

- [BhashaRup](https://data.mendeley.com/datasets/5h5vkhm9n5/2), CC BY 4.0
- [Dwadash](https://data.mendeley.com/datasets/v9cf66fk2t/4), CC BY-NC-SA 4.0
- [BanglaRegionalTextCorpus](https://data.mendeley.com/datasets/92r62h4k5k/4), CC BY 4.0

The model is released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): non-commercial use only, with credit, and derivatives under the same licence.
