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

Translates শুদ্ধ (standard) Bangla into আঞ্চলিক (regional) Bangla. The measured dialects are **Rangpur (রংপুরী)** and **Noakhali (নোয়াখালী)**; 14 more dialects are in the menu but their quality has not been measured.

```
আমি ভাত খাব  →  মুই ভাত খাইম     (Rangpur)
আমি ভাত খাব  →  অ্যাঁই ভাত খাইয়ুম  (Noakhali)
```

The translator runs inside your browser. The first visit downloads the model (about 265 MB) and saves it; after that the page opens quickly, and the text you type never leaves your device.

- Model: [__MODEL_REPO__](https://huggingface.co/__MODEL_REPO__)
- Early version: it handles everyday sentences best, and dialect spelling varies. Check important text with a native speaker.

## Credits and licence

Fine-tuned from [BanglaT5](https://huggingface.co/csebuetnlp/banglat5) (BUET CSE NLP Group, CC BY-NC-SA 4.0) on ten public datasets:

- [BhashaRup](https://data.mendeley.com/datasets/5h5vkhm9n5/2), CC BY 4.0
- [Dwadash](https://data.mendeley.com/datasets/v9cf66fk2t/4), CC BY-NC-SA 4.0
- [BanglaRegionalTextCorpus](https://data.mendeley.com/datasets/92r62h4k5k/4), CC BY 4.0
- [Kothon](https://data.mendeley.com/datasets/2fv6vf9v2z/4), CC BY 4.0
- [ONUBAD](https://data.mendeley.com/datasets/6ft99kf89b/2), CC BY 4.0
- [Bangla Regional Dialect-to-Standard Bangla Parallel Corpus](https://data.mendeley.com/datasets/42gvc83xkg/3), CC BY 4.0
- [ChatgaiyyaBench](https://huggingface.co/datasets/AsifZaman1912/ChatgaiyyaBench), CC BY 4.0
- [A Dataset for Translating Local Bangla (Sylheti) Dialects into Standard Bangla](https://data.mendeley.com/datasets/5rmskrvh6g/3), CC BY 4.0
- [A Balanced Six-Region Dataset for Bangla Dialect Identification](https://data.mendeley.com/datasets/4gx4y95mn3/4), CC BY 4.0
- [bangladialect-ai](https://github.com/ekraislam/bangladialect-ai), MIT; only its BanglaDialecto rows

The model is released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): non-commercial use only, with credit, and derivatives under the same licence.
