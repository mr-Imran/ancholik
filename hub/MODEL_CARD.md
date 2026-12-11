---
language:
  - bn
license: cc-by-nc-sa-4.0
base_model: csebuetnlp/banglat5
pipeline_tag: translation
library_name: transformers
tags:
  - bangla
  - bengali
  - dialect
  - rangpuri
  - noakhali
  - text2text-generation
metrics:
  - chrf
  - bleu
---

# banglat5-ancholik

Translates শুদ্ধ (standard) Bangla into আঞ্চলিক (regional) Bangla dialects. It is [BanglaT5](https://huggingface.co/csebuetnlp/banglat5) fine-tuned on sentence pairs, with the dialect named in a prefix on the input. It was tuned for **Rangpur (রংপুরী)** and has been measured on Rangpur and **Noakhali (নোয়াখালী)**.

```
রংপুর (Rangpur)
আমি ভাত খাব                  →  মুই ভাত খাইম
তুমি কোথায় যাচ্ছ?             →  তুই কোটে যাইস
আমার বাবা বাজারে গিয়েছেন      →  মোর বাপ বাজারত গেইছে

নোয়াখালী (Noakhali)
আমি ভাত খাব                  →  অ্যাঁই ভাত খাইয়ুম
তুমি কোথায় যাচ্ছ?             →  তুই কোনাই যাইতাছস?
আমার বাবা বাজারে গিয়েছেন      →  আর বাপ বাজারে গেছে
```

Try it in the browser: [__SPACE_REPO__](https://huggingface.co/spaces/__SPACE_REPO__)

## How to use

```
pip install torch "transformers>=5" sentencepiece "protobuf>=7.36.1" git+https://github.com/csebuetnlp/normalizer
```

Use transformers 5 or newer. Version 4 loads the weights without an error but ties the output layer to the embeddings, which this checkpoint does not do, and produces nonsense.

```python
from normalizer import normalize
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

name = "__MODEL_REPO__"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForSeq2SeqLM.from_pretrained(name)

text = "রংপুর: " + normalize("আমি ভাত খাব")
ids = model.generate(**tok(text, return_tensors="pt"), max_length=96, num_beams=4)
print(tok.decode(ids[0], skip_special_tokens=True))   # মুই ভাত খাইম
```

The input must be one sentence, passed through the csebuetnlp `normalizer`, and start with the dialect's Bangla name and a colon. The prefixes are listed in `ancholik.json`; for Noakhali it is `নোয়াখালী: `.

## Results

Scores on held-out test pairs. No test source sentence appears in training in any dialect.

| Dialect | Test pairs | | chrF | BLEU | Exact match |
|---|---|---|---|---|---|
| Rangpur | 533 | Copy the input unchanged | 41.3 | 10.2 | 0.8% |
| | | This model | 54.8 | 23.4 | 5.4% |
| Noakhali | 442 | Copy the input unchanged | 44.9 | 9.5 | 0.7% |
| | | This model | 60.3 | 24.8 | 4.3% |

By dataset, Rangpur chrF is 69.0 on BhashaRup, 43.9 on Dwadash and 39.4 on BanglaRegionalTextCorpus. The last two have looser, noisier reference translations. Noakhali chrF is 59.1 on BhashaRup and 61.5 on Dwadash.

### In the browser

The `onnx/` folder holds an 8-bit version (265 MB) for [transformers.js](https://huggingface.co/docs/transformers.js), which is what the demo runs. With greedy decoding it scores chrF 53.6, BLEU 22.5 on the Rangpur test set, against 54.8 and 23.4 for the full model with beam search; on Noakhali, 59.9 and 24.5 against 60.3 and 24.8. Load it with `dtype: "q8"`.

## Limitations

- Only Rangpur and Noakhali were measured. The other 14 dialects (Barishal, Bogura, Chittagong, Cumilla, Jashore, Khulna, Kishoreganj, Mymensingh, Narail, Narsingdi, Pabna, Rajshahi, Sylhet, Tangail) were in the training data but are untested.
- It was trained on short everyday sentences, up to 96 tokens. Split longer text into sentences first.
- Dialect spelling is not standardised, and the output has not been reviewed by native speakers of either dialect.

## Training

8 epochs on 91,224 pairs across 16 dialects, batch size 32, learning rate 3e-4, label smoothing 0.1, on one T4 GPU (about 3 h 30 min). The best epoch was picked by chrF on the Rangpur validation set (56.9).

This is the second version. The first was trained on 48,599 pairs from BhashaRup, Dwadash and BanglaRegionalTextCorpus only, and scored chrF 54.0 on Rangpur and 61.0 on Noakhali. The seven datasets added since then are mostly Chittagong and Sylhet; they add training pairs only, so the test sets are the same.

## Credits and licence

- Base model: [BanglaT5](https://huggingface.co/csebuetnlp/banglat5), BUET CSE NLP Group, CC BY-NC-SA 4.0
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

Because the base model and Dwadash are non-commercial and share-alike, this model is released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): non-commercial use only, with credit, and derivatives under the same licence.
