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
আমি ভাত খাব                  →  আই ভাত খাইতাম
তুমি কোথায় যাচ্ছ?             →  তুই কই যাইতাছস?
আমার বাবা বাজারে গিয়েছেন      →  আর বাহ বাজারে গেছে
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
| | | This model | 54.0 | 22.7 | 5.1% |
| Noakhali | 442 | Copy the input unchanged | 44.9 | 9.5 | 0.7% |
| | | This model | 61.0 | 26.8 | 4.3% |

By dataset, Rangpur chrF is 68.3 on BhashaRup, 43.8 on Dwadash and 37.4 on BanglaRegionalTextCorpus. The last two have looser, noisier reference translations. Noakhali chrF is 62.6 on BhashaRup and 59.5 on Dwadash.

### In the browser

The `onnx/` folder holds an 8-bit version (265 MB) for [transformers.js](https://huggingface.co/docs/transformers.js), which is what the demo runs. With greedy decoding it scores chrF 53.0, BLEU 20.8 on the Rangpur test set, against 54.0 and 22.7 for the full model with beam search; on Noakhali, 60.0 and 24.9 against 61.0 and 26.8. Load it with `dtype: "q8"`.

## Limitations

- Only Rangpur and Noakhali were measured. The other 12 dialects (Barishal, Chittagong, Jashore, Khulna, Kishoreganj, Mymensingh, Narail, Narsingdi, Pabna, Rajshahi, Sylhet, Tangail) were in the training data but are untested.
- It was trained on short everyday sentences, up to 96 tokens. Split longer text into sentences first.
- Dialect spelling is not standardised, and the output has not been reviewed by native speakers of either dialect.

## Training

8 epochs on 48,599 pairs across 14 dialects, batch size 32, learning rate 3e-4, label smoothing 0.1, on one T4 GPU (about 2 h 10 min). The best epoch was picked by chrF on the Rangpur validation set (55.7).

## Credits and licence

- Base model: [BanglaT5](https://huggingface.co/csebuetnlp/banglat5), BUET CSE NLP Group, CC BY-NC-SA 4.0
- [BhashaRup](https://data.mendeley.com/datasets/5h5vkhm9n5/2), CC BY 4.0
- [Dwadash](https://data.mendeley.com/datasets/v9cf66fk2t/4), CC BY-NC-SA 4.0
- [BanglaRegionalTextCorpus](https://data.mendeley.com/datasets/92r62h4k5k/4), CC BY 4.0

Because the base model and Dwadash are non-commercial and share-alike, this model is released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): non-commercial use only, with credit, and derivatives under the same licence.
