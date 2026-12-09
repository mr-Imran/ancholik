"""Convert the trained model to 8-bit ONNX files that transformers.js can run in a browser.

    python hub/export_onnx.py            # writes models/banglat5-ancholik-onnx/

Run it in a separate environment, because the exporter needs transformers 4:

    pip install torch "optimum-onnx[onnxruntime]" sentencepiece

Two things to know:
- transformers 4 would tie the output layer to the embeddings and scale the decoder output, which
  this checkpoint (saved by transformers 5) does not do. The config is adjusted below before export.
- On Python 3.14, optimum 2.1 fails with "got multiple values for argument 'allow_new'". In
  optimum/exporters/base.py, change `self.NORMALIZED_CONFIG_CLASS(` to `type(self).NORMALIZED_CONFIG_CLASS(`.
"""
import json
import shutil
import tempfile
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic
from optimum.exporters.onnx import main_export

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "models" / "banglat5-ancholik"
OUT = ROOT / "models" / "banglat5-ancholik-onnx"


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        fixed, full = Path(tmp) / "model", Path(tmp) / "onnx"
        shutil.copytree(SRC, fixed)
        config = json.loads((fixed / "config.json").read_text())
        config["tie_word_embeddings"] = False
        config.pop("scale_decoder_outputs", None)
        (fixed / "config.json").write_text(json.dumps(config, indent=2))
        # The transformers 5 tokenizer config does not load in transformers 4; the exporter does not need it.
        (fixed / "tokenizer_config.json").unlink()

        main_export(str(fixed), output=full, task="text2text-generation-with-past")
        (OUT / "onnx").mkdir(parents=True, exist_ok=True)
        for name in ["encoder_model", "decoder_model_merged"]:
            target = OUT / "onnx" / f"{name}_quantized.onnx"
            quantize_dynamic(full / f"{name}.onnx", target, weight_type=QuantType.QInt8, per_channel=False,
                             reduce_range=False, extra_options=dict(EnableSubgraph=True, MatMulConstBOnly=True))
            print(f"{target.name}: {target.stat().st_size // 2**20} MB")


if __name__ == "__main__":
    main()
