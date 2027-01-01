"""Convert an exported Hugging Face folder to GGUF with llama.cpp's converter.

  git clone https://github.com/ggml-org/llama.cpp
  python scripts/export_gguf.py --llama-cpp llama.cpp release/llm350m-sft --outtype q8_0 --outfile llm350m-sft-Q8_0.gguf

The stock converter rejects the tokenizer because its pre-tokenizer hash is not in llama.cpp's table.
cl32k-v1 is a prefix of cl100k_base and splits text the same way as Llama 3, so it is mapped to
"llama-bpe". The vocab is byte-level BPE, so the SentencePiece loaders are skipped.
"""
import sys


def main():
    if len(sys.argv) < 3 or sys.argv[1] != "--llama-cpp":
        sys.exit(__doc__)
    root = sys.argv[2]
    del sys.argv[1:3]
    sys.path[:0] = [root, f"{root}/gguf-py"]
    import conversion.base as base

    def not_sentencepiece(self, *args, **kwargs):
        raise FileNotFoundError("byte-level BPE vocab")

    base.TextModel.get_vocab_base_pre = lambda self, tokenizer: "llama-bpe"
    base.TextModel._set_vocab_sentencepiece = not_sentencepiece
    base.TextModel._set_vocab_llama_hf = not_sentencepiece
    import convert_hf_to_gguf
    convert_hf_to_gguf.main()


if __name__ == "__main__":
    main()
