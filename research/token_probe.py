"""Offline tokenizer comparisons on the seven project modules and README only."""
import base64, hashlib, json, sys
from pathlib import Path
import tiktoken
from tiktoken_ext.openai_public import r50k_pat_str, ENDOFTEXT

ROOT = Path(__file__).resolve().parents[1]
def get_encodings(path):
    # Verify both tables against the hashes shipped in tiktoken_ext.openai_public.
    raw = Path(path).read_bytes()
    gpt = b''.join(raw.splitlines(keepends=True)[:50256])
    assert hashlib.sha256(raw).hexdigest() == '94b5ca7dff4d00767bc256fdd1b27e5b17361d7b8a5f968547f9f23eb70d2069'
    assert hashlib.sha256(gpt).hexdigest() == '306cd27f03c1a714eca7108e03d66b7dc042abe8c258b44c199a7ed9838dd930'
    ranks = {base64.b64decode(k): int(v) for k,v in (line.split() for line in raw.splitlines())}
    for name, size in [('r50k_base',50257), ('p50k_base',50281), ('prefix32k_spaces',32768), ('prefix16k_spaces',16384)]:
        if size >= 50257:
            r = {k:v for k,v in ranks.items() if v < size}
            end = 50256
        else:
            end = size - 1
            r = {k:v for k,v in ranks.items() if v < size - 25}
            for i in range(2,26):
                r[b' ' * i] = len(r)
        yield name,tiktoken.Encoding(name=name, pat_str=r50k_pat_str, mergeable_ranks=r,
                                     special_tokens={ENDOFTEXT:end}, explicit_n_vocab=size)
    if len(sys.argv)>2:
        raw=Path(sys.argv[2]).read_bytes()
        assert hashlib.sha256(raw).hexdigest()=='223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7'
        pattern=r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"""
        ranks = {base64.b64decode(k): int(v) for k,v in (line.split() for line in raw.splitlines())}
        for n in [16384,32768,49152]:
            name=f'cl_prefix_{n}'
            yield name,tiktoken.Encoding(name=name,pat_str=pattern,
                mergeable_ranks={k:v for k,v in ranks.items() if v<n-1},
                special_tokens={ENDOFTEXT:n-1},explicit_n_vocab=n)

def run(encs):
    files = [ROOT/'src'/(f+'.py') for f in ('model','data','train','prepare_data','modal_app','sample','hellaswag')]
    code = [f.read_text() for f in files]
    samples = {'python':code, 'README':[ (ROOT/'README.md').read_text() ]}
    samples.update({p.name:[s] for p,s in zip(files,code)})
    results={}
    for name, enc in encs:
        results[name]={'n_vocab':enc.n_vocab}
        for k, sections in samples.items():
            ids=[enc.encode_ordinary(t) for t in sections]
            assert [enc.decode(i) for i in ids] == sections
            results[name][k]=sum(map(len,ids))
    print(json.dumps(results,indent=2))

if __name__ == '__main__':
    run(get_encodings(sys.argv[1]) if len(sys.argv)>1 else
        ((k,tiktoken.get_encoding(k)) for k in ('r50k_base','p50k_base')))
