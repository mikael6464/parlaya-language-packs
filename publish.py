"""Build independent, hash-checked packs from the upstream distributions."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile, subprocess, zipfile, tarfile, hashlib
from urllib.parse import urlsplit

root=Path("packs")
root.mkdir(exist_ok=True)
catalog={r.split()[0]:r.split()[1] for r in Path("catalog.tsv").read_text().splitlines()}
def make(key,entries):
    if key not in catalog:return
    file=root/(key+".part")
    with zipfile.ZipFile(file,"w") as dest:
        for n,data in sorted(entries):
            if n.startswith("/") or ".." in n.split("/"):raise ValueError(n)
            dest.writestr(zipfile.ZipInfo(n),data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
    with file.open("rb") as f:digest=hashlib.file_digest(f,"sha256").hexdigest()
    if digest!=catalog[key]:
        file.unlink();print("HASH DIFF",key,digest,flush=True);return
    file.rename(root/(digest+".zip"));print("VERIFIED",key,flush=True)

def build(item):
    key,url=item
    with tempfile.TemporaryDirectory() as work:
        path=Path(work)/"input"
        cp=subprocess.run(["curl","--proto","=https","--proto-redir","=https","-fsSL","--retry","2","--max-time","200","-o",str(path),url])
        if cp.returncode:print("UPSTREAM_ERROR",key,cp.returncode,flush=True);return
        if key.startswith("asr-"):
            with zipfile.ZipFile(path) as z:
                make(key,[(n.split("/",1)[1],z.read(n)) for n in z.namelist() if "/" in n and not n.endswith("/")])
        elif key=="whisper":make(key,[("model.bin",path.read_bytes())])
        else:
            with tarfile.open(path) as t:
                files={m.name.split("/",1)[1]:t.extractfile(m).read() for m in t if m.isfile() and "/" in m.name}
            if key=="kokoro":
                make("phonemes",[(n.removeprefix("espeak-ng-data/"),v) for n,v in files.items() if n.startswith("espeak-ng-data/")])
                make(key,[(n,v) for n,v in files.items() if n in {"model.int8.onnx","tokens.txt","README.md","LICENSE"} or n.startswith("dict/")])
                for loc in ["gb","us"]:
                    n="lexicon-"+loc+"-en.txt";make("lex-"+loc,[(n,files[n])])
                bank=files["voices.bin"];stride=510*256*4
                for k in catalog:
                    if k.startswith("speaker-"):
                        i=int(k.split("-")[1]);make(k,[("embedding.bin",bank[i*stride:(i+1)*stride])])
def safe(item):
    try:build(item)
    except Exception as e:print("SOURCE_ERROR",item[0],type(e).__name__,str(e)[:250],flush=True)
sherpa="https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/"
jobs=[("asr-"+k,"https://alphacephei.com/vosk/models/vosk-model-small-"+s+".zip") for k,s in {"en":"en-us-0.15","fr":"fr-0.22","de":"de-0.15","es":"es-0.42","it":"it-0.22"}.items()]
jobs += [("kokoro",sherpa+"kokoro-int8-multi-lang-v1_0.tar.bz2"),("whisper","https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base-q5_1.bin")]
with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(safe,jobs))
for k,h in catalog.items():
    if not (root/(h+".zip")).is_file():print("UNAVAILABLE",k,flush=True)
