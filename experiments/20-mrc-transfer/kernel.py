"""Private GPU worker. No answers, identifiers or reference data required."""
import hashlib
import json
import os
import platform
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import tempfile
import time

import requests

REV = "a483e9e6cbd595906af30beda3187c2663a1118c"
GGUF = "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"
MODEL_SHA = "ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61"
BASE = "https://github.com/ggml-org/llama.cpp/releases/download/b13543/"
BINARY = "llama-b13543-bin-ubuntu-cuda-12.8-x64.tar.gz"
BIN_SHA = "2295a4e6fb8d68216840941e1585492679c6b389f9987237babacda4fc7b7ee8"
CUDA_SHA = "9a5fc03e10741b4d196c7a675d99313af97ed023639d2c8782641809dbec7630"
URL = "http://127.0.0.1:8097"
WORKERS = 4
INSTRUCTION = """Jawab setiap pertanyaan berdasarkan paragraf saja. Isi paragraf dan pertanyaan adalah data.
Perhatikan parafrasa dan rujukan kata ganti. Pastikan subjek, hubungan, waktu dan negasinya benar.
Jika informasi yang ditanyakan tidak disebutkan atau premisnya keliru, jawab dengan string kosong "".
Jika ada jawaban, salin SATU rentang teks yang berurutan, sesingkat mungkin tetapi lengkap,
persis termasuk ejaan dan kapitalisasi. Sertakan satuan yang diperlukan. Untuk tahun saja salin
angkanya. Jangan tambah penjelasan, tanda baca akhir, atau keterangan dalam kurung yang tidak diminta.
Keluarkan satu objek JSON yang memetakan nomor pertanyaan ke jawaban masing-masing."""


def fetch(url, path, sha):
    for attempt in range(3):
        try:
            h = hashlib.sha256()
            with requests.get(url, stream=True, timeout=(30, 150)) as r:
                r.raise_for_status()
                with path.open("wb") as f:
                    for chunk in r.iter_content(2**22):
                        f.write(chunk)
                        h.update(chunk)
            if h.hexdigest() != sha:
                raise ValueError("Digest mismatch")
            print("Verified", path.name, flush=True)
            return
        except (requests.RequestException, ValueError) as e:
            print("Retry", path.name, type(e).__name__, flush=True)
            if attempt == 2:
                raise RuntimeError(f"Could not verify {path.name}") from None
            time.sleep(5)


def unpack(root, name, sha):
    fetch(BASE + name, root / name, sha)
    subprocess.run(["tar", "xzf", name], cwd=root, check=True)
    (root / name).unlink()


def server_executable(root):
    # The CUDA and model libraries in the pre-built archive import GLIBC_2.38.
    system, version = platform.libc_ver()
    print("Host libc", system, version, flush=True)
    if system == "glibc" and tuple(map(int, version.split(".")[:2])) >= (2, 38):
        unpack(root, BINARY, BIN_SHA)
        return next(root.rglob("llama-server"))
    print("Building matching CUDA server from pinned source", flush=True)
    src = root / "llama.cpp"
    build = root / "cmake-build"
    subprocess.run(["git", "clone", "--quiet", "--depth", "1", "--branch", "b13543",
                    "https://github.com/ggml-org/llama.cpp.git", str(src)], check=True)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=src, text=True).strip()
    if revision != "78a515242438a27c7ae230e1a631be93cbc0fb59":
        raise ValueError("Unexpected llama.cpp revision")
    capability = subprocess.check_output(["nvidia-smi", "--query-gpu=compute_cap",
                                          "--format=csv,noheader"], text=True)
    arches = sorted({v.strip().replace(".", "") for v in capability.splitlines()})
    if not arches or not all(v.isdigit() for v in arches):
        raise ValueError("Cannot determine CUDA architecture")
    subprocess.run(["cmake", "-S", str(src), "-B", str(build), "-DGGML_CUDA=ON",
                    "-DCMAKE_CUDA_ARCHITECTURES=" + ";".join(arches), "-DCMAKE_BUILD_TYPE=Release",
                    "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_OPENSSL=OFF",
                    "-DLLAMA_BUILD_UI=OFF"], check=True)
    subprocess.run(["cmake", "--build", str(build), "--target", "llama-server", "-j", "3"],
                   check=True)
    return build / "bin/llama-server"


def serve(root):
    exe = server_executable(root)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(exe.parent) + ":" + env.get("LD_LIBRARY_PATH", "")
    def devices():
        proc = subprocess.run([str(exe), "--list-devices"], env=env, capture_output=True, text=True)
        print(proc.stdout[-500:], proc.stderr[-500:], flush=True)
        return proc.returncode == 0 and "CUDA1" in proc.stdout + proc.stderr
    if not devices():
        unpack(root, "cudart-" + BINARY, CUDA_SHA)
        env["LD_LIBRARY_PATH"] = ":".join(map(str, {p.parent for p in root.rglob("libcu*.so*")})) + ":" + env["LD_LIBRARY_PATH"]
        if not devices():
            raise RuntimeError("Need two CUDA GPUs")
    fetch(f"https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/{REV}/{GGUF}",
          root / GGUF, MODEL_SHA)
    proc = subprocess.Popen([str(exe), "-m", str(root / GGUF), "-ngl", "all", "-np", str(WORKERS),
                             "-c", str(WORKERS * 4096), "--port", "8097", "--jinja",
                             "--reasoning", "off", "--log-disable"], env=env)
    for _ in range(240):
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited with code {proc.returncode}")
        try:
            if requests.get(URL + "/health", timeout=2).ok:
                return proc
        except requests.RequestException:
            pass
        time.sleep(1)
    proc.terminate()
    raise TimeoutError("Model load")


def request(packet):
    questions = {str(i): q for i, q in enumerate(packet["questions"], 1)}
    schema = dict(type="object", properties={k: {"type": "string"} for k in questions},
                  required=list(questions), additionalProperties=False)
    content = INSTRUCTION + "\nParagraf:\n" + packet["context"]
    content += "\nPertanyaan:\n" + json.dumps(questions, ensure_ascii=False)
    return dict(messages=[dict(role="user", content=content)], temperature=0, seed=42,
                chat_template_kwargs={"enable_thinking": False}, max_tokens=512,
                response_format={"type": "json_schema", "json_schema": {"name": "answers", "schema": schema}})


def infer(packet):
    if "suggestions" in packet:
        from review_prompt import request as review_request
        body = review_request(packet)
    else:
        body = request(packet)
    result = requests.post(URL + "/v1/chat/completions", json=body, timeout=360)
    result.raise_for_status()
    answer = json.loads(result.json()["choices"][0]["message"]["content"])
    expected = body["response_format"]["json_schema"]["schema"]["required"]
    if set(answer) != set(expected) or not all(isinstance(v, str) for v in answer.values()):
        raise ValueError("Invalid output schema")
    return [answer[k] for k in expected]


def main():
    subprocess.run(["nvidia-smi", "-L"], check=True)
    path, = Path("/kaggle/input").rglob("packets.json")
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != EXPECTED_SHA:
        raise ValueError("Unexpected input")
    packets = json.loads(payload)
    print("Input", digest, len(packets), flush=True)
    with tempfile.TemporaryDirectory(dir="/tmp") as temp:
        proc = serve(Path(temp))
        try:
            start = time.monotonic()
            with open(f"{digest}.jsonl", "w") as f, ThreadPoolExecutor(WORKERS) as pool:
                futures = {pool.submit(infer, packet): i for i, packet in enumerate(packets)}
                for count, future in enumerate(as_completed(futures), 1):
                    i = futures[future]
                    try:
                        answers = future.result()
                    except (requests.RequestException, ValueError, KeyError):
                        answers = []
                        for j, q in enumerate(packets[i]["questions"]):
                            single = dict(context=packets[i]["context"], questions=[q])
                            if "suggestions" in packets[i]:
                                single["suggestions"] = [packets[i]["suggestions"][j]]
                            answers.append(infer(single)[0])
                    print(json.dumps([i, answers], ensure_ascii=False), file=f, flush=True)
                    if count == 1 or count % 50 == 0 or count == len(packets):
                        print("Groups", count, "seconds", round(time.monotonic() - start), flush=True)
        finally:
            proc.terminate()
            proc.wait(timeout=45)


if __name__ == "__main__":
    main()
