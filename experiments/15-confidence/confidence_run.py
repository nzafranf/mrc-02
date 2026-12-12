"""Only cache the two frozen readers on internal train. This process uses no labels."""
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(min(4, os.cpu_count() or 2))
os.environ["TOKENIZERS_PARALLELISM"] = "false"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.4.0",
                "sentencepiece", "protobuf"], check=True)
for reader in ("large", "zero"):
    subprocess.run([sys.executable, "experiments/13-span-scoring/extract.py", "--reader", reader,
                    "--splits", "train", "--out", str(out / "confidence" / reader)], check=True)
