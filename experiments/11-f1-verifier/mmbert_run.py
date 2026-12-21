"""Fine-tune a multilingual encoder on course train with a new QA head."""
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(min(4, os.cpu_count() or 2))
os.environ["TOKENIZERS_PARALLELISM"] = "false"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.4.0",
                "sentencepiece", "protobuf"], check=True)
subprocess.run([
    sys.executable, "experiments/04-plm-indobert/plm_qa.py", "--device", "cpu",
    "--model-name", "jhu-clsp/mmBERT-base",
    "--revision", "c5955035435e2bf121cde7f3c8863ef52ff35d82",
    "--seed", "42", "--epochs", "4", "--unfreeze-last", "16", "--bucket-by-length",
    "--lr", "3e-5", "--batch-size", "8", "--grad-accum", "2", "--eval-batch-size", "16",
    "--run-name", "mmbert_base", "--save-checkpoint", "--out-dir", str(out / "mmbert"),
    "--also-predict", "data/processed/official_val.jsonl",
], check=True)
