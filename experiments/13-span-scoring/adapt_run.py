"""CPU cross-lingual transfer with the upper eight XLM-R blocks unfrozen."""
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(min(4, os.cpu_count() or 2))
os.environ["TOKENIZERS_PARALLELISM"] = "false"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.4.0",
                "sentencepiece", "protobuf"], check=True)
subprocess.run([
    sys.executable, "experiments/04-plm-indobert/plm_qa.py", "--device", "cpu",
    "--model-name", "deepset/xlm-roberta-large-squad2",
    "--revision", "dafe59921a75cdffc06ed3ad6e45c581b22b85cc",
    "--seed", "42", "--epochs", "4", "--unfreeze-last", "8", "--bucket-by-length",
    "--lr", "1.5e-5", "--batch-size", "8", "--grad-accum", "2", "--eval-batch-size", "16",
    "--run-name", "xlmr_large_squad2_adapt", "--save-checkpoint", "--out-dir", str(out / "adapt"),
    "--also-predict", "data/processed/official_val.jsonl",
], check=True)
