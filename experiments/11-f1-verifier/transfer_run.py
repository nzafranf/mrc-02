"""CPU cross-lingual transfer with the upper six XLM-R blocks unfrozen."""
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(min(4, os.cpu_count() or 2))
os.environ["TOKENIZERS_PARALLELISM"] = "false"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.4.0",
                "sentencepiece", "protobuf"], check=True)
subprocess.run([
    sys.executable, "experiments/04-plm-indobert/plm_qa.py", "--device", "cpu",
    "--model-name", "deepset/xlm-roberta-base-squad2",
    "--revision", "a5fab9908c8d856e8c583fd41ba6d92444e46477",
    "--seed", "42", "--epochs", "3", "--unfreeze-last", "6", "--bucket-by-length",
    "--lr", "2e-5", "--batch-size", "8", "--grad-accum", "2", "--eval-batch-size", "16",
    "--run-name", "xlmr_squad2_transfer", "--save-checkpoint", "--out-dir", str(out / "transfer"),
    "--also-predict", "data/processed/official_val.jsonl",
], check=True)
