# Selection is exclusively on dev. Predict official_val once after loading the best epoch.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.4.0",
                "sentencepiece", "protobuf"], check=True)
subprocess.run([
    sys.executable, "experiments/04-plm-indobert/plm_qa.py", "--device", "cuda", "--fp16",
    "--model-name", "FacebookAI/xlm-roberta-large", "--seed", "42", "--epochs", "3",
    "--lr", "1.5e-5", "--batch-size", "8", "--grad-accum", "2", "--eval-batch-size", "16",
    "--run-name", "xlmr_dev42", "--save-checkpoint", "--out-dir", str(out / "xlmr"),
    "--also-predict", "data/processed/official_val.jsonl",
], check=True)
