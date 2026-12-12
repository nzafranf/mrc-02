"""CPU feature extraction in a private Kaggle kernel. No test split is mounted."""
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(min(4, os.cpu_count() or 2))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.4.0",
                "sentencepiece", "protobuf"], check=True)
subprocess.run([sys.executable, "experiments/12-answerability-probe/probe_features.py",
                "--device", "cpu", "--out", str(out / "probe")], check=True)
