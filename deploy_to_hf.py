"""
Deploy SLM ke Hugging Face Hub
================================
Cara pakai:
    1. pip install huggingface_hub
    2. huggingface-cli login
    3. python deploy_to_hf.py
"""

import os
import sys
import shutil

try:
    from huggingface_hub import HfApi, create_repo
except ImportError:
    print("❌ pip install huggingface_hub")
    sys.exit(1)


def deploy():
    HF_USERNAME = "romizone"
    REPO_NAME = "slm-bahasa-id"
    REPO_ID = f"{HF_USERNAME}/{REPO_NAME}"
    OUTPUT_DIR = "./output_slm"
    DEPLOY_DIR = "./deploy_package"

    print(f"🚀 Deploy SLM ke https://huggingface.co/{REPO_ID}")
    print("=" * 60)

    if not os.path.exists(OUTPUT_DIR):
        print("❌ ./output_slm tidak ditemukan! Jalankan train.py dulu.")
        sys.exit(1)

    # Prepare
    if os.path.exists(DEPLOY_DIR):
        shutil.rmtree(DEPLOY_DIR)
    os.makedirs(DEPLOY_DIR)

    # Copy output files
    for f in os.listdir(OUTPUT_DIR):
        shutil.copy2(os.path.join(OUTPUT_DIR, f), os.path.join(DEPLOY_DIR, f))
        print(f"   ✅ {f}")

    # Copy source code
    for f in ["model.py", "generate.py", "train.py"]:
        if os.path.exists(f):
            shutil.copy2(f, os.path.join(DEPLOY_DIR, f))
            print(f"   ✅ {f}")

    # Copy BPE tokenizer source
    bpe_src = os.path.join("..", "bpe-tokenizer-id", "bpe_tokenizer.py")
    if os.path.exists(bpe_src):
        shutil.copy2(bpe_src, os.path.join(DEPLOY_DIR, "bpe_tokenizer.py"))
        print(f"   ✅ bpe_tokenizer.py")

    # Upload
    api = HfApi()
    try:
        create_repo(REPO_ID, repo_type="model", exist_ok=True, private=False)
        api.upload_folder(folder_path=DEPLOY_DIR, repo_id=REPO_ID,
                          repo_type="model", commit_message="Upload SLM Bahasa Indonesia")
        print(f"\n🎉 Live: https://huggingface.co/{REPO_ID}")
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)

    shutil.rmtree(DEPLOY_DIR)


if __name__ == "__main__":
    deploy()
