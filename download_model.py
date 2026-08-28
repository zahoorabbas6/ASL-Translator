from huggingface_hub import snapshot_download

MODEL_REPO = "nocontextdoruk/asl-landmark-mlp"

print("Downloading ASL pretrained model...")

path = snapshot_download(
    repo_id=MODEL_REPO,
    local_dir="models/asl_model"
)

print()
print("Model downloaded successfully.")
print("Location:")
print(path)