import torch

def get_device() -> torch.device:
    # CUDA 환경
    if torch.cuda.is_available():
        return torch.device("cuda")
    # MPS 환경 (Apple Silicon)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    # CPU 환경
    return torch.device("cpu")


if __name__ == "__main__":
    device = get_device()
    print(f"Using device: {device}")