import gc
import os
import time
from pathlib import Path

os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "60"
os.environ["HF_HUB_ETAG_TIMEOUT"] = "30"

from tqdm import tqdm
from huggingface_hub import snapshot_download
from faster_whisper import WhisperModel
from faster_whisper.utils import _MODELS

# ============================================================
# CONFIGURATION
# ============================================================

MODELS_LIST = [
    "small",
    "small.en",
    "medium",
    "medium.en",
]

# Main directory for storing downloaded models
DOWNLOAD_DIR = Path(r"D:\huggingface\faster-whisper")

# Download settings
MAX_ATTEMPTS = 3
RETRY_DELAY = 10
MAX_WORKERS = 2

# Model verification configuration
VERIFY_MODELS = True
VERIFY_DEVICE = "cpu"
VERIFY_COMPUTE_TYPE = "int8"

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def short_path(full_path: str) -> str:
    """Return a shortened path relative to the user's home directory."""
    try:
        path = Path(full_path)
        relative = path.relative_to(Path.home())
        return str(Path("~") / relative)
    except ValueError:
        return str(full_path)

def format_duration(seconds: float) -> str:
    """Format elapsed time into a readable format."""
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes}m {seconds}s"
    if minutes:
        return f"{minutes}m {seconds}s"
    return f"{seconds}s"

# ============================================================
# MODEL DOWNLOAD FUNCTION
# ============================================================

def download_faster_whisper_models(download_dir: str | Path = DOWNLOAD_DIR):

    download_dir = Path(download_dir)
    download_dir.mkdir(parents=True, exist_ok=True)
    total_models = len(MODELS_LIST)

    successful_models = []
    failed_models = []

    start_time = time.time()

    print("=" * 65)
    print("FASTER-WHISPER MODEL DOWNLOADER")
    print("=" * 65)
    print(f"Models: {total_models}")
    print(f"Storage: {download_dir}")
    print(f"Maximum attempts: {MAX_ATTEMPTS}")
    print(f"Download workers: {MAX_WORKERS}")
    print("=" * 65)

    for index, size in enumerate(MODELS_LIST, start=1):
        repo_id = _MODELS[size]
        model_dir = download_dir / size

        tqdm.write(f"\n[{index}/{total_models}] {size} ({repo_id})")

        model_success = False

        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                tqdm.write(f"  Attempt {attempt}/{MAX_ATTEMPTS}")

                download_start = time.time()

                # Download model
                local_path = snapshot_download(
                    repo_id=repo_id,
                    local_dir=str(model_dir),
                    tqdm_class=tqdm, # type: ignore
                    max_workers=MAX_WORKERS)

                download_duration = time.time() - download_start

                tqdm.write(f"  Download completed: "
                    f"{format_duration(download_duration)}")

                tqdm.write(f"  Location: {short_path(local_path)}")

                # Verify model loading
                if VERIFY_MODELS:
                    tqdm.write("  Verifying model...")
                    verify_start = time.time()

                    model = WhisperModel(
                        str(local_path),
                        device=VERIFY_DEVICE,
                        compute_type=VERIFY_COMPUTE_TYPE)
                    del model
                    gc.collect()

                    verify_duration = time.time() - verify_start

                    tqdm.write(
                        f"  Verification successful "
                        f"({format_duration(verify_duration)})")

                successful_models.append(size)
                model_success = True
                break

            except Exception as error:
                tqdm.write(f"  Attempt {attempt} failed: {error}")

                gc.collect()

                if attempt < MAX_ATTEMPTS:
                    delay = RETRY_DELAY * attempt
                    tqdm.write(f"  Retrying in {delay} seconds...")

                    time.sleep(delay)

        if not model_success:
            failed_models.append(size)
            tqdm.write(f"   Model failed: {size}")

    # FINAL SUMMARY
    total_duration = time.time() - start_time

    print("\n" + "=" * 65)
    print("DOWNLOAD SUMMARY")
    print("=" * 65)

    print(f"Total models: {total_models}")
    print(f"Successful: {len(successful_models)}")
    print(f"Failed: {len(failed_models)}")

    if successful_models:
        print("\nSuccessful models:")
        for model in successful_models:
            print(f"        {model}")

    if failed_models:
        print("\nFailed models:")
        for model in failed_models:
            print(f"        {model}")

    print(f"\nTotal time: {format_duration(total_duration)}")
    print(f"Storage: {download_dir}")
    print("=" * 65)

# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    download_faster_whisper_models(download_dir=DOWNLOAD_DIR)