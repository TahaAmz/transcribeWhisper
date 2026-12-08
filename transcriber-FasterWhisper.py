import gc
from pickle import NONE
from tqdm import tqdm
import subprocess
from pathlib import Path
from faster_whisper import WhisperModel

# ============================================================
# CONFIGURATION
# ============================================================

# ==== Directories ====
ROOT_DIR = Path(__file__).resolve().parent
SOUNDS_DIR = ROOT_DIR / "sounds"
VIDEOS_DIR = ROOT_DIR / "videos"
TRANSCRIPTS_DIR = ROOT_DIR / "transcribes"

# ==== Whisper model configuration ====
MODEL_SIZE = "medium"    # "small", "small.en", "medium", "medium.en"
MODELS_DIR = Path(r"D:\huggingface\faster-whisper")

# ==== Timestamp selection ====
SHOW_TIMESTAMPS = False

# ==== Inference configuration ====
DEVICE = "cuda"
COMPUTE_TYPE = "float16"    # "int8_float16"

# ==== Transcription configuration ====
BEAM_SIZE = 5   # 8
NO_SPEECH_THRESHOLD = 0.8
VAD_FILTER = False
LANGUAGE = "fa"  # None = automatic language detection
                 # "en" = English
                 # "fa" = Persian

# File handling and Formats
OVERWRITE_AUDIO = False
OVERWRITE_TRANSCRIPTS = False

AUDIO_EXTENSIONS = {".mka", ".wav", ".mp3", ".m4a", ".flac", ".ogg",
                    ".opus", ".wma", ".aac", ".mp2", ".aiff", ".aif"}

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".wmv",".flv",
                    ".webm", ".mpeg", ".mpg", ".m4v", ".ts", ".3gp"}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def format_timestamp(seconds: float) -> str:
    """Format seconds into a readable timestamp."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    remaining_seconds = seconds % 60
    parts = []
    if hours > 0:
        parts.append(f"{hours}h")
    if minutes > 0:
        parts.append(f"{minutes}m")
    parts.append(f"{remaining_seconds:.2f}s")
    return " ".join(parts)

def get_model_path() -> Path:
    """Return the local model directory."""
    return MODELS_DIR / MODEL_SIZE

def create_directories():
    """Create project directories if they do not exist."""
    for directory in (SOUNDS_DIR, VIDEOS_DIR, TRANSCRIPTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

def find_files(directory: Path, extensions: set) -> list:
    """Find supported files in a directory."""
    return sorted(
        file for file in directory.iterdir()
        if file.is_file()
        and file.suffix.lower() in extensions)

# ============================================================
# VIDEO AUDIO EXTRACTION
# ============================================================

def extract_audio(video_file: Path) -> Path | None:
    """Extract audio from a video using FFmpeg."""
    audio_file = SOUNDS_DIR / f"{video_file.stem}.mka"

    if audio_file.exists() and not OVERWRITE_AUDIO:
        print(f"Audio already exists, skipping extraction: "
              f"{audio_file.name}")
        return audio_file
    
    print(f"\nExtracting audio: {video_file.name}")

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-y",
        "-i", str(video_file),
        "-map", "0:a:0",
        "-vn",
        "-c:a", "copy",
        str(audio_file)]
    try:
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True)
        print(f"Audio extracted successfully: {audio_file.name}")
        return audio_file
    
    except subprocess.CalledProcessError as error:
        print("Audio stream copying failed.")
        print("Trying WAV conversion as a fallback...")
        if audio_file.exists():
            audio_file.unlink()
        
        audio_file = SOUNDS_DIR / f"{video_file.stem}.wav"
        fallback_command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-y",
            "-i", str(video_file),
            "-map", "0:a:0",
            "-vn",
            "-c:a", "pcm_s16le",
            "-ar", "16000",
            "-ac", "1",
            str(audio_file)]

        try:
            subprocess.run(
                fallback_command,
                check=True,
                capture_output=True,
                text=True)
            print(f"WAV fallback successful: {audio_file.name}")
            return audio_file

        except FileNotFoundError:
            print("ERROR: FFmpeg was not found.")
            print("Make sure FFmpeg is installed and available in PATH.")
            return None

        except subprocess.CalledProcessError as fallback_error:
            print(f"ERROR extracting {video_file.name}:")
            print("Original extraction error:")
            print(error.stderr.strip())
            print("\nWAV fallback error:")
            print(fallback_error.stderr.strip())
            if audio_file.exists():
                audio_file.unlink()
            return None

def process_videos():
    """Extract audio from all supported videos."""
    video_files = find_files(VIDEOS_DIR, VIDEO_EXTENSIONS)

    print("\n" + "=" * 65)
    print("VIDEO AUDIO EXTRACTION")
    print("=" * 65)

    if not video_files:
        print("No video files found.")
        return
    print(f"Video files found: {len(video_files)}")

    successful = 0
    failed = 0

    for index, video_file in enumerate(video_files, start=1):
        print(f"\n[{index}/{len(video_files)}] "
              f"{video_file.name}")
        result = extract_audio(video_file)
        if result is not None:
            successful += 1
        else:
            failed += 1

    print("\nExtraction summary:")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")


# ============================================================
# TRANSCRIPTION
# ============================================================

def transcribe(model: WhisperModel, audio_file: Path) -> bool:
    """Transcribe one audio file and save its output."""

    transcript_file = TRANSCRIPTS_DIR / f"{audio_file.stem}.txt"

    if transcript_file.exists() and not OVERWRITE_TRANSCRIPTS:
        print(f"Transcription already exists, skipping: {audio_file.name}")
        return True

    print(f"\nTranscribing: {audio_file.name}")

    try:
        segments, info = model.transcribe(
            str(audio_file),
            beam_size=BEAM_SIZE,
            language=LANGUAGE,
            no_speech_threshold=NO_SPEECH_THRESHOLD,
            vad_filter=VAD_FILTER,
            condition_on_previous_text=True)

        temporary_file = transcript_file.with_suffix(".tmp")
        segment_count = 0

        with temporary_file.open("w", encoding="utf-8") as output:
            for segment in tqdm(
            segments,
            desc="Transcribing",
            unit="segment",
            dynamic_ncols=True):
                clean_text = segment.text.strip()
                if SHOW_TIMESTAMPS:
                    start_time = format_timestamp(segment.start)
                    end_time = format_timestamp(segment.end)
                    output.write(f"[{start_time} -> {end_time}] {clean_text}\n")
                else:
                    output.write(clean_text + "\n")
                segment_count += 1

        temporary_file.replace(transcript_file)
        print(f"Duration: {format_timestamp(info.duration)}")
        print(f"Detected language: {info.language} "
              f"(probability: {info.language_probability:.2f})")
        print(f"Segments: {segment_count}")
        print(f"Saved: {transcript_file.name}")
        return True

    except Exception as error:
        print(f"ERROR transcribing {audio_file.name}: {error}")
        return False

def process_audio_files(model: WhisperModel):
    """Transcribe all supported audio files in sounds/."""

    audio_files = find_files(SOUNDS_DIR, AUDIO_EXTENSIONS)

    print("\n" + "=" * 65)
    print("AUDIO TRANSCRIPTION")
    print("=" * 65)

    if not audio_files:
        print("No audio files found.")
        return

    print(f"Audio files found: {len(audio_files)}")

    successful = 0
    failed = 0

    for index, audio_file in enumerate(audio_files, start=1):

        print(f"\n[{index}/{len(audio_files)}]")

        if transcribe(model, audio_file):
            successful += 1
        else:
            failed += 1

    print("\nTranscription summary:")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")

# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("FASTER-WHISPER AUDIO TRANSCRIPTION")
    print("=" * 65)

    create_directories()

    model_path = get_model_path()

    if not model_path.exists():
        print(f"ERROR: Model directory not found:\n{model_path}")
        return

    # Step 1: Extract audio from videos.
    process_videos()

    # Step 2: Load Whisper model once.
    print("\n" + "=" * 65)
    print("LOADING WHISPER MODEL")
    print("=" * 65)

    print(f"Model: {MODEL_SIZE}")
    print(f"Location: {model_path}")
    print(f"Device: {DEVICE}")
    print(f"Compute type: {COMPUTE_TYPE}")

    model = None

    try:
        model = WhisperModel(
            str(model_path),
            device=DEVICE,
            compute_type=COMPUTE_TYPE)

        print("\nModel loaded successfully.")

        # Step 3: Transcribe all audio files.
        process_audio_files(model)

    except Exception as error:
        print(f"\nERROR: {error}")

    finally:
        if model is not None:
            del model
        gc.collect()

    print("\n" + "=" * 65)
    print("PROCESSING COMPLETED")
    print("=" * 65)

    print(f"Audio directory: {SOUNDS_DIR}")
    print(f"Video directory: {VIDEOS_DIR}")
    print(f"Output directory: {TRANSCRIPTS_DIR}")

if __name__ == "__main__":
    main()
