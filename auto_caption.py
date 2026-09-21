#!/usr/bin/env python3
r"""
YouTube Shorts Auto-Caption Generator
=========================================
Automatically generates word-by-word highlighted captions (like YouTube Shorts / TikTok)
using Whisper AI for speech recognition and FFmpeg for subtitle burn-in.

Style: Bold uppercase text with green highlight on the current word,
       thick black outline for readability, positioned at bottom center.

Usage:
    python auto_caption.py "C:\path\to\video.mp4"
    python auto_caption.py "C:\path\to\video.mp4" --model large-v3 --words-per-chunk 3
    python auto_caption.py "C:\path\to\video.mp4" --highlight-color green --font "Impact"
"""

import os
import sys
import io
import subprocess
import argparse
import json
import re
from typing import List, Dict, Any, Tuple

# ═══════════════════════════════════════════════════════════════════════════════
# Configuration Defaults
# ═══════════════════════════════════════════════════════════════════════════════

# Video resolution (9:16 for Shorts)
PLAY_RES_X = 1080
PLAY_RES_Y = 1920

# Subtitle visual settings
DEFAULT_WORDS_PER_CHUNK = 3      # Reference videos show 2-4 words, mostly 3
DEFAULT_FONT_NAME = "Arial Black"
DEFAULT_FONT_SIZE = 120           # 70% of 171
DEFAULT_OUTLINE_WIDTH = 7         # Thick black outline for readability
DEFAULT_MARGIN_V = 416            # Moved down by 7% of screen height (550 - 134)

# ASS Colors in &HAABBGGRR& format (note: reversed from HTML RGB)
COLOR_MAP = {
    "green":   "&H0000FF66&",  # Lime green matching reference (#66FF00)
    "yellow":  "&H0000FFFF&",  # Bright yellow (#FFFF00)
    "cyan":    "&H00FFFF00&",  # Cyan (#00FFFF)
    "red":     "&H000000FF&",  # Red (#FF0000)
    "orange":  "&H000080FF&",  # Orange (#FF8000)
    "pink":    "&H00CB00FF&",  # Hot pink (#FF00CB)
    "white":   "&H00FFFFFF&",  # White
}
DEFAULT_HIGHLIGHT_COLOR = "green"
PRIMARY_COLOR = "&H00FFFFFF&"    # White text
OUTLINE_COLOR = "&H00000000&"    # Black outline
SHADOW_COLOR  = "&H96000000&"    # Dark shadow (slightly visible)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Transcription with Whisper AI
# ═══════════════════════════════════════════════════════════════════════════════

def transcribe_video(video_path: str, model_size: str = "medium", language: str = "es") -> List[Dict[str, Any]]:
    """
    Transcribes video audio and returns word-level timestamps.
    Tries faster-whisper first, falls back to openai-whisper.
    """
    words = []

    # ── Try faster-whisper first ──
    try:
        from faster_whisper import WhisperModel
        print(f"  ✦ Using faster-whisper ({model_size})...")
        
        # Try GPU first, fallback to CPU
        try:
            model = WhisperModel(model_size, device="cuda", compute_type="float16")
            print("  ✦ GPU (CUDA) acceleration enabled")
        except Exception:
            model = WhisperModel(model_size, device="cpu", compute_type="int8")
            print("  ✦ Running on CPU (this may take a while for long videos)")
        
        segments, info = model.transcribe(
            video_path,
            language=language,
            word_timestamps=True,
            vad_filter=True,
            initial_prompt="Subtítulos en español para video corto."
        )
        
        for segment in segments:
            if segment.words:
                for w in segment.words:
                    clean = w.word.strip()
                    if clean:
                        words.append({
                            "word": clean.upper(),
                            "start": round(w.start, 3),
                            "end": round(w.end, 3),
                        })
        
        print(f"  ✦ Extracted {len(words)} words from audio")
        return words
        
    except ImportError:
        pass
    
    # ── Fallback to openai-whisper ──
    try:
        import whisper
        print(f"  ✦ Using openai-whisper ({model_size})...")
        
        model = whisper.load_model(model_size)
        result = model.transcribe(
            video_path,
            language=language,
            word_timestamps=True,
            initial_prompt="Transcripción precisa en español."
        )
        
        for segment in result.get("segments", []):
            for w in segment.get("words", []):
                clean = w.get("word", "").strip()
                if clean:
                    words.append({
                        "word": clean.upper(),
                        "start": round(w["start"], 3),
                        "end": round(w["end"], 3),
                    })
        
        print(f"  ✦ Extracted {len(words)} words from audio")
        return words
        
    except ImportError:
        print("\n  ❌ ERROR: Neither faster-whisper nor openai-whisper is installed.")
        print("  Install one of them:")
        print("    pip install faster-whisper")
        print("    pip install openai-whisper")
        sys.exit(1)


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Word Chunking
# ═══════════════════════════════════════════════════════════════════════════════

def chunk_words(
    words: List[Dict[str, Any]], 
    max_line_chars: int = 16,
    target_words_per_chunk: int = 3,
    pause_threshold: float = 0.6
) -> List[List[Dict[str, Any]]]:
    """
    Groups words into display chunks that fit on a single line.
    Uses character count to estimate line width dynamically,
    so short words can group 3-4 together while long words may only be 1-2.
    """
    chunks = []
    current_chunk = []
    current_chars = 0
    
    for i, word in enumerate(words):
        word_len = len(word["word"])
        # +1 for space separator (except first word)
        new_chars = current_chars + word_len + (1 if current_chunk else 0)
        
        # Check if adding this word would exceed the line width limit
        if current_chunk and new_chars > max_line_chars:
            # The new word is too long to fit with the others, so start a new chunk
            chunks.append(current_chunk)
            current_chunk = [word]
            current_chars = word_len
        else:
            current_chunk.append(word)
            current_chars = new_chars
            
            # Check if this word ends a sentence
            has_punctuation = any(p in word["word"] for p in [".", "?", "!"])
            
            # If we reached our target word count OR the sentence ends, complete the chunk
            if len(current_chunk) >= target_words_per_chunk or has_punctuation:
                chunks.append(current_chunk)
                current_chunk = []
                current_chars = 0
        
        # Also split on significant audio pauses
        has_pause = (
            i < len(words) - 1 and 
            (words[i + 1]["start"] - word["end"]) > pause_threshold
        )
        if has_pause and current_chunk:
            chunks.append(current_chunk)
            current_chunk = []
            current_chars = 0
    
    if current_chunk:
        chunks.append(current_chunk)
    
    return chunks


# ═══════════════════════════════════════════════════════════════════════════════
# 3. ASS Subtitle Generation
# ═══════════════════════════════════════════════════════════════════════════════

def format_ass_time(seconds: float) -> str:
    """Converts seconds to ASS timestamp format: H:MM:SS.cs"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def detect_video_resolution(video_path: str) -> Tuple[int, int]:
    """Detects video resolution using ffprobe."""
    try:
        cmd = [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_streams", 
            "-select_streams", "v:0",
            video_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            data = json.loads(result.stdout)
            stream = data.get("streams", [{}])[0]
            w = int(stream.get("width", PLAY_RES_X))
            h = int(stream.get("height", PLAY_RES_Y))
            return w, h
    except Exception:
        pass
    return PLAY_RES_X, PLAY_RES_Y


def generate_ass_file(
    words: List[Dict[str, Any]], 
    output_path: str,
    video_path: str = None,
    font_name: str = DEFAULT_FONT_NAME,
    font_size: int = DEFAULT_FONT_SIZE,
    highlight_color_name: str = DEFAULT_HIGHLIGHT_COLOR,
    outline_width: int = DEFAULT_OUTLINE_WIDTH,
    margin_v: int = DEFAULT_MARGIN_V,
    words_per_chunk: int = DEFAULT_WORDS_PER_CHUNK,
):
    """Creates an ASS subtitle file with word-by-word highlight animation."""
    
    # Detect video resolution
    if video_path:
        res_x, res_y = detect_video_resolution(video_path)
    else:
        res_x, res_y = PLAY_RES_X, PLAY_RES_Y
    
    # Scale font and margins relative to resolution
    scale_factor = res_y / 1920
    scaled_font = int(font_size * scale_factor)
    scaled_outline = int(outline_width * scale_factor)
    scaled_margin = int(margin_v * scale_factor)
    
    # Resolve highlight color
    highlight_color = COLOR_MAP.get(highlight_color_name, COLOR_MAP["green"])
    
    print(f"  ✦ Video resolution: {res_x}x{res_y}")
    print(f"  ✦ Font: {font_name} @ {scaled_font}pt, outline: {scaled_outline}px")
    print(f"  ✦ Highlight color: {highlight_color_name} ({highlight_color})")
    
    # Chunk words — dynamically fit to single line
    # Based on user preference, we set a hard limit of 18 characters per line
    # for the Anton font at 171pt, which allows phrases like "aqui es donde" to fit.
    max_line_chars = 18
    
    chunks = chunk_words(words, max_line_chars=max_line_chars, target_words_per_chunk=3)
    print(f"  ✦ Max {max_line_chars} chars/line, created {len(chunks)} chunks from {len(words)} words")
    
    # ── ASS Header ──
    ass_lines = [
        "[Script Info]",
        "Title: YouTube Shorts Auto-Captions",
        "ScriptType: v4.00+",
        f"PlayResX: {res_x}",
        f"PlayResY: {res_y}",
        "ScaledBorderAndShadow: yes",
        "WrapStyle: 0",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Caption,{font_name},{scaled_font},{PRIMARY_COLOR},&H0000FFFF&,{OUTLINE_COLOR},"
        f"{SHADOW_COLOR},-1,-1,0,0,100,100,1,0,1,{scaled_outline},3,2,40,40,{scaled_margin},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    
    # ── Generate dialogue events ──
    # CRITICAL: Ensure no time overlap between chunks to prevent stacking
    for chunk_idx, chunk in enumerate(chunks):
        # Determine the absolute end time for this entire chunk:
        # It must end BEFORE the next chunk starts to avoid overlap
        if chunk_idx < len(chunks) - 1:
            next_chunk_start = chunks[chunk_idx + 1][0]["start"]
        else:
            next_chunk_start = None
        
        for idx, active_word in enumerate(chunk):
            # Timing: from this word's start to next word's start
            start = active_word["start"]
            if idx < len(chunk) - 1:
                end = chunk[idx + 1]["start"]
            else:
                # Last word in chunk: end at word end, but NEVER overlap next chunk
                end = active_word["end"] + 0.10
                if next_chunk_start is not None and end > next_chunk_start:
                    end = next_chunk_start  # Clip to prevent overlap
            
            # Ensure minimum display time
            if end - start < 0.05:
                end = start + 0.05
            
            # Final safety: never exceed next chunk boundary
            if next_chunk_start is not None and end > next_chunk_start:
                end = next_chunk_start
            
            # Skip if no valid duration
            if end <= start:
                continue
            
            # Build text with highlight on active word (single line only)
            text_parts = []
            for j, w in enumerate(chunk):
                if j == idx:
                    text_parts.append(
                        f"{{\\c{highlight_color}}}"
                        f"{w['word']}"
                        f"{{\\c{PRIMARY_COLOR}}}"
                    )
                else:
                    text_parts.append(w["word"])
            
            text_line = " ".join(text_parts)
            
            # FORCE absolute position to completely prevent vertical shifting
            text_line = f"{{\\pos({int(res_x/2)},{int(res_y - margin_v)})}}" + text_line
            
            t_start = format_ass_time(start)
            t_end = format_ass_time(end)
            
            ass_lines.append(
                f"Dialogue: 0,{t_start},{t_end},Caption,,0,0,0,,{text_line}"
            )
    
    # Write file
    with open(output_path, "w", encoding="utf-8-sig") as f:
        f.write("\n".join(ass_lines))
    
    print(f"  ✦ ASS subtitle file saved: {output_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 4. FFmpeg Burn-In
# ═══════════════════════════════════════════════════════════════════════════════

import shutil
import tempfile


def burn_subtitles(video_in: str, ass_in: str, video_out: str, fonts_dir: str = None):
    """Burns ASS subtitles into the video using FFmpeg.
    
    To avoid FFmpeg filtergraph escaping issues with spaces/special chars
    in Windows paths, we copy the ASS file to a clean temp path first.
    """
    
    # Copy ASS to a temp file with no spaces in path
    temp_dir = os.path.join(os.environ.get("TEMP", "C:/Temp"), "autocaption")
    os.makedirs(temp_dir, exist_ok=True)
    temp_ass = os.path.join(temp_dir, "subs.ass")
    shutil.copy2(ass_in, temp_ass)
    
    # Build FFmpeg-safe path (forward slashes, escaped colon)
    ffmpeg_ass = temp_ass.replace("\\", "/")
    if len(ffmpeg_ass) > 1 and ffmpeg_ass[1] == ":":
        ffmpeg_ass = ffmpeg_ass[0] + "\\:" + ffmpeg_ass[2:]
    
    print(f"  * ASS temp path: {temp_ass}")
    
    # Use CPU encoding (h264_nvenc requires nvcuda.dll which may not be available)
    print("  * Using CPU encoding (libx264)")
    codec_args = ["-c:v", "libx264", "-crf", "18", "-preset", "fast"]
    
    # Add fontsdir if provided
    fonts_arg = ""
    if fonts_dir:
        fonts_dir_escaped = fonts_dir.replace("\\", "/")
        if len(fonts_dir_escaped) > 1 and fonts_dir_escaped[1] == ":":
            fonts_dir_escaped = fonts_dir_escaped[0] + "\\:" + fonts_dir_escaped[2:]
        fonts_arg = f":fontsdir='{fonts_dir_escaped}'"
    
    # Try multiple filter syntax variants for compatibility
    filter_variants = [
        f"ass='{ffmpeg_ass}'{fonts_arg}",         # Single-quoted path
        f"ass={ffmpeg_ass}{fonts_arg}",           # Unquoted path  
        f"subtitles='{ffmpeg_ass}'{fonts_arg}",   # subtitles filter (alternative)
    ]
    
    for i, vf_arg in enumerate(filter_variants):
        cmd = [
            "ffmpeg", "-y",
            "-i", video_in,
            "-vf", vf_arg,
            *codec_args,
            "-c:a", "copy",
            video_out
        ]
        
        attempt = f"attempt {i+1}/{len(filter_variants)}"
        print(f"  * FFmpeg {attempt}: -vf \"{vf_arg[:60]}...\"")
        
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace"
        )
        stdout, stderr = process.communicate()
        
        if process.returncode == 0:
            output_size = os.path.getsize(video_out) / (1024 * 1024)
            print(f"  * Output saved: {video_out} ({output_size:.1f} MB)")
            # Clean up temp
            try:
                os.remove(temp_ass)
            except Exception:
                pass
            return
        else:
            print(f"  ! {attempt} failed, trying next...")
    
    # All attempts failed - show last error
    print(f"\n  X FFmpeg error:\n{stderr[-2000:]}")
    # Clean up temp
    try:
        os.remove(temp_ass)
    except Exception:
        pass
    raise RuntimeError("FFmpeg subtitle burn-in failed. All filter syntax variants exhausted.")


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Main Pipeline
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="🎬 YouTube Shorts Auto-Caption Generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python auto_caption.py "video.mp4"
  python auto_caption.py "video.mp4" --model large-v3
  python auto_caption.py "video.mp4" --highlight-color yellow --font Impact
  python auto_caption.py "video.mp4" --words-per-chunk 3 --language en
        """
    )
    
    parser.add_argument("video", help="Path to the input video file")
    parser.add_argument("--model", default="medium", help="Whisper model size: tiny, base, small, medium, large-v3 (default: medium)")
    parser.add_argument("--language", default="es", help="Language code for transcription (default: es)")
    parser.add_argument("--output", default=None, help="Output video path (default: input_captioned.mp4)")
    parser.add_argument("--font", default=DEFAULT_FONT_NAME, help=f"Font name (default: {DEFAULT_FONT_NAME})")
    parser.add_argument("--font-size", type=int, default=DEFAULT_FONT_SIZE, help=f"Font size in pt (default: {DEFAULT_FONT_SIZE})")
    parser.add_argument("--highlight-color", default=DEFAULT_HIGHLIGHT_COLOR, choices=list(COLOR_MAP.keys()), help=f"Highlight color (default: {DEFAULT_HIGHLIGHT_COLOR})")
    parser.add_argument("--words-per-chunk", type=int, default=DEFAULT_WORDS_PER_CHUNK, help=f"Words shown at once (default: {DEFAULT_WORDS_PER_CHUNK})")
    parser.add_argument("--outline", type=int, default=DEFAULT_OUTLINE_WIDTH, help=f"Outline width (default: {DEFAULT_OUTLINE_WIDTH})")
    parser.add_argument("--margin-bottom", type=int, default=DEFAULT_MARGIN_V, help=f"Bottom margin in px (default: {DEFAULT_MARGIN_V})")
    parser.add_argument("--fontsdir", default=None, help="Directory containing custom fonts for FFmpeg")
    parser.add_argument("--subs-only", action="store_true", help="Only generate ASS subtitle file, skip video encoding")
    parser.add_argument("--transcript", default=None, help="Path to save/load word transcript JSON (for re-use)")
    
    args = parser.parse_args()
    
    # Validate input
    if not os.path.exists(args.video):
        print(f"  ❌ Video file not found: {args.video}")
        sys.exit(1)
    
    # Generate output path
    if args.output:
        output_video = args.output
    else:
        base, ext = os.path.splitext(args.video)
        output_video = f"{base}_captioned{ext}"
    
    ass_file = os.path.splitext(output_video)[0] + ".ass"
    transcript_file = args.transcript or os.path.splitext(output_video)[0] + "_words.json"
    
    # Force UTF-8 output on Windows
    if sys.platform == "win32":
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

    # ── Banner ──
    print()
    print("  +======================================================+")
    print("  |   YouTube Shorts Auto-Caption Generator               |")
    print("  +======================================================+")
    print()
    print(f"  Input:  {args.video}")
    print(f"  Output: {output_video}")
    print(f"  Language: {args.language}")
    print(f"  Model: {args.model}")
    print()
    
    # ── Step 1: Transcribe ──
    print("  --- Step 1/3: Transcribing audio ---")
    
    # Check if we have a cached transcript
    if os.path.exists(transcript_file):
        print(f"  ✦ Loading cached transcript: {transcript_file}")
        with open(transcript_file, "r", encoding="utf-8") as f:
            words = json.load(f)
        print(f"  ✦ Loaded {len(words)} words from cache")
    else:
        words = transcribe_video(args.video, model_size=args.model, language=args.language)
        
        # Save transcript for re-use
        with open(transcript_file, "w", encoding="utf-8") as f:
            json.dump(words, f, ensure_ascii=False, indent=2)
        print(f"  ✦ Transcript saved: {transcript_file}")
    
    if not words:
        print("  ❌ No words detected in the audio. Check the language setting.")
        sys.exit(1)
    
    print()
    
    # ── Step 2: Generate ASS subtitles ──
    print("  --- Step 2/3: Generating styled subtitles ---")
    generate_ass_file(
        words=words,
        output_path=ass_file,
        video_path=args.video,
        font_name=args.font,
        font_size=args.font_size,
        highlight_color_name=args.highlight_color,
        outline_width=args.outline,
        margin_v=args.margin_bottom,
        words_per_chunk=args.words_per_chunk,
    )
    print()
    
    # ── Step 3: Burn subtitles into video ──
    if args.subs_only:
        print("  --- Step 3/3: Skipped (--subs-only mode) ---")
        print(f"  ✦ ASS subtitle file ready: {ass_file}")
    else:
        print("\n--- Step 3/3: Burning subtitles into video ---")
        burn_subtitles(args.video, ass_file, output_video, fonts_dir=args.fontsdir)
    
    print()
    print("  +======================================================+")
    print("  |   Done! Caption generation complete.                  |")
    print("  +======================================================+")
    print()


if __name__ == "__main__":
    main()
