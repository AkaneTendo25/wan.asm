"""Mux the native 1280x720 synth recording using a local ffmpeg."""
import argparse
from pathlib import Path
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", nargs="?")
    parser.add_argument("--bgra", type=Path)
    parser.add_argument("--pcm", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error("--fps must be positive")
    if args.prefix is not None:
        if args.bgra or args.pcm:
            parser.error("choose either a prefix or --bgra and --pcm")
        args.bgra = Path(args.prefix + ".bgra")
        args.pcm = Path(args.prefix + ".pcm")
    for path, stride in ((args.bgra, 1280 * 720 * 4), (args.pcm, 4)):
        if not path or not path.is_file():
            parser.error(f"missing local input file {path}")
        size = path.stat().st_size
        if not size or size % stride:
            parser.error(f"{path} must contain whole frames of {stride} bytes")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        parser.error("local ffmpeg executable missing from PATH")
    subprocess.run([
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-n",
        "-protocol_whitelist", "file", "-f", "rawvideo", "-pixel_format", "bgra",
        "-video_size", "1280x720", "-framerate", str(args.fps), "-i", args.bgra.resolve(),
        "-stream_loop", "-1",
        "-protocol_whitelist", "file", "-f", "s16le", "-ar", "44100", "-ac", "2",
        "-i", args.pcm.resolve(), "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
        "-f", "mp4", args.out.resolve(),
    ], check=True)
    print(f"{args.out} ({args.out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
