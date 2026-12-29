"""Extract WLIV0001. Header flag 1 means CRC32 of bytes 64..EOF at offset 60."""
import argparse
import math
from pathlib import Path
import shutil
import struct
import subprocess
import wave
import zlib

import numpy as np
from PIL import Image

HEADER = struct.Struct("<8s14I")
RECORD = struct.Struct("<IIIffIII")
RGB = 320 * 192 * 3
LATENT = 16 * 24 * 40 * 4


def parse(data):
    data = memoryview(data)
    if len(data) < HEADER.size + RGB or len(data) > 160 * 1024**2:
        raise ValueError("Invalid capture size")
    magic, version, flags, w, h, cw, ch, pw, ph, frames, count, rate, channels, bits, crc = HEADER.unpack_from(data)
    if (magic, version, flags) != (b"WLIV0001", 1, 1):
        raise ValueError("Invalid WLIV0001 magic, version or flags")
    if not (0 < cw <= min(w, 1280) and 0 < ch <= h and cw * ch <= 960000
            and 0 <= frames <= count <= 201 and count and
            (pw, ph, rate, channels, bits) == (320, 192, 44100, 2, 16)):
        raise ValueError("Invalid dimensions, record count or audio format")
    if zlib.crc32(data[64:]) != crc:
        raise ValueError("Capture CRC32 mismatch")
    pos = 64 + RGB
    target = np.frombuffer(data[64:pos], np.uint8).reshape(ph, pw, 3)
    records = []
    sizes = {1: cw * ch * 4, 2: RGB, 3: LATENT}
    for _ in range(count):
        group = {}
        meta = None
        for expected in (1, 2, 3):
            if pos + RECORD.size > len(data):
                raise ValueError("Truncated record")
            kind, step, ms, loss, norm, temp, angle, size = RECORD.unpack_from(data, pos)
            if expected == 1 and kind == 2:
                continue
            pos += RECORD.size
            if kind != expected or size != sizes[kind] or pos + size > len(data):
                raise ValueError("Invalid record type, order or payload size")
            current = (step, ms, loss, norm, temp, angle)
            if (not math.isfinite(loss) or not math.isfinite(norm) or temp > 255
                    or (meta is not None and current != meta)):
                raise ValueError("Invalid metadata")
            meta = current
            payload = data[pos:pos + size]
            pos += size
            if kind == 1:
                group["hud"] = np.frombuffer(payload, np.uint8).reshape(ch, cw, 4)[:, :, 2::-1]
            elif kind == 2:
                group["preview"] = np.frombuffer(payload, np.uint8).reshape(ph, pw, 3)
            else:
                z = np.frombuffer(payload, "<f4").reshape(16, 1, 24, 40)
                if not np.isfinite(z).all():
                    raise ValueError("Nonfinite latent")
                group["latent"] = z
        if (step > 200 or (not records and step != 0) or
                (records and (step <= records[-1]["step"] or ms < records[-1]["ms"]))):
            raise ValueError("Invalid step or timestamp order")
        records.append(dict(group, step=step, ms=ms, loss=loss, gnorm=norm, temp=temp, angle=angle))
    if pos != len(data) or sum("hud" in r for r in records) != frames:
        raise ValueError("Capture length or frame count mismatch")
    return target, records


def movie(out, rows, audio):
    if not shutil.which("ffmpeg"):
        raise RuntimeError("--mp4 requires ffmpeg")
    hud = [r for r in rows if "hud" in r]
    prefix = "hud" if hud else "preview"
    frames = hud or rows
    end = rows[-1]["ms"] + 1000
    lines = ["ffconcat version 1.0"]
    for i, row in enumerate(frames):
        start = row["ms"] if i else 0
        stop = frames[i + 1]["ms"] if i + 1 < len(frames) else end
        name = f"file '{prefix}_step_{row['step']:02d}.png'"
        lines.extend([name, f"duration {(stop - start) / 1000:.3f}"])
    lines.append(name)
    (out / "frames.ffconcat").write_text("\n".join(lines) + "\n", encoding="ascii")
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "concat", "-i", "frames.ffconcat"]
    if audio:
        cmd.extend(["-stream_loop", "-1", "-i", "audio.wav", "-c:a", "aac"])
    subprocess.run(cmd + ["-t", f"{end / 1000:.3f}", "-vf", "fps=25,pad=ceil(iw/2)*2:ceil(ih/2)*2",
                          "-c:v", "libx264", "-pix_fmt", "yuv420p", "-threads", "2", "live.mp4"],
                   cwd=out, check=True)


def extract(capture, out, pcm=None, mp4=False):
    target, rows = parse(capture.read_bytes())
    audio = pcm.read_bytes() if pcm else None
    if pcm and (not audio or len(audio) % 4):
        raise ValueError("Invalid stereo S16LE PCM length")
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(target).save(out / "target.png")
    for row in rows:
        step = row["step"]
        for key in ("hud", "preview"):
            if key in row:
                Image.fromarray(row[key]).save(out / f"{key}_step_{step:02d}.png")
        np.save(out / f"latent_step_{step:02d}.npy", row["latent"])
        delta = target.astype(float) - row["preview"]
        mse = np.mean(delta**2)
        psnr = 10 * math.log10(255**2 / mse) if mse else math.inf
        print(f"step={step} PSNR={psnr:.3f}dB MAE={np.abs(delta).mean():.4f} "
              f"loss={row['loss']:.7g} temp_c={row['temp']} elapsed_ms={row['ms']} angle={row['angle']}")
    if any(row["angle"] != rows[0]["angle"] for row in rows):
        print("Angles changed. PSNR and MAE use the initial target stored in the file.")
    if audio:
        with wave.open(str(out / "audio.wav"), "wb") as wav:
            wav.setparams((2, 2, 44100, 0, "NONE", "NONE"))
            wav.writeframes(audio)
    if mp4:
        movie(out, rows, audio)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--pcm", type=Path)
    parser.add_argument("--out", "-o", type=Path, default=Path("build/live"))
    parser.add_argument("--mp4", action="store_true")
    args = parser.parse_args()
    sibling = args.capture.with_name("LIVE_AUD.PCM")
    extract(args.capture, args.out, args.pcm or (sibling if sibling.is_file() else None), args.mp4)
