"""Create a narrated test video with the Windows speech synthesiser.

Usage: python generate_sample_video.py [script.txt] [output.mp4]
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parent


def main() -> None:
    if sys.platform != "win32":
        sys.exit("This generator uses Windows speech synthesis. On other systems, upload your own video.")

    script = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "eval" / "lecture_dev.txt"
    output = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data" / "videos" / "sample_lecture.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as folder:
        wav = Path(folder) / "speech.wav"
        # Paths travel as environment variables so they are never parsed as PowerShell code.
        command = (
            "Add-Type -AssemblyName System.Speech;"
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
            "$s.SetOutputToWaveFile($env:TTS_OUT);"
            "$s.Speak((Get-Content -Raw -Encoding UTF8 $env:TTS_IN));"
            "$s.Dispose()"
        )
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", command],
            env={**os.environ, "TTS_IN": str(script.resolve()), "TTS_OUT": str(wav)},
            check=True,
        )
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=#17221f:s=1280x720:r=10",
                "-i", str(wav),
                "-c:v", "libx264", "-tune", "stillimage", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-shortest", str(output),
            ],
            check=True,
        )
    print(f"Created {output}")


if __name__ == "__main__":
    main()
