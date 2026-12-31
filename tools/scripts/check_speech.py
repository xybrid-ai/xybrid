"""Require real audio from an installed Python wheel or a stripped release CLI."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import wave

PHONON = "phonon-31m-en"
TEXT = "Hello from the installed Xybrid package."


def kitten_files(directory: Path) -> list[str]:
    """Only stage the files referenced by the Kitten TTS 2 template."""
    template = json.loads((directory / "model_metadata.json").read_bytes())["execution_template"]
    if template["type"] != "ZzzEmbed":
        raise ValueError("XYBRID_KITTEN_DIR must hold a Kitten TTS 2 bundle (ZzzEmbed)")
    files = ["model_metadata.json"]
    for key in ("model_file", "decoder_file", "language_voice_file", "decoder_voice_file"):
        name = template[key]
        if (not name or Path(name).is_absolute() or ".." in Path(name).parts
                or not (directory / name).is_file()):
            raise ValueError(f"missing or invalid Kitten {key}")
        files.append(name)
    return files


def check_pcm(pcm: bytes) -> None:
    if len(pcm) < 4800 or len(pcm) % 2:
        raise ValueError("expected at least 100 ms of 24 kHz PCM16 audio")
    peak = max(abs(sample) for (sample,) in struct.iter_unpack("<h", pcm))
    if peak <= 327:
        raise ValueError("speech is silent or below -40 dBFS")
    print(f"Speech OK: {len(pcm) // 2} samples, peak {peak}")


def check_wav(path: Path) -> None:
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 24000):
            raise ValueError("expected mono 24 kHz PCM16")
        data = wav.readframes(wav.getnframes())
        if len(data) != wav.getnframes() * 2:
            raise ValueError("truncated WAV")
        check_pcm(data)


def check_result(result, pcm: bytes) -> None:
    metadata = {entry.key: entry.value for entry in result.envelope.metadata}
    expected = {"tts_status": "completed", "channels": "1",
                "sample_rate": "24000", "samples": str(len(pcm) // 2)}
    if not expected.items() <= metadata.items():
        raise ValueError("incomplete synthesis or inconsistent PCM metadata")
    check_pcm(pcm)


def check_python(directory: str | None) -> None:
    import xybrid

    model = (xybrid.XybridModel.from_directory(directory) if directory
             else xybrid.XybridModel.from_registry(PHONON))
    try:
        stream = model.run_stream(xybrid.XybridEnvelope.text(TEXT))
        pcm = bytearray()
        try:
            while True:
                event = model.stream_next(stream)
                if event.kind == xybrid.XybridStreamEventKind.COMPLETE:
                    check_result(model.stream_result(stream), bytes(pcm))
                    break
                packet = event.audio
                if (event.kind != xybrid.XybridStreamEventKind.AUDIO or not packet
                        or (packet.sample_rate, packet.channels) != (24000, 1)
                        or packet.first_sample != len(pcm) // 2
                        or not packet.pcm or len(packet.pcm) % 2):
                    raise ValueError("invalid or discontinuous speech stream")
                pcm.extend(packet.pcm)
        finally:
            model.stream_close(stream)
        result = model.run(xybrid.XybridEnvelope.text(TEXT))
        check_result(result, result.audio_bytes or b"")
    finally:
        model.unload()


def check_cli(executable: Path, directory: str | None) -> None:
    source = ["--directory", directory] if directory else ["--model", PHONON]
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "speech.wav"
        subprocess.run([executable.resolve(), "run", *source, "--input-text", TEXT, "--output", output],
                       check=True, timeout=600)
        check_wav(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, help="Use this CLI instead of the installed Python SDK")
    args = parser.parse_args()
    os.environ["XYBRID_CI"] = "1"
    kitten = os.environ.get("XYBRID_KITTEN_DIR")
    if kitten:
        kitten_files(Path(kitten))
    else:
        print("Kitten TTS 2 skipped. Set XYBRID_KITTEN_DIR to a converted bundle.")
    for directory in [None, kitten] if kitten else [None]:
        print("Kitten TTS 2" if directory else PHONON, flush=True)
        if args.cli:
            check_cli(args.cli, directory)
        else:
            check_python(directory)


if __name__ == "__main__":
    main()
