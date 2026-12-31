"""Run the public CIFAR-10 fixture in an isolated wheel consumer."""

import base64
import math
import os
from pathlib import Path
import sys

import xybrid


def main(directory: str) -> None:
    if sys.platform == "linux":
        runtime = Path(xybrid.__file__).resolve().parent / "_bolt" / "libonnxruntime.so"
        if not runtime.is_file() or os.environ.get("ORT_DYLIB_PATH") != str(runtime):
            raise RuntimeError("the installed wheel did not select its bundled ONNX Runtime")

    # One red pixel. The fixture decodes and resizes it to 32x32 and returns
    # three (class, score) pairs. This exercises actual inference without PIL.
    image = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
    )
    model = xybrid.XybridModel.from_directory(directory)
    try:
        values = model.run(xybrid.XybridEnvelope.image(image, "png")).embedding
        if (not values or len(values) != 6 or values[::2] != [0, 3, 5]
                or not all(math.isfinite(score) for score in values[1::2])):
            raise RuntimeError(f"unexpected CIFAR-10 predictions: {values}")
        print(f"ONNX Runtime OK: {values}")
    finally:
        model.unload()


if __name__ == "__main__":
    main(sys.argv[1])
