"""Make the quick versions of the high-accuracy models (models/piano.fast.onnx, models/guitar.fast.onnx).

    python -m tools.quantize_models piano|guitar AUDIO_DIR [--clips N]

Developer-only (needs `pip install onnx`). The convolutions, two thirds of the
work, are turned into 8-bit arithmetic, which recent server processors do
several times faster; everything else stays as it was. How large the numbers
inside the network get is measured on clips from AUDIO_DIR (any recordings
that may be used for training, never test recordings).

The bulk of the weights is not affected, so the quick file does not repeat
them: it reads them out of the full model file next to it. RUN THIS AGAIN
WHENEVER THE FULL MODEL CHANGES (tests/test_highres.py checks that they match).
"""

from __future__ import annotations

import argparse
import glob
import os
import tempfile

import numpy as np

from chordlistener import highres
from chordlistener.audio import load_audio

FRAMES = 600


def clips(folder: str, count: int):
    paths = sorted(p for p in glob.glob(os.path.join(folder, "**", "*"), recursive=True) if p.lower().endswith((".wav", ".mp3", ".flac")))
    for path in paths[:: max(1, len(paths) // count)][:count]:
        x = load_audio(path, 60.0)
        frames = highres._frames(highres.resample(x * (0.9 / max(float(np.abs(x).max()), 1e-9))))
        yield highres._power(frames, max(0, min(300, len(frames) - FRAMES)), FRAMES)[None]


def widen(model):
    """Undo the float16 storage: plain float32 weights, as the quantiser expects."""
    from onnx import numpy_helper

    graph = model.graph
    stored = {i.name: i for i in graph.initializer}
    for node in list(graph.node):
        if node.op_type == "Cast" and node.input[0] in stored:
            half = stored[node.input[0]]
            graph.initializer.append(numpy_helper.from_array(numpy_helper.to_array(half).astype(np.float32), node.output[0]))
            graph.initializer.remove(half)
            graph.node.remove(node)
    return model


def borrow_weights(model, full_path: str) -> int:
    """Point weights that are the same as in the full model at their bytes in that file."""
    import onnx
    from onnx import numpy_helper

    with open(full_path, "rb") as fh:
        blob = fh.read()
    known = []
    for init in onnx.load(full_path).graph.initializer:
        if len(init.raw_data) >= 1024:
            at = blob.find(init.raw_data)
            assert at >= 0
            known.append((numpy_helper.to_array(init), at, len(init.raw_data), init.data_type))
    graph, casts, borrowed = model.graph, [], 0
    for init in graph.initializer:
        if init.data_type != onnx.TensorProto.FLOAT or len(init.raw_data) < 1024:
            continue
        name, value = init.name, numpy_helper.to_array(init)
        for weights, at, length, kind in known:
            if weights.shape == value.shape and np.array_equal(weights.astype(np.float32), value):
                break
        else:
            continue
        half = kind == onnx.TensorProto.FLOAT16
        init.Clear()
        init.name, init.data_type = name + ("_fp16" if half else ""), kind
        init.dims.extend(value.shape)
        init.data_location = onnx.TensorProto.EXTERNAL
        for key, val in (("location", os.path.basename(full_path)), ("offset", at), ("length", length)):
            entry = init.external_data.add()
            entry.key, entry.value = key, str(val)
        if half:
            casts.append(onnx.helper.make_node("Cast", [name + "_fp16"], [name], to=onnx.TensorProto.FLOAT))
        borrowed += length
    for node in casts:
        graph.node.insert(0, node)
    return borrowed


def main() -> None:
    import onnx
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("instrument", choices=highres.INSTRUMENTS)
    parser.add_argument("audio")
    parser.add_argument("--clips", type=int, default=8)
    args = parser.parse_args()
    full = highres.model_path(args.instrument, fast=False)
    out = highres.model_path(args.instrument, fast=True)
    found = clips(args.audio, args.clips)

    class Reader(CalibrationDataReader):
        def get_next(self):
            power = next(found, None)
            return None if power is None else {"power": power}

    with tempfile.TemporaryDirectory() as tmp:
        plain, ready, small = (os.path.join(tmp, n) for n in ("plain.onnx", "ready.onnx", "small.onnx"))
        onnx.save(widen(onnx.load(full)), plain)
        quant_pre_process(plain, ready, skip_symbolic_shape=True)
        graph = onnx.load(ready).graph
        inputs = {i.name: i.dims[1] for i in graph.initializer if len(i.dims) == 4}
        # The first layer of each stack reads the spectrogram itself and is cheap: leave it exact.
        first = [n.name for n in graph.node if n.op_type == "Conv" and inputs.get(n.input[1]) == 1]
        quantize_static(
            ready, small, Reader(), quant_format=QuantFormat.QDQ, op_types_to_quantize=["Conv", "Relu"], nodes_to_exclude=first,
            per_channel=True,
            reduce_range=True,  # 7-bit weights: processors without VNNI would overflow with 8
            activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
            # Ranges from the very largest values (the default) are ruined by rare outliers: F 0.90 -> 0.77.
            calibrate_method=CalibrationMethod.Percentile, extra_options={"CalibPercentile": 99.995},
        )
        model = onnx.load(small)
        borrowed = borrow_weights(model, full)
        with open(out, "wb") as fh:
            fh.write(model.SerializeToString())
    print(f"wrote {out} ({os.path.getsize(out) / 1e6:.1f} MB, plus {borrowed / 1e6:.1f} MB read from {os.path.basename(full)})")


if __name__ == "__main__":
    main()
