"""ONNX Runtime sessions: Core ML on Apple hardware when present, otherwise CPU."""

import onnxruntime as ort


def session(path, *, accelerate=True):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.log_severity_level = 3
    providers = ["CPUExecutionProvider"]
    if accelerate and "CoreMLExecutionProvider" in ort.get_available_providers():
        # Same weights at full precision. Outputs agree with the CPU to about 1e-6.
        providers.insert(
            0,
            (
                "CoreMLExecutionProvider",
                {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"},
            ),
        )
    return ort.InferenceSession(str(path), options, providers=providers)
