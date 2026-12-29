#!/usr/bin/env python3
"""Build a serialized TensorRT engine (FP16 by default) from the rm4pt ONNX.

Run with an interpreter that has the `tensorrt` Python package, e.g.:
  /workspace/anaconda3/envs/robomasterc/bin/python tools/build_trt_engine.py \
      --onnx weights/rm4pt_best.onnx --out weights/rm4pt_best_fp16_sm89.engine

NOTE: a serialized engine is tied to the GPU SM architecture, TensorRT version
and build flags. Rebuild it on the target machine; never copy across GPUs.
"""
import argparse
import os
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fp16", type=int, default=1)
    ap.add_argument("--workspace-mb", type=int, default=1024)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    import tensorrt as trt

    logger = trt.Logger(trt.Logger.VERBOSE if a.verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flag = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flag)
    parser = trt.OnnxParser(network, logger)
    t0 = time.time()
    with open(a.onnx, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print("ONNX parse error:", parser.get_error(i), file=sys.stderr)
            return 2
    print("ONNX parsed in %.1fs: %d inputs, %d outputs" % (
        time.time() - t0, network.num_inputs, network.num_outputs))
    for i in range(network.num_inputs):
        t = network.get_input(i)
        print("  input ", t.name, tuple(t.shape), t.dtype)
    for i in range(network.num_outputs):
        t = network.get_output(i)
        print("  output", t.name, tuple(t.shape), t.dtype)

    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, a.workspace_mb << 20)
    if a.fp16 and builder.platform_has_fast_fp16:
        cfg.set_flag(trt.BuilderFlag.FP16)
        print("FP16 enabled")
    else:
        print("FP16 NOT enabled (requested=%s, fast_fp16=%s)" % (
            bool(a.fp16), builder.platform_has_fast_fp16))

    t1 = time.time()
    blob = builder.build_serialized_network(network, cfg)
    if blob is None:
        print("build_serialized_network failed", file=sys.stderr)
        return 3
    tmp = a.out + ".tmp"
    with open(tmp, "wb") as f:
        f.write(blob)
    os.replace(tmp, a.out)
    print("built %s (%.2f MB) in %.1fs" % (a.out, blob.nbytes / 1048576.0, time.time() - t1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
