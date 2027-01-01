"""Packs the speaking part of Pocket TTS (Kyutai, CC BY 4.0; ONNX by vidalmaxime) again, 8 bits per number in blocks of 32: pack.py flow_lm_main.onnx OUT.onnx
Six invented voices, likeness to the recording (speaker recognition; same person 0.92, strangers 0.31): int8 as published 0.71, this 0.74, unpacked 0.74."""
import sys, onnx
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
q = MatMulNBitsQuantizer(onnx.load(sys.argv[1]), bits=8, block_size=32, is_symmetric=True, accuracy_level=4)
q.process()
q.model.save_model_to_file(sys.argv[2], False)
