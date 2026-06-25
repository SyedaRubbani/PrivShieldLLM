#!/usr/bin/env python3
"""
Export trained LoRA model to INT8 ONNX for production inference.

Usage:
    python scripts/export_onnx.py \
        --adapter outputs/privashield/lora_adapter \
        --output  outputs/privashield/model_int8.onnx
"""
from __antml:parameter name="annotations__" import annotations
import argparse, sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Export PrivaShield model to ONNX INT8")
    parser.add_argument("--base-model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--adapter", required=True, help="Path to PEFT LoRA adapter dir")
    parser.add_argument("--output", required=True, help="Output .onnx path")
    parser.add_argument("--seq-len", type=int, default=512)
    args = parser.parse_args()

    try:
        import torch
        from transformers import AutoTokenizer
        from peft import PeftModel
        from optimum.exporters.onnx import main_export
        from optimum.onnxruntime.configuration import AutoQuantizationConfig
        from optimum.onnxruntime import ORTQuantizer, ORTModelForCausalLM
    except ImportError as e:
        print(f"[ERROR] {e}\nRun: pip install -r requirements-ml.txt")
        sys.exit(1)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged_dir = output_path.parent / "merged_model"

    print(f"[1/4] Loading base model: {args.base_model}")
    from transformers import AutoModelForCausalLM
    base = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.float16)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)

    print(f"[2/4] Merging LoRA adapter: {args.adapter}")
    model = PeftModel.from_pretrained(base, args.adapter)
    model = model.merge_and_unload()
    model.save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)
    print(f"      Merged model saved to {merged_dir}")

    print("[3/4] Exporting to ONNX (FP32 first)...")
    onnx_dir = output_path.parent / "onnx_fp32"
    main_export(
        model_name_or_path=str(merged_dir),
        output=onnx_dir,
        task="causal-lm",
        opset=17,
    )

    print("[4/4] Quantizing to INT8...")
    qconfig = AutoQuantizationConfig.avx512_vnni(is_static=False, per_channel=True)
    quantizer = ORTQuantizer.from_pretrained(onnx_dir)
    quantizer.quantize(
        save_dir=str(output_path.parent / "onnx_int8"),
        quantization_config=qconfig,
    )
    print(f"\n✓ INT8 ONNX model saved to {output_path.parent / 'onnx_int8'}")
    print("  Set ONNX_MODEL_PATH env var to point at model.onnx inside that dir")

if __name__ == "__main__":
    main()
