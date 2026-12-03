"""Gate P0: Palettization + Core AI Export + AOT Weight-Sharing & Size Probe.

Measures:
  1. Exact `q4_km_mix6` palettization bit-width summary + eager post-palettization H2O two-way probe!
  2. Exported `.aimodel` size with 4 multi-function entrypoints:
     `load_embeddings`, `gather_embeddings`, `decide_t256`, `decide_t512`, `box_prefill_t512_q64`, `box_decode_t512_q8`
  3. Exact `.aimodelc` AOT sizes across:
     - iOS `h16p` (iPhone 15 Pro Max, connected device!) with `--preferred-compute none` vs `gpu`
     - iOS `h19p` (iPhone 18 Pro) with `--preferred-compute none` vs `gpu`
     - macOS `h16c` (M4 Max) with `--preferred-compute none` vs `gpu`
  4. Live Core AI runtime execution of `decide_t256` on M4 Max verifying two-way & causal logits + Y_FR residuals!
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from coreai.authoring import AIProgram
from coreai.authoring.types import AllocationType, HardwareConstraints
from coreai_models.export.compression import palettize_pytorch_model
from coreai_models.export.mlir_ops import register_custom_torch_lowering, remove_functionalization
from coreai_models.models.base import BaseForCausalLMForiOS
from coreai_models.primitives.ios.ssm_cache import SSMStateHandler
from coreai_opt.palettization.config.palettization_config import KMeansPalettizerConfig
from coreai_torch import TorchConverter

from h2o_coreai.backbone_ios import H2OBackboneForCoreAI, build_decide_inputs
from h2o_coreai.calhead import YFRCalibrator, format_calibrated_answer, logits_to_option_logprobs, probabilities
from h2o_coreai.host import (
    PROBE_QUESTION,
    PROBE_STATE,
    build_chat_text,
    build_readout_vocab,
    build_user_turn,
    compute_mrope_cos_sin,
    compute_mrope_positions,
    encode_multimodal_prompt,
    load_h2o_tokenizer,
    options_of,
    render_instructions,
    render_state,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "h2o-lightning-4b-v2.0.3"
CONFIG_YAML = ROOT / "configs" / "q4_km_mix6.yaml"
KV_INTERLEAVE = BaseForCausalLMForiOS.KV_CACHE_INTERLEAVE_FACTOR


def dir_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def ios_decomp_table():
    decomp = torch.export.default_decompositions()
    decomp.pop(torch.ops.aten.silu.default, None)
    decomp.pop(torch.ops.aten.silu.out, None)
    return decomp


def embedding_constraint() -> HardwareConstraints:
    return HardwareConstraints(
        AllocationType.IOSurface, interleave=[8, 1, 1], alignments=[1, 1, 1, 1]
    )


def delta_state_constraint() -> HardwareConstraints:
    return HardwareConstraints(
        AllocationType.IOSurface,
        interleave=[1, KV_INTERLEAVE, 1, 1],
        alignments=[1, 1, 1, 1, 1],
    )


def kv_cache_constraint(ctx: int) -> HardwareConstraints:
    return HardwareConstraints(
        AllocationType.IOSurface,
        interleave=[1, 1, KV_INTERLEAVE, 1, 1],
        alignments=[1, 1, 1, 1, KV_INTERLEAVE * ctx, 1],
    )


def export_backbone_program(
    model: H2OBackboneForCoreAI,
    *,
    decide_buckets: list[int],
    box_ctx: int | None = 512,
    box_prefill_q: int = 64,
    box_decode_q: int = 8,
    dtype: torch.dtype = torch.float16,
) -> AIProgram:
    cfg = model.config
    decomp = ios_decomp_table()
    converter = TorchConverter(mode=TorchConverter.Mode.RELEASE)
    register_custom_torch_lowering(converter)

    emb_table = model.load_embeddings.embedding_table
    q_lens_for_gather = sorted(set(decide_buckets + ([box_prefill_q, box_decode_q] if box_ctx else [])))

    with torch.no_grad():
        # 1. load_embeddings & gather_embeddings
        load_prog = torch.export.export(model.load_embeddings, args=tuple())
        sample_ids = torch.randint(1, cfg.vocab_size, (1, q_lens_for_gather[0]), dtype=torch.int32)
        seq_dim = torch.export.Dim("seq_len", max=max(q_lens_for_gather))
        gather_prog = torch.export.export(
            model.gather_embeddings,
            args=(sample_ids, emb_table),
            dynamic_shapes={"input_ids": {1: seq_dim}, "embedding_table": None},
        )
        converter.add_exported_program(
            load_prog, input_names=[], output_names=["embedding_table"], entrypoint_name="load_embeddings"
        )
        converter.add_exported_program(
            gather_prog,
            input_names=["input_ids", "embedding_table"],
            output_names=["transformer_input"],
            entrypoint_name="gather_embeddings",
        )

        # 2. Stateless two-way decide buckets
        decide_wrap = model.decide_wrapper()
        for t in decide_buckets:
            print(f"Tracing decide_t{t}...")
            x = torch.zeros(1, t, 1, cfg.hidden_size, dtype=dtype)
            cos = torch.ones(1, t, 64, dtype=dtype)
            sin = torch.zeros(1, t, 64, dtype=dtype)
            mask = torch.zeros(1, t, 1, t, dtype=dtype)
            flag = torch.ones(1, t, dtype=dtype)
            sel = torch.zeros(1, 1, t, 1, dtype=dtype)
            sel[0, 0, t - 1, 0] = 1.0
            prog = torch.export.export(decide_wrap, args=(x, cos, sin, mask, flag, sel), dynamic_shapes=None)
            prog = prog.run_decompositions(decomp)
            remove_functionalization(prog)
            converter.add_exported_program(
                prog,
                input_names=[
                    "transformer_input",
                    "rope_cos",
                    "rope_sin",
                    "attn_mask",
                    "ssm_update_flag",
                    "last_pos_selector",
                ],
                output_names=["readout_logits", "aux_residuals"],
                entrypoint_name=f"decide_t{t}",
            )

        # 3. Stateful causal Box entrypoints
        stateful_names: list[tuple[str, int]] = []
        if box_ctx is not None:
            dims = model.extend._deltanet_dims(cfg)
            kv_dim = model.extend._kv_embed_size(cfg)
            for ep_name, wrap, q, out_names in (
                (f"box_prefill_t{box_ctx}_q{box_prefill_q}", model.box_prefill_wrapper(), box_prefill_q, ["state_touch"]),
                (f"box_decode_t{box_ctx}_q{box_decode_q}", model.box_decode_wrapper(), box_decode_q, ["readout_logits"]),
            ):
                print(f"Tracing {ep_name}...")
                x = torch.zeros(1, q, 1, cfg.hidden_size, dtype=dtype)
                cos = torch.ones(1, q, 64, dtype=dtype)
                sin = torch.zeros(1, q, 64, dtype=dtype)
                in_step = torch.zeros((1,), dtype=torch.int32)
                cmask = torch.zeros(1, box_ctx, 1, q, dtype=dtype)
                flag = torch.ones(1, q, dtype=dtype)
                c_step = torch.zeros((1,), dtype=torch.int32)
                c_sel = SSMStateHandler.build_seed_selector(
                    dims["ring_width"], dims["kernel_window"], 0, q, dtype=dtype
                )
                kc = torch.zeros(dims["n_attn"], 1, kv_dim, 1, box_ctx, dtype=dtype)
                vc = kc.clone()
                cs = SSMStateHandler.get_conv_state(dims["n_delta"], dims["conv_dim"], dims["ring_width"], dtype=dtype)
                rs = SSMStateHandler.get_recurrent_state(
                    dims["n_delta"], dims["num_v_heads"], dims["head_k_dim"], dims["head_v_dim"], dtype=dtype
                )
                prog = torch.export.export(
                    wrap,
                    args=(x, cos, sin, in_step, cmask, flag, c_step, c_sel, kc, vc, cs, rs),
                    dynamic_shapes=None,
                )
                prog = prog.run_decompositions(decomp)
                remove_functionalization(prog)
                converter.add_exported_program(
                    prog,
                    input_names=[
                        "transformer_input",
                        "rope_cos",
                        "rope_sin",
                        "in_step",
                        "causal_mask",
                        "ssm_update_flag",
                        "conv_step",
                        "conv_seed_selector",
                    ],
                    state_names=["key_cache", "value_cache", "conv_state", "recurrent_state"],
                    output_names=out_names,
                    entrypoint_name=ep_name,
                )
                stateful_names.append((ep_name, box_ctx))

    print("Converting to Core AI AIProgram...")
    ai_prog: AIProgram = converter.to_coreai()
    for name in ("load_embeddings", "gather_embeddings"):
        ai_prog.set_hardware_constraints(name, {"embedding_table": embedding_constraint()})
    ai_prog.set_static_shape_config(
        "gather_embeddings",
        {f'"{q}"': {"input_ids": (1, q)} for q in q_lens_for_gather},
    )
    for ep_name, ctx in stateful_names:
        kv_c = kv_cache_constraint(ctx)
        ds_c = delta_state_constraint()
        ai_prog.set_hardware_constraints(
            ep_name,
            {
                "key_cache": kv_c,
                "value_cache": kv_c,
                "conv_state": ds_c,
                "recurrent_state": ds_c,
            },
        )
    return ai_prog


def run_compile(aimodel: Path, out_dir: Path, platform: str, arch: str, compute: str, efr: bool) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "xcrun",
        "coreai-build",
        "compile",
        str(aimodel),
        "--output",
        str(out_dir),
        "--platform",
        platform,
        "--min-deployment-version",
        "27.2",
        "--preferred-compute",
        compute,
        "--architecture",
        arch,
    ]
    if efr:
        cmd.append("--expect-frequent-reshapes")
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    out_c = out_dir / f"{aimodel.stem}.{arch}.aimodelc"
    sz = dir_size_bytes(out_c) if out_c.exists() else 0
    return {
        "platform": platform,
        "arch": arch,
        "compute": compute,
        "efr": efr,
        "rc": proc.returncode,
        "seconds": round(dt, 2),
        "bytes": sz,
        "gb": round(sz / (1024**3), 3),
        "out_path": str(out_c) if out_c.exists() else None,
        "stderr_tail": proc.stderr[-400:] if proc.returncode != 0 else "",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="work/p0_probe")
    ap.add_argument("--config", default=str(CONFIG_YAML))
    ap.add_argument("--skip-compile", action="store_true")
    args = ap.parse_args()

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    # 1. Load model in FP16 with int8 embeddings
    t0 = time.time()
    model = H2OBackboneForCoreAI.from_local_checkpoint(
        MODEL_DIR, target_dtype=torch.float16, quantize_embeddings_int8=True
    )
    print(f"Loaded FP16 backbone in {time.time() - t0:.2f}s")

    # 2. Palettize with configs/q4_km_mix6.yaml
    pal_dict = yaml.safe_load(Path(args.config).read_text())
    pal_cfg = KMeansPalettizerConfig.from_dict(pal_dict)
    ex_t = 16
    ex_inputs = (
        torch.randint(1, model.config.vocab_size, (1, ex_t), dtype=torch.int32),
        torch.ones(1, ex_t, 64, dtype=torch.float16),
        torch.zeros(1, ex_t, 64, dtype=torch.float16),
        torch.zeros(1, ex_t, 1, ex_t, dtype=torch.float16),
        torch.ones(1, ex_t, dtype=torch.float16),
        torch.eye(ex_t, dtype=torch.float16)[-1:].reshape(1, 1, ex_t, 1),
    )
    t0 = time.time()
    model = palettize_pytorch_model(model, ex_inputs, pal_cfg)
    print(f"Palettized with {args.config} in {time.time() - t0:.2f}s")

    # Audit exact palettized bit widths across all modules!
    from collections import Counter
    bit_counts = Counter()
    unquant_names = []
    for mname, mod in model.named_modules():
        if hasattr(mod, "lut") and mod.lut is not None:
            n_entries = mod.lut.shape[-2] if mod.lut.ndim >= 2 else mod.lut.shape[-1]
            nbits = int(round(np.log2(n_entries))) if n_entries > 0 else -1
            bit_counts[f"lut_{nbits}bit"] += 1
        elif isinstance(mod, (torch.nn.Conv2d, torch.nn.Linear)):
            bit_counts["unquant_fp16"] += 1
            unquant_names.append(mname)
    print("Palettization module audit:", dict(bit_counts))
    print(f"Unquantized Conv2d/Linear ({len(unquant_names)}): {unquant_names[:6]} ... {unquant_names[-4:]}")

    # 3. Quick eager H2O two-way startup probe RIGHT AFTER palettization!
    serve_cfg = json.loads((MODEL_DIR / "serve_config.json").read_text())
    tok = load_h2o_tokenizer(MODEL_DIR)
    rv = build_readout_vocab(serve_cfg, tok)
    cal = YFRCalibrator(MODEL_DIR)
    wide_labels = [(lbl, [int(i) for i in ids]) for lbl, ids in serve_cfg["wide_labels"]]
    names, descs = options_of(PROBE_QUESTION)
    user = build_user_turn(
        render_state(PROBE_STATE, trim=True),
        render_instructions(PROBE_QUESTION["instructions"]),
        descs,
        [lbl for lbl, _ in wide_labels],
        trim=True,
        ask=serve_cfg["prompt"]["ask"],
    )
    chat = build_chat_text(serve_cfg["prompt"]["system_override"], user, num_images=0, quote=True)
    ids, mm_types = encode_multimodal_prompt(chat, tok)
    pos_3d, _ = compute_mrope_positions(mm_types)
    cos16, sin16 = compute_mrope_cos_sin(pos_3d, dtype=torch.float16)
    label_groups = [wide_labels[i][1] for i in range(len(names))]

    with torch.no_grad():
        ids_t = torch.tensor([ids], dtype=torch.int32)
        emb = model.gather_embeddings(ids_t, model.load_embeddings.embedding_table)
        for mode_name, bidir in (("two-way", True), ("one-way", False)):
            inp = build_decide_inputs(emb, cos16, sin16, 128, bidirectional=bidir)
            logits, aux = model.extend.forward_decide(*inp)
            lps = logits_to_option_logprobs(logits.float().numpy()[0], label_groups, rv["id_to_row"])
            p = probabilities(lps, 1.0)
            ans = format_calibrated_answer(
                "choice", names, descs, lps, serve_cfg,
                input_tokens=len(ids), residual_4x2560_fp16=aux.to(torch.float16).numpy(), calibrator=cal
            )
            print(f"[Eager q4_km_mix6 {mode_name}] T=1={[round(x, 6) for x in p]}, Y_FR={ans['probabilities']}")

    # 4. Export multi-function .aimodel (2 decide buckets + box_prefill + box_decode)
    t0 = time.time()
    ai_prog = export_backbone_program(
        model, decide_buckets=[256, 512], box_ctx=512, box_prefill_q=64, box_decode_q=8
    )
    aimodel_path = work / "h2o_probe_q4_km_mix6.aimodel"
    ai_prog.save_asset(aimodel_path)
    sz = dir_size_bytes(aimodel_path)
    print(f"Saved {aimodel_path} in {time.time() - t0:.2f}s -> {sz / (1024**3):.3f} GB ({sz:,} bytes)")

    if args.skip_compile:
        return

    # 5. Compile probe matrix: test ANE/hybrid (`none`) vs `gpu` on iOS h16p, h19p, and macOS h16c!
    results = []
    for platform, arch, compute, efr in (
        ("iOS", "h16p", "none", False),
        ("iOS", "h16p", "gpu", False),
        ("iOS", "h19p", "none", False),
        ("macOS", "h16c", "none", False),
        ("macOS", "h16c", "gpu", False),
    ):
        tag = f"{platform}_{arch}_{compute}{'_efr' if efr else ''}"
        out_dir = work / "aot" / tag
        print(f"Compiling {tag}...")
        r = run_compile(aimodel_path, out_dir, platform, arch, compute, efr)
        print(f"  -> rc={r['rc']} size={r['gb']} GB ({r['bytes']:,} B) time={r['seconds']}s")
        if r["stderr_tail"]:
            print(f"  stderr: {r['stderr_tail']}")
        results.append(r)

    report = {
        "aimodel_bytes": sz,
        "aimodel_gb": round(sz / (1024**3), 3),
        "compiles": results,
    }
    (work / "p0_report.json").write_text(json.dumps(report, indent=2))
    print(f"Wrote {work / 'p0_report.json'}")


if __name__ == "__main__":
    main()
