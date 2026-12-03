"""Production Core AI Dynamic Backbone Exporter for H2O-Lightning-4B v2.0.3 (macOS 27.2+).

Exports a single portable `.aimodel` bundle (for Apple Silicon macOS 27.2+ GPU) containing
3 weight-shared dynamic-shape entrypoints:
  1. `embed(input_ids [1, S]) -> inputs_embeds [1, S, 2560]` (per-row symmetric int8 or FP16)
  2. `decide(inputs_embeds [1, S, 2560], rope_cos [1, S, 64], rope_sin [1, S, 64], attn_mask [1, 1, S, S])`
     -> `(readout_logits [1, R] fp32, aux_residuals [4, 2560] fp16)`
  3. `box_step(inputs_embeds [1, S, 2560], rope_cos [1, S, 64], rope_sin [1, S, 64], cache_pos [1, T])`
     + states `(k_cache, v_cache, conv_states, rec_states)`
     -> `readout_logits [1, R] fp32`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from collections import Counter
from pathlib import Path

import coreai_torch
import numpy as np
import torch
import yaml
from coreai.authoring import AIProgram
from coreai_models.export.compression import palettize_pytorch_model
from coreai_models.export.externalize import EXTERNALIZE_SPECS
from coreai_models.export.mlir_ops import register_custom_torch_lowering, remove_functionalization
from coreai_opt.palettization.config.palettization_config import KMeansPalettizerConfig
from coreai_torch import TorchConverter

from h2o_coreai.backbone_dynamic import H2ODynamicBackbone
from h2o_coreai.calhead import (
    YFRCalibrator,
    format_calibrated_answer,
    logits_to_option_logprobs,
    probabilities,
)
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

ROOT = Path(__file__).resolve().parents[2]


def ensure_venv_ninja() -> None:
    venv_bin = str(ROOT / ".venv" / "bin")
    if venv_bin not in os.environ.get("PATH", "").split(":"):
        os.environ["PATH"] = f"{venv_bin}:{os.environ.get('PATH', '')}"
    from coreai_opt.deps._kmeans1d.core import _dll

    _dll()


def dir_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_palettization(model: H2ODynamicBackbone) -> dict[str, object]:
    counts: Counter[str] = Counter()
    unquant_linear: list[str] = []
    for name, mod in model.core.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        fq = None
        for sub in mod.modules():
            if sub is not mod and hasattr(sub, "lut") and sub.lut is not None:
                fq = sub
                break
        if fq is not None:
            n_entries = int(fq.lut.shape[-2]) if fq.lut.ndim >= 2 else int(fq.lut.shape[-1])
            nbits = int(round(np.log2(n_entries))) if n_entries > 0 else -1
            counts[f"lut_{nbits}bit"] += 1
        else:
            counts["fp16_unquant"] += 1
            unquant_linear.append(name)
    return {
        "counts": dict(counts),
        "fp16_unquant_count": len(unquant_linear),
        "fp16_sample": unquant_linear[:8],
    }


def _clean_none_stack_traces(ep: torch.export.ExportedProgram) -> None:
    for node in ep.graph.nodes:
        if "stack_trace" in node.meta and node.meta["stack_trace"] is None:
            node.meta.pop("stack_trace", None)


def build_dynamic_ai_program(
    model: H2ODynamicBackbone,
    *,
    max_decide_seq: int = 16384,
    box_ctx: int = 4096,
    include_box: bool = True,
    dtype: torch.dtype = torch.float16,
) -> AIProgram:
    cfg = model.config
    decomp = coreai_torch.get_decomp_table()
    converter = TorchConverter(mode=TorchConverter.Mode.RELEASE)

    # 1. Dynamic `embed(input_ids [1, S]) -> inputs_embeds [1, S, 2560]`
    print("Tracing `embed`...", flush=True)
    s_emb = torch.export.Dim("seq_emb", min=1, max=max_decide_seq)
    emb_in = (torch.randint(1, cfg.vocab_size, (1, 16), dtype=torch.int32),)
    with torch.no_grad():
        ep_emb = torch.export.export(
            model.embedder.eval(),
            args=emb_in,
            dynamic_shapes={"input_ids": {1: s_emb}},
        )
        ep_emb = ep_emb.run_decompositions(decomp)
        _clean_none_stack_traces(ep_emb)
    converter.add_exported_program(
        ep_emb,
        input_names=["input_ids"],
        output_names=["inputs_embeds"],
        entrypoint_name="embed",
    )

    # 2. Dynamic `decide` (two-way bidirectional OR causal via attn_mask [1, 1, S, S] + last_pos_selector [1, 1, S])
    print("Staging `decide`...", flush=True)
    s_dec = torch.export.Dim("seq_dec", min=1, max=max_decide_seq)
    sel0 = torch.zeros(1, 1, 16, dtype=dtype)
    sel0[0, 0, 15] = 1.0
    dec_kwargs = dict(
        inputs_embeds=torch.zeros(1, 16, cfg.hidden_size, dtype=dtype),
        rope_cos=torch.ones(1, 16, 64, dtype=dtype),
        rope_sin=torch.zeros(1, 16, 64, dtype=dtype),
        attn_mask=torch.zeros(1, 1, 16, 16, dtype=dtype),
        last_pos_selector=sel0,
    )
    dec_dyn = {
        "inputs_embeds": {1: s_dec},
        "rope_cos": {1: s_dec},
        "rope_sin": {1: s_dec},
        "attn_mask": {2: s_dec, 3: s_dec},
        "last_pos_selector": {2: s_dec},
    }

    def export_decide(mod: torch.nn.Module) -> torch.export.ExportedProgram:
        with torch.no_grad():
            ep = torch.export.export(mod, args=(), kwargs=dec_kwargs, dynamic_shapes=dec_dyn)
        ep = ep.run_decompositions(decomp)
        remove_functionalization(ep)
        _clean_none_stack_traces(ep)
        return ep

    converter.add_pytorch_module(
        model.decide_entrypoint().eval(),
        export_fn=export_decide,
        externalize_modules=EXTERNALIZE_SPECS,
        input_names=("inputs_embeds", "rope_cos", "rope_sin", "attn_mask", "last_pos_selector"),
        output_names=("readout_logits", "aux_residuals"),
        entrypoint_name="decide",
    )

    # 3. Dynamic stateful `box_step` (zero-recompile fixed S=64 prefill + S=1 decode!)
    if include_box:
        print(f"Staging `box_step` (box_ctx={box_ctx})...", flush=True)
        shapes = model.cache_shapes(box_ctx=box_ctx)
        s_box = torch.export.Dim("qlen_box", min=1, max=box_ctx)
        box_kwargs = dict(
            inputs_embeds=torch.zeros(1, 16, cfg.hidden_size, dtype=dtype),
            rope_cos=torch.ones(1, 16, 64, dtype=dtype),
            rope_sin=torch.zeros(1, 16, 64, dtype=dtype),
            cache_offset=torch.tensor([4], dtype=torch.int32),
            kv_mask=torch.zeros(1, 1, 16, box_ctx, dtype=dtype),
            k_cache=torch.zeros(shapes["k_cache"], dtype=dtype),
            v_cache=torch.zeros(shapes["v_cache"], dtype=dtype),
            conv_states=torch.zeros(shapes["conv_states"], dtype=dtype),
            rec_states=torch.zeros(shapes["rec_states"], dtype=dtype),
        )
        box_dyn = {
            "inputs_embeds": {1: s_box},
            "rope_cos": {1: s_box},
            "rope_sin": {1: s_box},
            "cache_offset": None,
            "kv_mask": {2: s_box},
            "k_cache": None,
            "v_cache": None,
            "conv_states": None,
            "rec_states": None,
        }

        def export_box(mod: torch.nn.Module) -> torch.export.ExportedProgram:
            with torch.no_grad():
                ep = torch.export.export(mod, args=(), kwargs=box_kwargs, dynamic_shapes=box_dyn)
            ep = ep.run_decompositions(decomp)
            remove_functionalization(ep)
            _clean_none_stack_traces(ep)
            return ep

        converter.add_pytorch_module(
            model.box_step_entrypoint().eval(),
            export_fn=export_box,
            externalize_modules=EXTERNALIZE_SPECS,
            input_names=("inputs_embeds", "rope_cos", "rope_sin", "cache_offset", "kv_mask"),
            state_names=("k_cache", "v_cache", "conv_states", "rec_states"),
            output_names=("readout_logits",),
            entrypoint_name="box_step",
        )

    register_custom_torch_lowering(converter)
    print("Converting to Core AI AIProgram...", flush=True)
    return converter.to_coreai()


def compile_aot(aimodel: Path, out_dir: Path, platform: str, arch: str, compute: str = "gpu") -> dict:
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
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    out_c = out_dir / f"{aimodel.stem}.{arch}.aimodelc"
    sz = dir_size_bytes(out_c) if out_c.exists() else 0
    return {
        "platform": platform,
        "arch": arch,
        "compute": compute,
        "rc": proc.returncode,
        "seconds": round(dt, 2),
        "bytes": sz,
        "gb": round(sz / (1024**3), 3),
        "path": str(out_c) if out_c.exists() else None,
        "stderr_tail": proc.stderr[-400:] if proc.returncode != 0 else "",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/h2o-lightning-4b-v2.0.3")
    ap.add_argument("--config", default="configs/dynamic_q4_km_attn6.yaml")
    ap.add_argument("--no-quant", action="store_true")
    ap.add_argument("--emb-fp16", action="store_true")
    ap.add_argument("--name", default="h2o_lightning_4b_backbone_q4km_attn6")
    ap.add_argument("--out-dir", default="exports/backbone")
    ap.add_argument("--max-decide-seq", type=int, default=16384)
    ap.add_argument("--box-ctx", type=int, default=4096)
    ap.add_argument("--no-box", action="store_true")
    ap.add_argument("--compile", default="", help="Optional comma-separated macOS:arch:compute specs, e.g. macOS:h16c:gpu")
    args = ap.parse_args()

    model_dir = ROOT / args.model_dir
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    model = H2ODynamicBackbone.from_local_checkpoint(
        model_dir, target_dtype=torch.float16, quantize_embeddings_int8=not args.emb_fp16
    )
    print(f"Loaded dynamic FP16 backbone in {time.time() - t0:.2f}s", flush=True)

    pal_audit: dict[str, object] = {"counts": {"fp16_unquant": 249}}
    if not args.no_quant:
        ensure_venv_ninja()
        pal_dict = yaml.safe_load((ROOT / args.config).read_text())
        pal_cfg = KMeansPalettizerConfig.from_dict(pal_dict)
        ex_s = 16
        ex_sel = torch.zeros(1, 1, ex_s, dtype=torch.float16)
        ex_sel[0, 0, ex_s - 1] = 1.0
        ex_inputs = (
            torch.randn(1, ex_s, model.config.hidden_size, dtype=torch.float16),
            torch.ones(1, ex_s, 64, dtype=torch.float16),
            torch.zeros(1, ex_s, 64, dtype=torch.float16),
            torch.zeros(1, 1, ex_s, ex_s, dtype=torch.float16),
            ex_sel,
        )
        tp0 = time.time()
        model = palettize_pytorch_model(model, ex_inputs, pal_cfg)
        pal_audit = audit_palettization(model)
        print(f"Palettized with {args.config} in {time.time() - tp0:.2f}s -> {pal_audit['counts']}", flush=True)

    # Eager two-way probe check
    serve_cfg = json.loads((model_dir / "serve_config.json").read_text())
    tok = load_h2o_tokenizer(model_dir)
    rv = build_readout_vocab(serve_cfg, tok)
    cal = YFRCalibrator(model_dir)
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
    S = len(ids)
    eager_probe = {}
    with torch.no_grad():
        ids_t = torch.tensor([ids], dtype=torch.int32)
        emb = model.embedder(ids_t)
        neg_inf = torch.finfo(torch.float16).min
        sel_probe = torch.zeros(1, 1, S, dtype=torch.float16)
        sel_probe[0, 0, S - 1] = 1.0
        for mode_name, bidir in (("two_way", True), ("one_way", False)):
            mask = (
                torch.zeros((1, 1, S, S), dtype=torch.float16)
                if bidir
                else torch.triu(torch.full((S, S), neg_inf, dtype=torch.float16), diagonal=1).view(1, 1, S, S)
            )
            logits, aux = model.core.forward_decide(emb, cos16, sin16, mask, sel_probe)
            lps = logits_to_option_logprobs(logits.float().numpy()[0], label_groups, rv["id_to_row"])
            p = probabilities(lps, 1.0)
            ans = format_calibrated_answer(
                "choice", names, descs, lps, serve_cfg,
                input_tokens=S, residual_4x2560_fp16=aux.to(torch.float16).numpy(), calibrator=cal,
            )
            eager_probe[mode_name] = {"raw_probs_t1": [round(x, 6) for x in p], "yfr": ans["probabilities"]}
            print(f"[Eager {mode_name}] T=1={[round(x, 6) for x in p]} Y_FR={ans['probabilities']}", flush=True)

    # Export .aimodel
    te0 = time.time()
    ai_prog = build_dynamic_ai_program(
        model,
        max_decide_seq=args.max_decide_seq,
        box_ctx=args.box_ctx,
        include_box=not args.no_box,
    )
    aimodel_path = out_dir / f"{args.name}.aimodel"
    ai_prog.save_asset(aimodel_path)
    sz = dir_size_bytes(aimodel_path)
    print(f"Saved {aimodel_path} in {time.time() - te0:.2f}s -> {sz / (1024**3):.3f} GB ({sz:,} B)", flush=True)

    compiles = []
    if args.compile:
        for spec in [s.strip() for s in args.compile.split(",") if s.strip()]:
            parts = spec.split(":")
            platform, arch = parts[0], parts[1]
            compute = parts[2] if len(parts) > 2 else "gpu"
            cdir = out_dir / f"aot_{platform.lower()}_{arch}"
            print(f"Compiling {platform}/{arch}/{compute}...", flush=True)
            r = compile_aot(aimodel_path, cdir, platform, arch, compute)
            print(f"  -> rc={r['rc']} size={r['gb']} GB ({r['bytes']:,} B) time={r['seconds']}s", flush=True)
            if r["stderr_tail"]:
                print(f"  stderr: {r['stderr_tail']}", flush=True)
            compiles.append(r)

    meta = {
        "name": args.name,
        "architecture": "dynamic_linear_gdu",
        "model_version": "v2.0.3",
        "quant_config": None if args.no_quant else args.config,
        "embeddings_dtype": "float16" if args.emb_fp16 else "int8",
        "palettization_audit": pal_audit,
        "eager_probe": eager_probe,
        "max_decide_seq": args.max_decide_seq,
        "box_ctx": None if args.no_box else args.box_ctx,
        "readout_vocab_size": len(rv["token_ids"]),
        "readout_token_ids": rv["token_ids"],
        "serve_config_sha256": sha256_file(model_dir / "serve_config.json"),
        "aimodel": aimodel_path.name,
        "aimodel_bytes": sz,
        "aimodel_gb": round(sz / (1024**3), 3),
        "compiles": compiles,
    }
    meta_path = out_dir / f"{args.name}_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"Wrote {meta_path}", flush=True)


if __name__ == "__main__":
    main()
