"""H2O-Lightning-4B v2.0.3 probability readout, Y_FR residual calibrator, noul_floor, and IDK rule."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .host import NOUL_POSITIVE_NAMES

RES_LAYERS = (10, 16, 21, 26)
RES_DIM = 2560
FEATURE_INDEX = [0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15]
FEATURES = [
    "log_top1",
    "margin",
    "entropy",
    "norm_entropy",
    "log_K",
    "is_yesno",
    "is_image",
    "log1p_input_tokens",
    "tw_gap_top1",
    "tw_tv",
    "tw_agree",
    "has_twoway",
    "rr_gap_top1",
    "rr_tv",
    "rr_disagree",
    "has_reread",
]
IDK_LABELS = (
    "i don't know",
    "i do not know",
    "don't know",
    "do not know",
    "dont know",
    "idk",
    "not sure",
    "i'm not sure",
    "i am not sure",
    "unsure",
    "no idea",
)
WIDE_MAX = 255
PROB_FLOOR = 1e-12


def _parse_temp_buckets(spec: Any) -> list[tuple[int, int, float]]:
    if isinstance(spec, (int, float)):
        return [(1, WIDE_MAX, float(spec))]
    out = []
    for k, v in spec.items():
        m = re.fullmatch(r"\s*(?:>=\s*(\d+)|(\d+)\s*(?:-\s*(\d+)|(\+))?)\s*", str(k))
        if not m:
            raise ValueError(f"Unsupported temperature bucket key: {k!r}")
        lo = int(m.group(1) or m.group(2))
        hi = WIDE_MAX if (m.group(1) or m.group(4)) else int(m.group(3) or lo)
        out.append((lo, hi, float(v)))
    return sorted(out)


def temperature_for(
    serve_config: dict[str, Any],
    qtype: str,
    n_options: int,
    *,
    is_image: bool = False,
) -> float:
    if is_image:
        buckets = _parse_temp_buckets(serve_config["image"]["temperature"])
    else:
        buckets = _parse_temp_buckets(serve_config["temperature"][qtype])
    for lo, hi, t in buckets:
        if lo <= n_options <= hi:
            return t
    return buckets[0][2]


def logits_to_option_logprobs(
    logits_full_or_readout: np.ndarray,
    label_token_id_groups: Sequence[Sequence[int]],
    id_to_row: dict[int, int] | None = None,
) -> list[float]:
    """Compute exact option log-probabilities (float32 log-sum-exp per label group, 1e-12 prob floor).

    Matches H2O shim's single-pass readout over the option labels.
    """
    logits = np.asarray(logits_full_or_readout, dtype=np.float64).reshape(-1)
    # Gather all option token logits first, then compute log-softmax over the option pool
    raw_groups: list[list[float]] = []
    all_vals: list[float] = []
    for grp in label_token_id_groups:
        gvals = []
        for tid in grp:
            idx = id_to_row[tid] if id_to_row is not None else tid
            v = float(logits[idx])
            gvals.append(v)
            all_vals.append(v)
        raw_groups.append(gvals)
    m = max(all_vals)
    exps = [[math.exp(v - m) for v in g] for g in raw_groups]
    total = sum(sum(g) for g in exps)
    probs = [max(sum(g) / total, PROB_FLOOR) for g in exps]
    s = sum(probs)
    probs = [p / s for p in probs]
    return [math.log(max(p, 1e-300)) for p in probs]


def probabilities(logprobs: Sequence[float], temperature: float) -> list[float]:
    t = max(float(temperature), 1e-3)
    v = [float(x) / t for x in logprobs]
    m = max(v)
    e = [math.exp(x - m) for x in v]
    s = sum(e)
    return [x / s for x in e]


def to_t1(p: Sequence[float], t: float) -> list[float]:
    q = [max(float(x), 1e-300) ** t for x in p]
    s = sum(q)
    return [x / s for x in q]


def confidence_score(p: Sequence[float]) -> float:
    n = len(p)
    if n < 2:
        return 1.0
    return float((max(p) - 1.0 / n) / (1.0 - 1.0 / n))


def commit_noul(p_yes: float, floor: float) -> float:
    if not floor:
        return p_yes
    if max(p_yes, 1.0 - p_yes) >= floor:
        return p_yes
    return floor if p_yes >= 0.5 else 1.0 - floor


def positive_noul_index(names: Sequence[str]) -> int:
    low = [str(n).lower() for n in names]
    if "true" in low:
        return low.index("true")
    return next((i for i, n in enumerate(low) if n in NOUL_POSITIVE_NAMES), 0)


def build_calhead_features(
    p1: Sequence[float],
    *,
    is_yesno: bool,
    is_image: bool,
    input_tokens: int,
    t_type: float,
    reads_probs: tuple[Sequence[float], Sequence[float]] | None = None,
) -> list[float]:
    """Exact 16-feature vector F matching calhead_head.py."""
    k = len(p1)
    srt = sorted(p1, reverse=True)
    ent = -sum(x * math.log(max(x, 1e-300)) for x in p1)
    top = max(range(k), key=p1.__getitem__)
    x = [
        math.log(max(srt[0], 1e-300)),
        srt[0] - (srt[1] if k > 1 else 0.0),
        ent,
        ent / math.log(k) if k > 1 else 0.0,
        math.log(k),
        float(is_yesno),
        float(is_image),
        math.log1p(max(input_tokens, 0)) if input_tokens >= 0 else -1.0,
        0.0,
        0.0,
        1.0,
        0.0,  # two-way block constant in fit
    ]
    if reads_probs is not None:
        pa = to_t1(reads_probs[0], t_type)
        pb = to_t1(reads_probs[1], t_type)
        am = max(range(len(pa)), key=pa.__getitem__)
        bm = max(range(len(pb)), key=pb.__getitem__)
        rr = [
            abs(pa[top] - pb[top]),
            0.5 * sum(abs(a - b) for a, b in zip(pa, pb)),
            1.0 - float(am == bm),
            1.0,
        ]
    else:
        rr = [0.0, 0.0, 0.0, 0.0]
    return x + rr


class YFRCalibrator:
    """Byte-exact implementation of H2O-Lightning-4B's Y_FR residual calibrator."""

    def __init__(self, model_dir: str | Path) -> None:
        root = Path(model_dir)
        manifest_path = root / "calhead_4b_yfr.json"
        raw = manifest_path.read_bytes()
        self.manifest_md5 = hashlib.md5(raw).hexdigest()
        d = json.loads(raw)
        if d.get("kind") != "Y_FR" or d.get("feature_index") != FEATURE_INDEX or d.get("features") != FEATURES:
            raise ValueError("Y_FR manifest mismatch")
        r = d.get("residual") or {}
        if tuple(int(x) for x in r.get("layers") or ()) != RES_LAYERS or int(r.get("dim", 0)) != RES_DIM:
            raise ValueError(f"Y_FR residual spec mismatch: {r}")

        wp = root / d["weights"]
        w_md5 = hashlib.md5(wp.read_bytes()).hexdigest()
        if w_md5 != d["weights_md5"]:
            raise ValueError(f"Y_FR weights md5 mismatch: {w_md5} != {d['weights_md5']}")
        self.weights_md5 = w_md5

        z = np.load(wp, allow_pickle=False)
        self.d = int(z["d"])
        self.ep = int(z["ep"])
        self.zlo = float(z["zlo"])
        self.zhi = float(z["zhi"])
        self.pmu = z["pca_mu"].astype(np.float32)
        self.psd = z["pca_sd"].astype(np.float32)
        self.pmean = z["pca_mean"]
        self.pcomp = z["pca_comp"][: self.d]
        self.smu = z["scale_mu"]
        self.ssd = z["scale_sd"]
        self.bmu = z["base_mu"]
        self.bsd = z["base_sd"]
        self.bth = z["base_th"]
        n_layers = int(z["n_layers"])
        n_nets = int(z["n_nets"])
        self.nets = [
            [(z[f"net{n}_W{k}"], z[f"net{n}_b{k}"]) for k in range(n_layers)]
            for n in range(n_nets)
        ]

    def z(self, x16: Sequence[float], residual_4x2560_fp16: np.ndarray) -> float:
        r = np.asarray(residual_4x2560_fp16, dtype=np.float16).reshape(1, -1)
        if r.shape[1] != len(RES_LAYERS) * RES_DIM:
            raise ValueError(f"Expected {len(RES_LAYERS) * RES_DIM} residual values, got {r.shape[1]}")
        f = np.asarray([x16[i] for i in FEATURE_INDEX], dtype=np.float64).reshape(1, -1)
        zs = (r.astype(np.float32) - self.pmu) / self.psd
        pc = (zs - self.pmean) @ self.pcomp.T
        x = np.column_stack([f, pc])
        zb = np.clip(
            np.column_stack([np.ones(1), (x - self.bmu) / self.bsd]) @ self.bth,
            self.zlo,
            self.zhi,
        )
        if self.ep <= 0:
            return float(zb[0])
        xs = (x - self.smu) / self.ssd
        outs = []
        for layers in self.nets:
            h = xs
            for k, (w, b) in enumerate(layers):
                h = h @ w.T + b
                if k < len(layers) - 1:
                    h = np.tanh(h)
            outs.append(h[:, 0])
        return float(np.clip(zb + np.mean(outs, 0), self.zlo, self.zhi)[0])

    def apply(
        self,
        p1: Sequence[float],
        x16: Sequence[float],
        residual_4x2560_fp16: np.ndarray,
    ) -> tuple[list[float], float]:
        beta = math.exp(self.z(x16, residual_4x2560_fp16))
        q = [max(float(v), 1e-300) ** beta for v in p1]
        s = sum(q)
        return [v / s for v in q], beta


def idk_option(names: Sequence[str], descs: Sequence[str]) -> str | None:
    def norm(x: Any) -> str:
        return " ".join(str(x or "").replace("’", "'").lower().split()).strip(" .!?\"'()[]")

    hits = [n for n, d in zip(names, descs) if norm(d) in IDK_LABELS or norm(n) in IDK_LABELS]
    return hits[0] if len(hits) == 1 else None


def format_calibrated_answer(
    qtype: str,
    names: Sequence[str],
    descs: Sequence[str],
    logprobs: Sequence[float],
    serve_config: dict[str, Any],
    *,
    is_image: bool = False,
    input_tokens: int = 0,
    residual_4x2560_fp16: np.ndarray | None = None,
    calibrator: YFRCalibrator | None = None,
    reads_probs: tuple[Sequence[float], Sequence[float]] | None = None,
    threshold: float | None = None,
    apply_idk: bool = False,
    apply_floor: bool = True,
) -> dict[str, Any]:
    """Full H2O v2.0.3 post-processing pipeline: T_type -> Y_FR -> noul_floor -> idk."""
    if qtype == "noul":
        t_idx = positive_noul_index(names)
        order = [t_idx] + [j for j in range(len(names)) if j != t_idx]
        names = [names[j] for j in order]
        descs = [descs[j] for j in order]
        logprobs = [logprobs[j] for j in order]

    t_type = temperature_for(serve_config, qtype, len(names), is_image=is_image)
    p = probabilities(logprobs, t_type)

    beta_used: float | None = None
    if calibrator is not None and residual_4x2560_fp16 is not None and qtype in ("choice", "noul"):
        p1 = to_t1(p, t_type)
        x16 = build_calhead_features(
            p1,
            is_yesno=(qtype == "noul"),
            is_image=is_image,
            input_tokens=input_tokens,
            t_type=t_type,
            reads_probs=reads_probs,
        )
        p, beta_used = calibrator.apply(p1, x16, residual_4x2560_fp16)

    if qtype == "noul":
        floor = float(serve_config.get("noul_floor", 0.801)) if apply_floor else 0.0
        py = commit_noul(float(p[0]), floor)
        ans: dict[str, Any] = {"type": "noul", "noul": py}
        if threshold is not None:
            ans["threshold"] = float(threshold)
            ans["decision"] = bool(py >= float(threshold))
        if beta_used is not None:
            ans["_beta"] = beta_used
        return ans

    if qtype == "score":
        return {
            "type": "score",
            "score": float(sum(i * x for i, x in enumerate(p))),
            "legend": {str(i): d for i, d in enumerate(descs)},
            "probabilities": {str(i): float(x) for i, x in enumerate(p)},
            "confidence": confidence_score(p),
        }

    k = max(range(len(p)), key=p.__getitem__)
    ans = {
        "type": "choice",
        "choice": names[k],
        "probabilities": {n: float(x) for n, x in zip(names, p)},
        "confidence": confidence_score(p),
    }
    if beta_used is not None:
        ans["_beta"] = beta_used

    if apply_idk:
        idk = idk_option(names, descs)
        cutoff = float((serve_config.get("idk") or {}).get("cutoff", 0.80))
        if idk is not None and cutoff > 0:
            probs_map = ans["probabilities"]
            real = {n: float(v) for n, v in probs_map.items() if n != idk}
            s = sum(real.values())
            rn = {n: (v / s if s > 0 else 1.0 / len(real)) for n, v in real.items()}
            top = max(rn.values())
            ans["idk"] = {"option": idk, "below": cutoff, "top_real": top, "abstained": top < cutoff}
            if top < cutoff:
                new_p = {n: (cutoff if n == idk else (1.0 - cutoff) * rn[n]) for n in probs_map}
                ans["choice"] = idk
                ans["probabilities"] = new_p
                ans["confidence"] = confidence_score(list(new_p.values()))
    return ans
