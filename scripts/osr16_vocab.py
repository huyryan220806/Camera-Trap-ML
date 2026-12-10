"""Vocabulary residual analyses for SWG-16 open-set recognition.

Subcommands:
  encode-text  Encode the animal vocabulary of speciesnet_labels.txt with BioCLIP 2.5's
               text tower only (run with outputs/c14_20261122/env/Scripts/python.exe).
  part1        Post-hoc vocabulary ablation of frozen SpeciesNet gres on test
               (run with .venv/Scripts/python.exe).
  part2        BioCLIP 2.5 vocabulary residual (bgres) evaluation.
               --split val  evaluates known validation images only and writes PROTOCOL_v2.draft.json.
               --split test refuses unless reports/osr16/vocab/PROTOCOL_v2.json exists and matches.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp, softmax

sys.path.insert(0, str(Path(__file__).resolve().parent))
import osr16_analysis as A  # noqa: E402
import osr16_eval as E  # noqa: E402

VOCAB_REPORT = E.ROOT / "reports/osr16/vocab"
VOCAB_OUT = E.ROOT / "outputs/osr16_vocab"
BIOCLIP_DIR = E.ROOT / "outputs/c24/bioclip25/weights"
BIOCLIP_WEIGHTS = BIOCLIP_DIR / "open_clip_model.safetensors"
BIOCLIP_CONFIG = BIOCLIP_DIR / "open_clip_config.json"
BIOCLIP_SHA = "ac2e37c2f89ef8e6b889176a9a3f418970ad9db15a218bd29e3321e95c46ae97"
TEXT_NPZ = VOCAB_OUT / "bioclip_text.npz"
TEXT_JSON = VOCAB_OUT / "bioclip_text.json"
LOCK_FILE = VOCAB_REPORT / "PROTOCOL_v2.json"
DRAFT_FILE = VOCAB_REPORT / "PROTOCOL_v2.draft.json"

RANDOM_SEEDS = (43, 44, 45, 46, 47)
COMBO_BASES = ("energy", "msp", "knn", "maha++", "vim")
PROMPT_TEMPLATE = (
    "a photo of Animalia <Phylum> <Class> <Order> <Family> <Genus> <species> "
    "with common name <common>."
)
PHYLUM = {
    "mammalia": "Chordata",
    "aves": "Chordata",
    "reptilia": "Chordata",
    "amphibia": "Chordata",
    "arachnida": "Arthropoda",
    "insecta": "Arthropoda",
    "diplopoda": "Arthropoda",
    "malacostraca": "Arthropoda",
    "gastropoda": "Mollusca",
}


# ------------------------------------------------------------------ vocabulary & prompts
def is_animal_row(row):
    """Return (keep, reason_if_dropped) for one split line of speciesnet_labels.txt."""
    cls, _, _, genus, species, common = row[1:7]
    if cls == "":
        return False, f"non-animal / empty taxonomy ({common})"
    if genus == "homo" and species == "sapiens":
        return False, "human"
    if cls not in PHYLUM:
        raise ValueError(f"Unexpected taxonomic class in speciesnet_labels.txt: {row}")
    return True, None


def format_prompt(row):
    """BioCLIP taxonomic prompt for one animal row of speciesnet_labels.txt."""
    cls = row[1]
    parts = ["Animalia", PHYLUM[cls]]
    parts.extend(x.capitalize() for x in row[1:5] if x)
    if row[5]:
        parts.append(row[5].lower())
    common = row[6].strip()
    suffix = f" with common name {common}." if common else "."
    return f"a photo of {' '.join(parts)}{suffix}"


def animal_vocab(tax, idx16):
    """Filter speciesnet_labels.txt to animal rows and build fixed BioCLIP prompts."""
    kept_sn_idx, prompts, dropped = [], [], []
    for i, row in enumerate(tax):
        keep, reason = is_animal_row(row)
        if keep:
            kept_sn_idx.append(i)
            prompts.append(format_prompt(row))
        else:
            dropped.append({
                "sn_index": i,
                "uuid": row[0],
                "common": row[6],
                "raw": ";".join(row),
                "reason": reason,
            })
    pos = {sn_i: v_i for v_i, sn_i in enumerate(kept_sn_idx)}
    missing = [int(i) for i in idx16 if int(i) not in pos]
    if missing:
        raise ValueError(f"Known species missing from animal vocabulary: {missing}")
    idx16_vocab = np.array([pos[int(i)] for i in idx16], dtype=np.int64)
    return np.array(kept_sn_idx, dtype=np.int64), idx16_vocab, prompts, dropped


# ------------------------------------------------------------------ removal sets & gres
def removal_sets(tax, idx16, kept_sn_idx=None, random_seeds=RANDOM_SEEDS):
    """Build R_species, R_genus, R_family, and 5-seed R_random, never dropping idx16."""
    acc = A.accept_sets(tax)
    known = set(int(i) for i in idx16)
    r_sp_raw = set().union(*(named for named, _ in acc.values()))
    r_species = r_sp_raw - known
    genera = {tax[i][4] for i in r_sp_raw if tax[i][4]}
    r_genus = (r_sp_raw | {i for i, t in enumerate(tax) if t[4] and t[4] in genera}) - known
    families = {tax[i][3] for i in r_sp_raw if tax[i][3]}
    r_family = (r_genus | {i for i, t in enumerate(tax) if t[3] and t[3] in families}) - known

    if kept_sn_idx is None:
        n = len(tax)
        known_v = known
        to_v = lambda s: sorted(s)
    else:
        pos = {int(sn_i): v_i for v_i, sn_i in enumerate(kept_sn_idx)}
        if not known.issubset(pos):
            raise ValueError("Known idx16 not all present in kept_sn_idx")
        if not r_family.issubset(pos):
            raise ValueError(f"Removal taxa unexpectedly dropped from vocab: {sorted(r_family - set(pos))}")
        n = len(kept_sn_idx)
        known_v = {pos[i] for i in known}
        to_v = lambda s: sorted(pos[i] for i in s)

    out = {
        "full": [],
        "R_species": to_v(r_species),
        "R_genus": to_v(r_genus),
        "R_family": to_v(r_family),
    }
    pool = np.array(sorted(set(range(n)) - known_v), dtype=np.int64)
    n_rand = len(out["R_genus"])
    for seed in random_seeds:
        rng = np.random.default_rng(seed)
        out[f"R_random_s{seed}"] = sorted(int(x) for x in rng.choice(pool, size=n_rand, replace=False))

    for name, drop in out.items():
        if set(drop) & known_v:
            raise ValueError(f"Removal set {name} intersects known idx16")
    if not (set(out["R_species"]) <= set(out["R_genus"]) <= set(out["R_family"])):
        raise ValueError("Nested removal set invariant violated")
    return out


def vocab_gres(logits, idx16, drop=()):
    """logsumexp(z[idx16]) - logsumexp(z[keep]) with dropped columns removed from denominator."""
    logits = np.asarray(logits, dtype=np.float64)
    idx16 = np.asarray(idx16, dtype=np.int64)
    n_cols = logits.shape[1]
    drop_set = set(int(i) for i in drop)
    if any(i < 0 or i >= n_cols for i in drop_set):
        raise ValueError("Drop index out of range")
    if drop_set & set(idx16.tolist()):
        raise ValueError("Removal set must not intersect known idx16")
    if not drop_set:
        return logsumexp(logits[:, idx16], axis=1) - logsumexp(logits, axis=1)
    keep = np.array([i for i in range(n_cols) if i not in drop_set], dtype=np.int64)
    return logsumexp(logits[:, idx16], axis=1) - logsumexp(logits[:, keep], axis=1)


# ------------------------------------------------------------------ protocol v2 guard
def vocab_binding():
    """SHA-256 binding of script, helpers, inputs, and encoded BioCLIP text embeddings."""
    ver = json.loads((E.FEAT / "features.json").read_bytes())
    return {
        "script": E.sha(Path(__file__)),
        "eval_script": E.sha(Path(E.__file__)),
        "analysis_script": E.sha(Path(A.__file__)),
        "rows": ver["rows_sha256"],
        "features": ver["files"],
        "speciesnet_labels": E.sha(E.FEAT / "features/speciesnet_labels.txt"),
        "bioclip_weights": E.sha(BIOCLIP_WEIGHTS),
        "bioclip_config": E.sha(BIOCLIP_CONFIG),
        "bioclip_text_npz": E.sha(TEXT_NPZ),
        "bioclip_text_json": E.sha(TEXT_JSON),
        "osr_manifest": E.sha(E.ROOT / "data/processed/swg16_osr_v1_1/manifest.jsonl"),
        "known_manifest": E.sha(E.ROOT / "data/processed/swg16_v1_1/manifest.jsonl"),
    }


def check_protocol_v2(lock_path, boot, now_binding=None):
    """Refuse Part 2 test evaluation unless lock_path exists and matches binding & boot."""
    lock_path = Path(lock_path)
    if not lock_path.is_file():
        raise SystemExit(
            f"Lock the protocol ({lock_path}) before scoring Part 2 on test."
        )
    proto = json.loads(lock_path.read_bytes())
    if now_binding is None:
        now_binding = vocab_binding()
    if proto.get("binding") != now_binding or proto.get("boot") != boot:
        raise SystemExit(
            f"Protocol v2 binding differs from the locked one: "
            f"boot {proto.get('boot')} vs {boot}; binding match={proto.get('binding') == now_binding}"
        )
    return proto


# ------------------------------------------------------------------ encode-text (BioCLIP 2.5)
def cmd_encode_text(a):
    import open_clip
    import torch
    from open_clip.model import _build_text_tower
    from safetensors import safe_open

    weights_sha = E.sha(BIOCLIP_WEIGHTS)
    if weights_sha != BIOCLIP_SHA:
        raise ValueError(f"BioCLIP weights SHA mismatch: {weights_sha} != {BIOCLIP_SHA}")
    cfg = json.loads(BIOCLIP_CONFIG.read_bytes())["model_cfg"]
    if cfg != open_clip.get_model_config("ViT-H-14"):
        raise ValueError("BioCLIP open_clip_config.json differs from ViT-H-14")

    tax = A.taxonomy()
    idx16 = E.sn_indices()
    kept_sn_idx, idx16_vocab, prompts, dropped = animal_vocab(tax, idx16)
    print(f"Vocabulary: {len(kept_sn_idx)} animal rows kept, {len(dropped)} dropped.")
    for d in dropped:
        print(f"  dropped [{d['sn_index']}]: {d['raw']} ({d['reason']})")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_fp16 = device == "cuda"
    with torch.device("meta"):
        text_tower = _build_text_tower(cfg["embed_dim"], cfg["text_cfg"])
    with safe_open(str(BIOCLIP_WEIGHTS), framework="pt", device="cpu") as f:
        tensors = {
            k: (f.get_tensor(k).half() if use_fp16 else f.get_tensor(k))
            for k in f.keys()
            if not k.startswith("visual.") and k != "logit_scale"
        }
        logit_scale_log = float(f.get_tensor("logit_scale").float().item())
    text_tower.load_state_dict(tensors, strict=True, assign=True)
    mask = text_tower.build_causal_mask()
    text_tower.register_buffer("attn_mask", mask.half() if use_fp16 else mask, persistent=False)
    text_tower = text_tower.eval().requires_grad_(False).to(device)
    logit_scale = float(np.exp(logit_scale_log))

    tokenize = open_clip.get_tokenizer("ViT-H-14")
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(prompts), a.batch_size):
            toks = tokenize(prompts[start:start + a.batch_size]).to(device)
            emb = torch.nn.functional.normalize(text_tower(toks).float(), dim=-1)
            chunks.append(emb.cpu().numpy())
    text_emb = np.concatenate(chunks, axis=0).astype(np.float32)
    if not np.isfinite(text_emb).all():
        raise ValueError("Non-finite BioCLIP text embeddings")
    np.testing.assert_allclose(np.linalg.norm(text_emb, axis=1), 1.0, atol=1e-5)

    VOCAB_OUT.mkdir(parents=True, exist_ok=True)
    np.savez(
        TEXT_NPZ,
        text_emb=text_emb,
        kept_sn_idx=kept_sn_idx,
        idx16_vocab=idx16_vocab,
        logit_scale=np.float64(logit_scale),
        logit_scale_log=np.float64(logit_scale_log),
        prompts=np.array(prompts),
    )
    meta = {
        "model": "imageomics/bioclip-2.5-vith14 (text tower only)",
        "device": device,
        "dtype": "float16" if use_fp16 else "float32",
        "batch_size": a.batch_size,
        "weights_sha256": weights_sha,
        "config_sha256": E.sha(BIOCLIP_CONFIG),
        "labels_sha256": E.sha(E.FEAT / "features/speciesnet_labels.txt"),
        "text_npz_sha256": E.sha(TEXT_NPZ),
        "prompt_template": PROMPT_TEMPLATE,
        "phylum_map": PHYLUM,
        "n_total_rows": len(tax),
        "n_kept": int(len(kept_sn_idx)),
        "n_dropped": int(len(dropped)),
        "dropped_rows": dropped,
        "logit_scale": logit_scale,
        "logit_scale_log": logit_scale_log,
        "known16_prompts": [
            {"class_id": ci, "sn_index": int(idx16[ci]), "vocab_index": int(idx16_vocab[ci]),
             "prompt": prompts[int(idx16_vocab[ci])]}
            for ci in range(len(idx16))
        ],
    }
    TEXT_JSON.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {TEXT_NPZ} shape={text_emb.shape} logit_scale={logit_scale:.6f} (exp({logit_scale_log:.5f}))")
    print(f"Saved {TEXT_JSON}")


# ------------------------------------------------------------------ Part 1: SpeciesNet ablation
def evaluate_ablation_scores(fr, scores_ev, draws, loc_inv, base_key="full"):
    """Evaluate AUROC/FPR95 + paired bootstrap vs base_key across image and sequence levels."""
    k, u = ~fr.unknown, fr.unknown
    masks = {lv: (u if lv == "all" else fr.level == lv) for lv in A.LEVELS}
    lk = loc_inv[k]
    out = {}
    for agg in ("image", "sequence"):
        agg_vecs = {}
        for name, v in scores_ev.items():
            s = fr.image(v)
            agg_vecs[name] = s if agg == "image" else fr.sequence(s)
        boot_base = {lv: A.boot_auroc(agg_vecs[base_key][k], agg_vecs[base_key][masks[lv]],
                                      lk, loc_inv[masks[lv]], draws)
                     for lv in A.LEVELS}
        rows = {}
        for name, s in agg_vecs.items():
            rec = {}
            for lv in A.LEVELS:
                m = masks[lv]
                pt = E.auroc(s[k], s[m])
                b = boot_base[lv] if name == base_key else A.boot_auroc(s[k], s[m], lk, loc_inv[m], draws)
                rec[f"auroc_{lv}"] = pt
                rec[f"auroc_{lv}_ci"] = A.ci(b)
                rec[f"fpr95_{lv}"] = E.fpr95(s[k], s[m])
                if name != base_key:
                    d = b - boot_base[lv]
                    rec[f"delta_{lv}"] = float(pt - rows[base_key][f"auroc_{lv}"]
                                               if base_key in rows
                                               else pt - E.auroc(agg_vecs[base_key][k], agg_vecs[base_key][m]))
                    rec[f"delta_{lv}_ci"] = A.ci(d)
                    rec[f"delta_{lv}_p"] = A.boot_p(d)
            rows[name] = rec
        # Summarize R_random across the 5 seeds
        r_names = [n for n in scores_ev if n.startswith("R_random_s")]
        summary = {"seeds": list(RANDOM_SEEDS)}
        for lv in A.LEVELS:
            vals = [rows[n][f"auroc_{lv}"] for n in r_names]
            dels = [rows[n][f"delta_{lv}"] for n in r_names]
            fprs = [rows[n][f"fpr95_{lv}"] for n in r_names]
            summary[f"auroc_{lv}_mean"] = float(np.mean(vals))
            summary[f"auroc_{lv}_range"] = [float(np.min(vals)), float(np.max(vals))]
            summary[f"delta_{lv}_mean"] = float(np.mean(dels))
            summary[f"delta_{lv}_range"] = [float(np.min(dels)), float(np.max(dels))]
            summary[f"fpr95_{lv}_mean"] = float(np.mean(fprs))
            summary[f"fpr95_{lv}_range"] = [float(np.min(fprs)), float(np.max(fprs))]
        rows["R_random_summary"] = summary
        out[agg] = rows
    return out


def cmd_part1(a):
    rows, arr = E.load()
    tax = A.taxonomy()
    idx16 = E.sn_indices()
    split_of = np.array([r["split"] for r in rows])
    ev = np.isin(split_of, ["test", "osr"])
    fr = A.Frame(rows, ev)
    sn_logits = arr["speciesnet"]["logits"].astype(np.float64)
    rsets = removal_sets(tax, idx16)

    # Compute ablated gres on ALL crops, then slice ev for Frame aggregation
    scores_all = {name: vocab_gres(sn_logits, idx16, drop) for name, drop in rsets.items()}
    scores_ev = {name: v[ev] for name, v in scores_all.items()}
    draws, loc_inv = A.draws_like_eval(fr, a.boot)
    results = evaluate_ablation_scores(fr, scores_ev, draws, loc_inv, base_key="full")

    # Cross-check full gres against the once-scored reports/osr16/osr16_test.json
    test_ref = json.loads((E.REPORT / "osr16_test.json").read_bytes())
    if a.boot == test_ref["boot"]:
        for r in test_ref["results"]:
            if r["head"] == "sn_zs" and r["score"] == "gres":
                got = results[r["agg"]]["full"]
                for lv in A.LEVELS:
                    if abs(got[f"auroc_{lv}"] - r[f"auroc_{lv}"]) > 1e-12:
                        raise SystemExit(f"Full gres AUROC mismatch on {r['agg']} {lv}")
                    if not np.allclose(got[f"auroc_{lv}_ci"], r[f"auroc_{lv}_ci"], atol=1e-12):
                        raise SystemExit(f"Full gres CI mismatch on {r['agg']} {lv}")

    aves_non16 = {i for i, t in enumerate(tax) if t[1] == "aves"} - set(int(i) for i in idx16)
    set_sizes = {k: len(v) for k, v in rsets.items()}
    out = {
        "purpose": "Post-hoc vocabulary ablation of frozen SpeciesNet gres on SWG-16 test+osr",
        "source_binding": E.binding(),
        "script_sha256": E.sha(Path(__file__)),
        "boot": a.boot,
        "seed": E.SEED,
        "random_seeds": list(RANDOM_SEEDS),
        "n_vocab_total": len(tax),
        "n_known": len(idx16),
        "removal_set_sizes": set_sizes,
        "aves_breakdown": {
            "non_known_aves": len(aves_non16),
            "R_species_non_aves": len(set(rsets["R_species"]) - aves_non16),
            "R_genus_non_aves": len(set(rsets["R_genus"]) - aves_non16),
            "R_family_non_aves": len(set(rsets["R_family"]) - aves_non16),
        },
        "caveat": (
            "Dropping rows from the softmax denominator does not remove what the SpeciesNet "
            "backbone learned during training."
        ),
        "results": results,
    }
    VOCAB_REPORT.mkdir(parents=True, exist_ok=True)
    path = VOCAB_REPORT / "part1_sn_ablation.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"Wrote {path}")
    for agg in ("image", "sequence"):
        print(f"\n=== Part 1: SpeciesNet gres ablation ({agg}) ===")
        for name in ("full", "R_species", "R_genus", "R_family"):
            r = results[agg][name]
            d_str = "" if name == "full" else f"  delta_all={r['delta_all']:+.4f} p={r['delta_all_p']:.4f}"
            print(f"  {name:10s} (drop={set_sizes[name]:4d})  "
                  f"all {r['auroc_all']:.3f} [{r['auroc_all_ci'][0]:.3f},{r['auroc_all_ci'][1]:.3f}]  "
                  f"near {r['auroc_near']:.3f}  mid {r['auroc_mid']:.3f}  far {r['auroc_far']:.3f}{d_str}")
        rs = results[agg]["R_random_summary"]
        print(f"  {'R_random':10s} (drop={set_sizes['R_genus']:4d})  "
              f"all {rs['auroc_all_mean']:.3f} [{rs['auroc_all_range'][0]:.3f}..{rs['auroc_all_range'][1]:.3f}]  "
              f"near {rs['auroc_near_mean']:.3f}  mid {rs['auroc_mid_mean']:.3f}  far {rs['auroc_far_mean']:.3f}  "
              f"delta_all={rs['delta_all_mean']:+.4f}")


# ------------------------------------------------------------------ Part 2: BioCLIP 2.5 bgres
def dist_stats(x):
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return {"n": 0}
    qs = np.quantile(x, [0.05, 0.25, 0.50, 0.75, 0.95])
    return {
        "n": int(len(x)),
        "mean": float(x.mean()),
        "std": float(x.std()),
        "min": float(x.min()),
        "q05": float(qs[0]),
        "q25": float(qs[1]),
        "median": float(qs[2]),
        "q75": float(qs[3]),
        "q95": float(qs[4]),
        "max": float(x.max()),
        "median_mass16": float(np.median(np.exp(x))),
    }


def load_text_embeddings():
    if not TEXT_NPZ.is_file() or not TEXT_JSON.is_file():
        raise SystemExit(
            f"Missing {TEXT_NPZ} or {TEXT_JSON}. Run encode-text first with the BioCLIP env."
        )
    meta = json.loads(TEXT_JSON.read_bytes())
    if E.sha(TEXT_NPZ) != meta["text_npz_sha256"]:
        raise ValueError("bioclip_text.npz SHA-256 differs from bioclip_text.json")
    with np.load(TEXT_NPZ, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}, meta


def build_bio_lin(rows, arr, need_mask):
    """Fit bio_lin identically to osr16_eval.build() and compute scores on need_mask (plus train)."""
    split_of = np.array([r["split"] for r in rows])
    y = np.array([r["class_id"] for r in rows])
    tr, va = split_of == "train", split_of == "val"
    x = arr["bioclip"]["features"].astype(np.float64)
    f, c = E.fit_lr(x[tr], y[tr], x[va], y[va])
    z = f(x)
    t = E.temperature(z[va], y[va])
    zt = z / t
    sc = E.output_scores(zt)
    coef = np.linalg.lstsq(np.c_[x[tr], np.ones(tr.sum())], z[tr], rcond=None)[0]
    fs = E.FeatureScores(x[tr], y[tr], 16, (coef[:-1].T, coef[-1]), sc["energy"][tr])
    for k, v in fs(x[need_mask], sc["energy"][need_mask]).items():
        full = np.full(len(x), np.nan)
        full[need_mask] = v
        sc[k] = full
    return sc, softmax(zt, 1), {"C": c, "T": t}


def cmd_part2(a):
    # Guard test split BEFORE touching any test/osr features
    proto = None
    if a.split == "test":
        proto = check_protocol_v2(LOCK_FILE, a.boot)

    rows, arr = E.load()
    txt, txt_meta = load_text_embeddings()
    tax = A.taxonomy()
    idx16_sn = E.sn_indices()
    kept_sn_idx = txt["kept_sn_idx"]
    idx16_vocab = txt["idx16_vocab"]
    txt_emb = E.l2n(txt["text_emb"].astype(np.float64))
    logit_scale = float(txt["logit_scale"])
    rsets = removal_sets(tax, idx16_sn, kept_sn_idx=kept_sn_idx)

    split_of = np.array([r["split"] for r in rows])
    y = np.array([r["class_id"] for r in rows])
    va = split_of == "val"
    need = va if a.split == "val" else (split_of != "train")

    sc_lin, p_lin, bio_lin_info = build_bio_lin(rows, arr, need)
    img_crop = E.l2n(arr["bioclip"]["crop"].astype(np.float64))

    # Compute zero-shot logits ONLY on `need` rows (on val, test/osr rows are never touched)
    z_need = logit_scale * (img_crop[need] @ txt_emb.T)
    z_full_idx = np.flatnonzero(need)
    va_in_need = va[need]
    z16_va = z_need[va_in_need][:, idx16_vocab]
    t_zs = E.temperature(z16_va, y[va])
    val_choices = {"bio_lin": bio_lin_info, "bio_zs": {"T": t_zs}}

    if a.split == "test" and proto.get("val_choices") != val_choices:
        raise SystemExit(f"Val-chosen bio_lin/bio_zs C/T differ from locked PROTOCOL_v2.json: {val_choices}")

    bgres_variants = {}
    for name, drop in rsets.items():
        arr_v = np.full(len(rows), np.nan)
        arr_v[z_full_idx] = vocab_gres(z_need, idx16_vocab, drop)
        bgres_variants[name] = arr_v
    bgres_full = bgres_variants["full"]

    # Val known crop z-score statistics (mean, std with ddof=0, matching osr16_eval.build)
    zstats = {}
    for k in ("msp", "maxlogit", "energy", "negent", "maha++", "knn", "nnguide", "vim"):
        v = sc_lin[k][va]
        zstats[f"bio_lin:{k}"] = {"mean": float(v.mean()), "std": float(v.std())}
    for name, v_all in bgres_variants.items():
        v = v_all[va]
        key = "bgres" if name == "full" else f"bgres_{name}"
        zstats[key] = {"mean": float(v.mean()), "std": float(v.std())}

    # Add bgres and bio_lin + bgres combos (z-scored on val known crops)
    sc_lin["bgres"] = bgres_full
    for k in COMBO_BASES:
        ak, gk = sc_lin[k], bgres_full
        sc_lin[f"{k}+bgres"] = (ak - ak[va].mean()) / ak[va].std() + (gk - gk[va].mean()) / gk[va].std()

    if a.split == "val":
        run_part2_val(rows, va, y, z_need, idx16_vocab, t_zs, sc_lin, p_lin,
                      bgres_variants, rsets, zstats, val_choices, txt_meta)
    else:
        run_part2_test(rows, split_of, z_need, z_full_idx, idx16_vocab, t_zs, sc_lin, p_lin,
                       bgres_variants, rsets, zstats, val_choices, txt_meta, a.boot)


def run_part2_val(rows, va, y, z_va, idx16_vocab, t_zs, sc_lin, p_lin,
                  bgres_variants, rsets, zstats, val_choices, txt_meta):
    from sklearn.metrics import f1_score

    fr = A.Frame(rows, va)
    assert not fr.unknown.any(), "Val split must contain only known images"
    z16_va = z_va[:, idx16_vocab]
    p16_raw_crop = softmax(z16_va, 1)
    p16_cal_crop = softmax(z16_va / t_zs, 1)
    p_all_crop = softmax(z_va, 1)

    # Crop-level 16-way zero-shot
    pred_crop = z16_va.argmax(1)
    corr_crop = (pred_crop == y[va])
    bgres_crop = bgres_variants["full"][va]

    zs_summary = {
        "crop": {
            "n_crops": int(va.sum()),
            "acc_16": float(corr_crop.mean()),
            "macro_f1_16": float(f1_score(y[va], pred_crop, average="macro")),
            "top1_all2495_correct": float((z_va.argmax(1) == idx16_vocab[y[va]]).mean()),
            "bgres_all": dist_stats(bgres_crop),
            "bgres_correct": dist_stats(bgres_crop[corr_crop]),
            "bgres_wrong": dist_stats(bgres_crop[~corr_crop]),
            "bgres_correct_vs_wrong_auroc": E.auroc(bgres_crop[corr_crop], bgres_crop[~corr_crop]),
            "aurc_bgres": E.aurc(bgres_crop, corr_crop.astype(float)),
        }
    }
    p_all_img = fr.image(p_all_crop)
    top1_all_img = p_all_img.argmax(1)
    bgres_img = fr.image(bgres_crop)

    for agg in ("image", "sequence"):
        p_raw = fr.image(p16_raw_crop)
        p_cal = fr.image(p16_cal_crop)
        bg = bgres_img
        if agg == "sequence":
            p_raw = fr.sequence(p_raw)
            p_cal = fr.sequence(p_cal)
            bg = fr.sequence(bg)
        pred_raw = p_raw.argmax(1)
        pred_cal = p_cal.argmax(1)
        corr_raw = (pred_raw == fr.y)
        corr_cal = (pred_cal == fr.y)
        rec = {
            "n_images": int(len(fr.y)),
            "acc_16_raw": float(corr_raw.mean()),
            "macro_f1_16_raw": float(f1_score(fr.y, pred_raw, average="macro")),
            "acc_16_temp_scaled": float(corr_cal.mean()),
            "macro_f1_16_temp_scaled": float(f1_score(fr.y, pred_cal, average="macro")),
            "bgres_all": dist_stats(bg),
            "bgres_correct": dist_stats(bg[corr_raw]),
            "bgres_wrong": dist_stats(bg[~corr_raw]),
            "bgres_correct_vs_wrong_auroc": E.auroc(bg[corr_raw], bg[~corr_raw]),
            "aurc_bgres": E.aurc(bg, corr_raw.astype(float)),
        }
        if agg == "image":
            rec["top1_all2495_correct"] = float((top1_all_img == idx16_vocab[fr.y]).mean())
            rec["top1_in_known16"] = float(np.isin(top1_all_img, idx16_vocab).mean())
        zs_summary[agg] = rec

    # Check bio_lin val numbers match reports/osr16/osr16_val.json
    val_ref = json.loads((E.REPORT / "osr16_val.json").read_bytes())
    bio_lin_ref = val_ref["heads"]["bio_lin"]
    if bio_lin_ref["C"] != val_choices["bio_lin"]["C"] or abs(bio_lin_ref["T"] - val_choices["bio_lin"]["T"]) > 1e-12:
        raise SystemExit(f"bio_lin val C/T mismatch vs osr16_val.json: {val_choices['bio_lin']} vs {bio_lin_ref}")

    bio_lin_val = {}
    for agg in ("image", "sequence"):
        p = fr.image(p_lin[va])
        if agg == "sequence":
            p = fr.sequence(p)
        pred = p.argmax(1)
        corr = (pred == fr.y).astype(float)
        scores_aurc = {}
        for k, v in sc_lin.items():
            s = fr.image(v[va])
            if agg == "sequence":
                s = fr.sequence(s)
            scores_aurc[k] = E.aurc(s, corr)
        bio_lin_val[agg] = {
            "acc": float(corr.mean()),
            "macro_f1": float(f1_score(fr.y, pred, average="macro")),
            "aurc": scores_aurc,
        }

    # Verify bgres ablation variants on val known images
    bgres_ablation_val = {}
    for name, v_all in bgres_variants.items():
        s_img = fr.image(v_all[va])
        bgres_ablation_val[name] = {
            "n_dropped": len(rsets[name]),
            "crop": dist_stats(v_all[va]),
            "image": dist_stats(s_img),
        }

    VOCAB_REPORT.mkdir(parents=True, exist_ok=True)
    val_out = {
        "split": "val",
        "note": "Validation known images only; no unknown or test images were scored.",
        "binding": vocab_binding(),
        "val_choices": val_choices,
        "vocab": {
            "n_total_rows": txt_meta["n_total_rows"],
            "n_kept": txt_meta["n_kept"],
            "n_dropped": txt_meta["n_dropped"],
            "dropped_rows": txt_meta["dropped_rows"],
            "prompt_template": PROMPT_TEMPLATE,
            "logit_scale": txt_meta["logit_scale"],
            "logit_scale_log": txt_meta["logit_scale_log"],
        },
        "bio_zs_val": zs_summary,
        "bio_lin_val": bio_lin_val,
        "val_zscore_stats": zstats,
        "bgres_ablation_val_known": bgres_ablation_val,
    }
    val_path = VOCAB_REPORT / "part2_bioclip_val.json"
    val_path.write_text(json.dumps(val_out, indent=1, ensure_ascii=False), encoding="utf-8")

    # Write PROTOCOL_v2.draft.json (NEVER PROTOCOL_v2.json!)
    draft = {
        "status": "DRAFT (not locked; reviewer must inspect and lock as PROTOCOL_v2.json before running --split test)",
        "purpose": "SWG-16 open-set BioCLIP 2.5 vocabulary residual (bgres) evaluation on test + osr pool",
        "binding": vocab_binding(),
        "boot": 4000,
        "seed": E.SEED,
        "random_seeds": list(RANDOM_SEEDS),
        "prompt_template": PROMPT_TEMPLATE,
        "phylum_map": PHYLUM,
        "vocab_size": txt_meta["n_kept"],
        "n_dropped_rows": txt_meta["n_dropped"],
        "dropped_rows": txt_meta["dropped_rows"],
        "logit_scale": txt_meta["logit_scale"],
        "logit_scale_log": txt_meta["logit_scale_log"],
        "image_embedding": "outputs/swg16_v1_1/features/bioclip.npz['crop'] (L2-normalised)",
        "bio_lin_embedding": "outputs/swg16_v1_1/features/bioclip.npz['features'] (identical to osr16_eval.py)",
        "removal_set_sizes": {k: len(v) for k, v in rsets.items() if not k.startswith("R_random_s")}
        | {"R_random": len(rsets["R_genus"])},
        "val_choices": val_choices,
        "val_zscore_stats": {k: zstats[k] for k in ["bgres"] + [f"bio_lin:{b}" for b in COMBO_BASES]},
        "scores_to_report": {
            "bio_zs": [
                "msp", "maxlogit", "energy", "negent", "bgres",
                "bgres_R_species", "bgres_R_genus", "bgres_R_family", "bgres_R_random (5 seeds, mean & range)",
            ],
            "bio_lin": [
                "msp", "maxlogit", "energy", "negent", "maha++", "knn", "nnguide", "vim",
                "bgres", "energy+bgres", "msp+bgres", "knn+bgres", "maha+++bgres", "vim+bgres",
            ],
        },
        "aggregation": [
            "image (mean over own-label crops)",
            "sequence (mean over images sharing seq_id in pooled test+osr)",
        ],
        "primary": "AUROC known-test vs unknown, all and per level near/mid/far, with 4000-draw paired location bootstrap 95% CI",
        "hypotheses": {
            "V1": "bgres beats BioCLIP's best base score (maha++) on all levels.",
            "V2": "gres / bgres keep AUROC above the best non-vocabulary score after removing R_species.",
        },
        "selection_rule": (
            "Nothing chosen on unknown images; prompt template fixed before viewing any numbers; "
            "bio_lin C/T and combo z-score mean/std fitted on val known crops only."
        ),
    }
    DRAFT_FILE.write_text(json.dumps(draft, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"Wrote {val_path}")
    print(f"Wrote {DRAFT_FILE}")
    print(f"\n=== Part 2 VAL (known images only, n={zs_summary['image']['n_images']}) ===")
    print(f"  bio_zs 16-way acc: crop={zs_summary['crop']['acc_16']:.4f}  "
          f"image(raw)={zs_summary['image']['acc_16_raw']:.4f} (F1={zs_summary['image']['macro_f1_16_raw']:.4f})  "
          f"seq(raw)={zs_summary['sequence']['acc_16_raw']:.4f} (F1={zs_summary['sequence']['macro_f1_16_raw']:.4f})")
    print(f"  bio_zs top-1 over all 2495 classes (image): {zs_summary['image']['top1_all2495_correct']:.4f} "
          f"(top-1 in known16: {zs_summary['image']['top1_in_known16']:.4f})")
    c_im, w_im = zs_summary["image"]["bgres_correct"], zs_summary["image"]["bgres_wrong"]
    print(f"  bgres (image) correct (n={c_im['n']}): mean={c_im['mean']:.3f} median={c_im['median']:.3f} "
          f"std={c_im['std']:.3f} median_mass16={c_im['median_mass16']:.4f}")
    print(f"  bgres (image) wrong   (n={w_im['n']}): mean={w_im['mean']:.3f} median={w_im['median']:.3f} "
          f"std={w_im['std']:.3f} median_mass16={w_im['median_mass16']:.4f}")
    print(f"  bgres correct vs wrong AUROC (image): {zs_summary['image']['bgres_correct_vs_wrong_auroc']:.4f}")
    print(f"  bio_lin val acc: image={bio_lin_val['image']['acc']:.4f}  seq={bio_lin_val['sequence']['acc']:.4f}")


def run_part2_test(rows, split_of, z_need, z_full_idx, idx16_vocab, t_zs, sc_lin, p_lin,
                   bgres_variants, rsets, zstats, val_choices, txt_meta, boot):
    """Guarded test evaluation path (only runs after PROTOCOL_v2.json is locked by reviewer)."""
    ev = np.isin(split_of, ["test", "osr"])
    zt16_need = z_need[:, idx16_vocab] / t_zs
    sc_zs = {}
    for k, v in E.output_scores(zt16_need).items():
        full = np.full(len(rows), np.nan)
        full[z_full_idx] = v
        sc_zs[k] = full
    sc_zs["bgres"] = bgres_variants["full"]
    for name, v in bgres_variants.items():
        if name != "full":
            sc_zs[f"bgres_{name}"] = v
    p_zs = np.full((len(rows), len(idx16_vocab)), np.nan)
    p_zs[z_full_idx] = softmax(zt16_need, 1)
    crop_scores = {"bio_zs": sc_zs, "bio_lin": sc_lin}
    crop_probs = {"bio_zs": p_zs, "bio_lin": p_lin}

    res = E.evaluate(rows, ev, crop_scores, crop_probs, boot, np.random.default_rng(E.SEED))
    fr = A.Frame(rows, ev)
    draws, loc_inv = A.draws_like_eval(fr, boot)
    ablation = evaluate_ablation_scores(
        fr, {name: v[ev] for name, v in bgres_variants.items()}, draws, loc_inv, base_key="full"
    )
    # Paired tests for V1 (bgres - bio_lin maha++) and V2 (bgres_R_species - bio_lin maha++)
    k, u = ~fr.unknown, fr.unknown
    masks = {lv: (u if lv == "all" else fr.level == lv) for lv in A.LEVELS}
    lk = loc_inv[k]
    paired = {}
    for agg in ("image", "sequence"):
        get_v = lambda v: (fr.image(v[ev]) if agg == "image" else fr.sequence(fr.image(v[ev])))
        s_maha = get_v(sc_lin["maha++"])
        s_bg = get_v(bgres_variants["full"])
        s_sp = get_v(bgres_variants["R_species"])
        paired[agg] = {}
        for tag, sa, sb in (("V1_bgres_minus_maha++", s_bg, s_maha),
                            ("V2_bgres_R_species_minus_maha++", s_sp, s_maha)):
            paired[agg][tag] = {}
            for lv in A.LEVELS:
                m = masks[lv]
                ba = A.boot_auroc(sa[k], sa[m], lk, loc_inv[m], draws)
                bb = A.boot_auroc(sb[k], sb[m], lk, loc_inv[m], draws)
                d = ba - bb
                paired[agg][tag][lv] = {
                    "delta": float(E.auroc(sa[k], sa[m]) - E.auroc(sb[k], sb[m])),
                    "ci": A.ci(d),
                    "p": A.boot_p(d),
                }

    out = {
        "split": "test",
        "boot": boot,
        "seed": E.SEED,
        "binding": vocab_binding(),
        "val_choices": val_choices,
        "val_zscore_stats": zstats,
        "vocab_size": txt_meta["n_kept"],
        "results": res,
        "bgres_ablation": ablation,
        "paired_hypotheses": paired,
    }
    VOCAB_REPORT.mkdir(parents=True, exist_ok=True)
    path = VOCAB_REPORT / "part2_bioclip_test.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"Wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_enc = sub.add_parser("encode-text", help="Encode animal vocabulary with BioCLIP 2.5 text tower")
    p_enc.add_argument("--batch-size", type=int, default=64)

    p_p1 = sub.add_parser("part1", help="Part 1: SpeciesNet gres vocabulary ablation (post-hoc on test)")
    p_p1.add_argument("--boot", type=int, default=4000)

    p_p2 = sub.add_parser("part2", help="Part 2: BioCLIP 2.5 bgres (val, or guarded test)")
    p_p2.add_argument("--split", choices=["val", "test"], required=True)
    p_p2.add_argument("--boot", type=int, default=0)

    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if a.cmd == "encode-text":
        cmd_encode_text(a)
    elif a.cmd == "part1":
        cmd_part1(a)
    elif a.cmd == "part2":
        cmd_part2(a)


if __name__ == "__main__":
    main()
