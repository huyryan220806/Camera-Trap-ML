"""Build the small Colab kit for MCA-16: no images, only frozen SpeciesNet embeddings.

Writes outputs/mca16_kit/{rows.json, embeddings.npz, head.npz, mca16_colab.py, kit.json} and
outputs/mca16_kit.zip (+ .sha256). head.npz holds the EXACT Google dense layer (1280x2498) taken from
the SHA-checked checkpoint, plus the 16 target indices. Run in outputs/c14_20261122/env.
"""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "outputs/speciesnet_colab_deps")]
FEAT = ROOT / "outputs/swg16_v1_1"
KIT = ROOT / "outputs/mca16_kit"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    import speciesnet_swg_colab as swg
    from osr16_eval import sn_indices
    if KIT.exists():
        raise SystemExit(f"{KIT} exists; delete it to rebuild")
    KIT.mkdir(parents=True)
    ver = json.loads((FEAT / "features.json").read_bytes())
    if sha(FEAT / "rows.json") != ver["rows_sha256"] or sha(FEAT / "features/speciesnet.npz") != ver["files"]["speciesnet"]:
        raise ValueError("Features changed since verify")
    keep = ("crop_id", "image_id", "split", "label", "class_id", "osr_level", "location", "seq_id")
    rows = [{k: r[k] for k in keep} for r in json.loads((FEAT / "rows.json").read_bytes())]
    (KIT / "rows.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    with np.load(FEAT / "features/speciesnet.npz") as s:
        np.testing.assert_array_equal(s["crop_ids"], [r["crop_id"] for r in rows])
        emb, logits = s["embedding"].astype(np.float32), s["logits"]
    np.savez(KIT / "embeddings.npz", crop_ids=np.array([r["crop_id"] for r in rows]), embedding=emb)
    net, _ = swg.model(FEAT, False, "cpu")  # SHA-checked Google release
    w = net.initializers.onnx_initializer_135.detach().numpy().T.copy()  # (2498, 1280)
    b = net.initializers.onnx_initializer_136.detach().numpy().copy()
    np.testing.assert_allclose(emb[:256] @ w.T + b, logits[:256], atol=2e-3, rtol=1e-4)
    idx = sn_indices()
    np.savez(KIT / "head.npz", weight=w, bias=b, idx16=idx)
    shutil.copy(ROOT / "scripts/mca16_colab.py", KIT / "mca16_colab.py")
    info = {"rows": len(rows), "files": {f.name: sha(f) for f in sorted(KIT.iterdir())},
            "source_features": ver, "speciesnet_model_sha256": swg.MODEL_SHA}
    (KIT / "kit.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    z = ROOT / "outputs/mca16_kit.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(KIT.iterdir()):
            zf.write(f, f"mca16_kit/{f.name}")
    z.with_suffix(".zip.sha256").write_text(f"{sha(z)}  mca16_kit.zip\n", encoding="ascii")
    print(json.dumps({"zip": str(z), "bytes": z.stat().st_size, "sha256": sha(z)}, indent=1))


if __name__ == "__main__":
    main()
