"""Tests for scripts/osr16_vocab.py (ablated gres, removal sets, prompts, test guard)."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import osr16_analysis as A  # noqa: E402
import osr16_eval as E  # noqa: E402
import osr16_vocab as V  # noqa: E402


def _manual_lse(x):
    m = x.max(axis=1, keepdims=True)
    return m[:, 0] + np.log(np.exp(x - m).sum(axis=1))


def test_vocab_gres_matches_manual_logsumexp():
    rng = np.random.default_rng(7)
    logits = rng.normal(scale=3.0, size=(5, 6))
    idx16 = [1, 4]
    drop = [0, 3]
    keep = [1, 2, 4, 5]

    got_drop = V.vocab_gres(logits, idx16, drop=drop)
    expected_drop = _manual_lse(logits[:, idx16]) - _manual_lse(logits[:, keep])
    np.testing.assert_allclose(got_drop, expected_drop, rtol=1e-12, atol=1e-12)

    got_full = V.vocab_gres(logits, idx16, drop=())
    expected_full = _manual_lse(logits[:, idx16]) - _manual_lse(logits)
    np.testing.assert_allclose(got_full, expected_full, rtol=1e-12, atol=1e-12)

    # Dropping columns from denominator can only increase (or maintain) gres
    assert np.all(got_drop >= got_full - 1e-12)

    # Never allow dropping a known index or an out-of-range index
    with pytest.raises(ValueError):
        V.vocab_gres(logits, idx16, drop=[4])
    with pytest.raises(ValueError):
        V.vocab_gres(logits, idx16, drop=[6])


def test_guard_refuses_missing_and_mismatched_protocol_v2(tmp_path):
    lock = tmp_path / "PROTOCOL_v2.json"
    now = {"script": "aaa", "rows": "bbb"}

    # Missing file -> refuses
    with pytest.raises(SystemExit):
        V.check_protocol_v2(lock, boot=4000, now_binding=now)

    # Mismatched binding -> refuses
    lock.write_text(json.dumps({"binding": {"script": "wrong", "rows": "bbb"}, "boot": 4000}), encoding="utf-8")
    with pytest.raises(SystemExit):
        V.check_protocol_v2(lock, boot=4000, now_binding=now)

    # Mismatched boot -> refuses
    lock.write_text(json.dumps({"binding": now, "boot": 100}), encoding="utf-8")
    with pytest.raises(SystemExit):
        V.check_protocol_v2(lock, boot=4000, now_binding=now)

    # Exact match -> allowed
    lock.write_text(json.dumps({"binding": now, "boot": 4000}), encoding="utf-8")
    proto = V.check_protocol_v2(lock, boot=4000, now_binding=now)
    assert proto["binding"] == now


def test_cli_part2_test_refuses_without_locked_protocol():
    assert not V.LOCK_FILE.exists(), "PROTOCOL_v2.json must not exist during draft/val phase"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts/osr16_vocab.py"), "part2", "--split", "test", "--boot", "4000"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "PROTOCOL_v2.json" in (proc.stderr + proc.stdout)


def test_removal_sets_and_animal_vocab_invariants():
    tax = A.taxonomy()
    idx16 = E.sn_indices()
    known = set(int(i) for i in idx16)

    # Full SpeciesNet removal sets
    r_sn = V.removal_sets(tax, idx16)
    assert set(r_sn["R_species"]) <= set(r_sn["R_genus"]) <= set(r_sn["R_family"])
    for name, drop in r_sn.items():
        assert not (set(drop) & known), f"{name} intersected known idx16"
    rand_sets = [set(r_sn[f"R_random_s{s}"]) for s in V.RANDOM_SEEDS]
    assert all(len(s) == len(r_sn["R_genus"]) for s in rand_sets)
    assert len({frozenset(s) for s in rand_sets}) == len(V.RANDOM_SEEDS)

    # Animal vocabulary filtering and BioCLIP prompt formatting
    kept, idx16_v, prompts, dropped = V.animal_vocab(tax, idx16)
    assert len(dropped) == 3
    assert {d["common"] for d in dropped} == {"human", "vehicle", "blank"}
    assert len(kept) == len(tax) - 3
    assert len(prompts) == len(kept)
    # Prompt format checks: full species, genus-only, empty common name, invertebrate
    assert prompts[int(idx16_v[0])] == (
        "a photo of Animalia Chordata Mammalia Artiodactyla Cervidae "
        "Muntiacus vuquangensis with common name large-antlered muntjac."
    )
    assert prompts[int(idx16_v[9])] == (
        "a photo of Animalia Chordata Mammalia Carnivora Mustelidae "
        "Melogale with common name ferret badger species."
    )
    assert all("  " not in p and "with common name ." not in p for p in prompts)
    assert V.format_prompt(tax[59]) == (
        "a photo of Animalia Chordata Mammalia Rodentia Muridae Hylomyscus stella."
    )
    assert V.format_prompt(tax[828]) == (
        "a photo of Animalia Arthropoda Insecta with common name insect."
    )

    # Mapped BioCLIP removal sets match exact counts and never touch idx16_v
    r_bio = V.removal_sets(tax, idx16, kept_sn_idx=kept)
    assert len(r_bio["R_species"]) == len(r_sn["R_species"])
    assert len(r_bio["R_genus"]) == len(r_sn["R_genus"])
    assert len(r_bio["R_family"]) == len(r_sn["R_family"])
    for name, drop in r_bio.items():
        assert not (set(drop) & set(idx16_v.tolist()))
