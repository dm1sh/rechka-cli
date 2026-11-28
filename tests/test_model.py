import hashlib

from rechka import model


def test_gigaam_v4_pins_match_android():
    assert [(f.name, f.size_bytes, f.sha256) for f in model.FILES] == [
        (
            "gigaam_v4_e2e_rnnt_encoder_int8.onnx",
            239_885_452,
            "55a182f536b0c61eb1bb67214600967858ba4646fb68fe3bcb70549029a65ad8",
        ),
        (
            "gigaam_v4_e2e_rnnt_decoder.onnx",
            4_600_129,
            "f665598c4e271dfe1641106751bf895dc02517c4ff98a35a2c2a7f2b6b990e17",
        ),
        (
            "gigaam_v4_e2e_rnnt_joint.onnx",
            2_712_897,
            "0d7888efb5cc6a07d04c4bbe9a5fe87951d16abf687bc11fdfb2046cae753228",
        ),
        (
            "gigaam_v4_e2e_rnnt_tokens.txt",
            9_982,
            "4af4f59269ff664ea6a55838b12fa0cb5e07bd5e019202b4d38b3fbc9275e923",
        ),
    ]
    assert model.TOTAL_BYTES == 247_208_460


def test_verify_reports_missing_size_and_hash_problems(tmp_path, monkeypatch):
    digest = hashlib.sha256(b"abc").hexdigest()
    specs = tuple(
        model.ModelFile(name, 3, digest)
        for name in ("valid", "short", "corrupt", "missing")
    )
    monkeypatch.setattr(model, "FILES", specs)
    (tmp_path / "valid").write_bytes(b"abc")
    (tmp_path / "short").write_bytes(b"x")
    (tmp_path / "corrupt").write_bytes(b"xyz")

    fast = {problem.name: problem.detail for problem in model.verify_model(tmp_path)}
    assert set(fast) == {"short", "missing"}
    assert "wrong size" in fast["short"]
    assert fast["missing"] == "missing"
    full = {
        problem.name: problem.detail
        for problem in model.verify_model(tmp_path, full_hash=True)
    }
    assert set(full) == {"short", "corrupt", "missing"}
    assert full["corrupt"] == "SHA-256 mismatch"
