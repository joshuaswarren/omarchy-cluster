"""Unified-memory detection for DGX Spark (NVIDIA GB10) and Apple M4/M5/M6 chip names."""
from omarchy_cluster import facts


def test_nvidia_gb10_unified_memory_detected(monkeypatch):
    monkeypatch.setattr(facts.platform, "system", lambda: "Linux")
    monkeypatch.setattr(facts, "_apple_chip_code", lambda: None)
    monkeypatch.setattr(facts.shutil, "which", lambda cmd: "/usr/bin/nvidia-smi" if cmd == "nvidia-smi" else None)
    monkeypatch.setattr(facts, "_run", lambda cmd, timeout=6: "NVIDIA GB10, [N/A]\n")
    assert facts._is_unified_nvidia_linux() is True
    assert facts._is_unified_memory() is True


def test_discrete_nvidia_gpu_is_not_unified(monkeypatch):
    monkeypatch.setattr(facts.platform, "system", lambda: "Linux")
    monkeypatch.setattr(facts, "_apple_chip_code", lambda: None)
    monkeypatch.setattr(facts.shutil, "which", lambda cmd: "/usr/bin/nvidia-smi" if cmd == "nvidia-smi" else None)
    monkeypatch.setattr(facts, "_run", lambda cmd, timeout=6: "NVIDIA GeForce RTX 5060 Ti, 16303 MiB\n")
    assert facts._is_unified_nvidia_linux() is False
    assert facts._is_unified_memory() is False


def test_mixed_discrete_and_integrated_nvidia_is_not_unified(monkeypatch):
    monkeypatch.setattr(facts.platform, "system", lambda: "Linux")
    monkeypatch.setattr(facts, "_apple_chip_code", lambda: None)
    monkeypatch.setattr(facts.shutil, "which", lambda cmd: "/usr/bin/nvidia-smi" if cmd == "nvidia-smi" else None)
    monkeypatch.setattr(
        facts,
        "_run",
        lambda cmd, timeout=6: "NVIDIA GB10, [N/A]\nNVIDIA GeForce RTX 5060 Ti, 16303 MiB\n",
    )
    assert facts._is_unified_nvidia_linux() is False
    assert facts._is_unified_memory() is False


def test_missing_or_empty_nvidia_smi_is_not_unified(monkeypatch):
    monkeypatch.setattr(facts.platform, "system", lambda: "Linux")
    monkeypatch.setattr(facts, "_apple_chip_code", lambda: None)
    monkeypatch.setattr(facts.shutil, "which", lambda cmd: None)
    assert facts._is_unified_nvidia_linux() is False
    monkeypatch.setattr(facts.shutil, "which", lambda cmd: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(facts, "_run", lambda cmd, timeout=6: "")
    assert facts._is_unified_nvidia_linux() is False


def test_apple_m5_max_and_m6_chip_names_and_unified(monkeypatch):
    monkeypatch.setattr(facts.platform, "system", lambda: "Linux")
    monkeypatch.setattr(facts, "_apple_chip_code", lambda: "t6050")
    assert facts.chip() == "Apple M5 Max"
    assert facts._is_unified_memory() is True

    monkeypatch.setattr(facts, "_apple_chip_code", lambda: "t8152")
    assert facts.chip() == "Apple M6"
    assert facts._is_unified_memory() is True
