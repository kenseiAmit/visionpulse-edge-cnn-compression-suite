import csv
import json
from pathlib import Path
import torch
import pytest
from visionpulse.mobile_bench import select_quant_engine

ROOT = Path(__file__).resolve().parents[1]


def test_master_benchmark_stats_integrity():
    with open(ROOT / "stats/master_benchmarks.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 20
    data = json.loads((ROOT / "stats/master_benchmarks.json").read_text(encoding="utf-8"))
    assert len(data) >= 20


@pytest.mark.parametrize(
    "artifact_name",
    [
        "pipeline2_champion_int8_torchscript.pt",
        "pipeline3_ultratiny_600kb.pt",
    ],
)
def test_bundled_torchscript_models_run_inference(artifact_name):
    torch.backends.quantized.engine = select_quant_engine()
    model_path = ROOT / "deployable_models" / artifact_name
    assert model_path.exists()
    model = torch.jit.load(str(model_path), map_location="cpu").eval()
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 10)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize(
    "mobile_artifact",
    [
        "visionpulse_mobile_xnnpack.pt",
        "visionpulse_mobile_lite.ptl",
    ],
)
def test_mobile_xnnpack_and_lite_artifacts_present(mobile_artifact):
    p = ROOT / "deployable_models" / mobile_artifact
    assert p.exists()
    assert p.stat().st_size > 1_500_000
