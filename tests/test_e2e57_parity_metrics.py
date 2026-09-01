import importlib.util
import json
from pathlib import Path

import pytest
import torch


SCRIPT = Path(__file__).resolve().parents[1] / "native" / "tests" / "parity_e2e57.py"


@pytest.fixture(scope="module")
def parity():
    spec = importlib.util.spec_from_file_location("e2e57_parity_metrics", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_identical_nonzero_costs_pass_with_explicit_metrics(parity):
    costs = torch.tensor([[0.25, -0.5, 0.75], [-0.5, 0.125, 0.25]])
    result = parity.compare_scores(costs, costs)
    assert result["passed"]
    assert result["failures"] == []
    assert result["max_abs_error"] == 0
    assert result["relative_l2_error"] == 0
    assert result["cosine_similarity"] == pytest.approx(1)
    assert result["top1_agreement"] == 1
    assert result["reference_top1_margins"] == [0.75, 0.625]
    assert result["stable_top1_rows"] == 2
    assert result["native_nonzero_rows"] == 2


def test_all_zero_outputs_cannot_pass_parity(parity):
    result = parity.compare_scores(torch.zeros(2, 24), torch.zeros(2, 24))
    assert result["finite"]
    assert not result["passed"]
    assert "native_zero_output" in result["failures"]
    assert "reference_zero_output" in result["failures"]


@pytest.mark.parametrize("side", ["native", "reference"])
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
def test_nonfinite_either_side_fails_and_report_is_strict_json(parity, side, bad_value):
    native = torch.ones(2, 24)
    reference = native.clone()
    (native if side == "native" else reference)[0, 0] = bad_value
    result = parity.compare_scores(native, reference)
    assert not result["finite"]
    assert not result["passed"]
    assert f"{side}_nonfinite" in result["failures"]
    assert result["max_abs_error"] is None
    json.dumps(result, allow_nan=False)


def test_previous_point_two_acceptance_does_not_hide_large_absolute_error(parity):
    reference = torch.tensor([[0.25, -0.5, 0.75]])
    result = parity.compare_scores(reference + 0.1, reference)
    assert not result["passed"]
    assert "absolute_error" in result["failures"]
    assert result["thresholds"]["max_abs_error"] == 0.025


def test_relative_error_rejects_small_absolute_but_wrong_scale(parity):
    reference = torch.tensor([[0.001, 0.002, 0.003]])
    result = parity.compare_scores(2 * reference, reference)
    assert result["max_abs_error"] < 0.025
    assert result["cosine_similarity"] == pytest.approx(1)
    assert result["relative_l2_error"] == pytest.approx(1)
    assert not result["passed"]
    assert "relative_l2_error" in result["failures"]


def test_cost_top1_uses_argmin_and_exposes_unstable_small_margins(parity):
    reference = torch.tensor([[0.0, 0.25, 0.5], [0.0, 0.001, 0.5]])
    native = torch.tensor([[0.001, 0.25, 0.5], [0.002, 0.0, 0.5]])
    result = parity.compare_scores(native, reference)
    assert result["passed"]
    assert result["top1_agreement"] == 0.5
    assert result["stable_top1_rows"] == 1
    assert result["stable_top1_mismatches"] == 0
    assert result["reference_top1_margins"] == pytest.approx([0.25, 0.001])


def test_native_epsilon_oracle_changes_only_rmsnorm_and_restores_defaults(parity):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = torch.nn.RMSNorm(4)
            self.manual_rescale_eps = 1e-6

        def forward(self, value):
            return self.norm(value) + self.manual_rescale_eps

    model = Model()
    value = torch.full((2, 4), 0.01)
    raw, matched, contract = parity.reference_pair(model, value, rms_eps=1e-5)
    expected_raw = torch.nn.functional.rms_norm(value, (4,), eps=None) + 1e-6
    expected_matched = torch.nn.functional.rms_norm(value, (4,), eps=1e-5) + 1e-6
    torch.testing.assert_close(raw, expected_raw, rtol=0, atol=0)
    torch.testing.assert_close(matched, expected_matched, rtol=0, atol=0)
    assert not torch.equal(raw, matched)
    assert model.norm.eps is None
    assert model.manual_rescale_eps == 1e-6
    assert contract["oracle_name"] == "native_epsilon"
    assert contract["native_rms_eps"] == 1e-5
    assert contract["raw_rms_eps_counts"] == {"None": 1}
    assert contract["manual_rescale_eps"] == 1e-6


def test_legacy_cli_arguments_preserved_and_eps_is_explicit(parity):
    args = parity.parse_args(["source", "model.so", "launch_name", "result.json"])
    assert args.launch_symbol == "launch_name"
    assert args.output_name == "result.json"
    assert args.rms_eps == 1e-5
    assert args.max_abs_error == 0.025
    assert parity.parse_args(["source", "model.so", "--rms-eps", "1e-7"]).rms_eps == 1e-7


def test_reference_eps_restored_even_when_oracle_raises(parity):
    class FailingModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = torch.nn.RMSNorm(4, eps=0.0003)

        def forward(self, value):
            if self.norm.eps == 1e-5:
                raise RuntimeError("oracle failure")
            return self.norm(value)

    model = FailingModel()
    with pytest.raises(RuntimeError, match="oracle failure"):
        parity.reference_pair(model, torch.ones(1, 4), rms_eps=1e-5)
    assert model.norm.eps == 0.0003


@pytest.mark.parametrize(
    "raw_shift,oracle_shift,status,raw_pass,native_pass",
    [
        (0.1, 0.0, "parity_native_epsilon_only", False, True),
        (0.0, 0.0, "parity_native_epsilon_and_raw_default", True, True),
        (0.0, 0.1, "parity_failed", True, False),
    ],
)
def test_report_keeps_raw_and_native_epsilon_outcomes_separate(
    parity, raw_shift, oracle_shift, status, raw_pass, native_pass
):
    native = torch.tensor([[0.25, -0.5, 0.75]])
    result = parity.parity_report(native, native + raw_shift, native + oracle_shift)
    assert result["status"] == status
    assert result["raw_default_parity_pass"] is raw_pass
    assert result["native_epsilon_parity_pass"] is native_pass
    assert result["passed"] is native_pass
    assert result["references"]["raw_default"]["passed"] is raw_pass
    assert result["references"]["native_epsilon"]["passed"] is native_pass
    json.dumps(result, allow_nan=False)


def test_explicit_report_paths_do_not_get_rebased_into_kaggle(parity, tmp_path):
    assert parity.resolve_report_path("nested/report.json", kaggle_working=tmp_path) == Path("nested/report.json")
    absolute = tmp_path / "absolute.json"
    assert parity.resolve_report_path(str(absolute), kaggle_working=tmp_path) == absolute
    assert parity.resolve_report_path("legacy.json", kaggle_working=tmp_path) == tmp_path / "legacy.json"
    assert parity.resolve_report_path("local.json", kaggle_working=tmp_path / "missing") == Path("local.json")
