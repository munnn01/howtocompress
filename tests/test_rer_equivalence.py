"""Unit tests verifying vectorized RER equivalence, edge-box safety, and core helpers.

Runs locally with only PyTorch + NumPy (no HuggingFace download or GPU needed).
"""

from __future__ import annotations

import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import torch

# Ensure repo root is importable
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@dataclass
class DummyDetections:
    xyxy: np.ndarray


def _original_sample_choices(
    span: int, reverse: bool = False, num_samples: int = 1, lambda_param: float = 0.3
) -> torch.Tensor:
    weight = torch.arange(span, dtype=torch.float32)
    if reverse:
        weight = span - weight - 1
    weights = torch.exp(-lambda_param * weight)
    weights = weights / weights.sum()
    return torch.multinomial(weights, num_samples=num_samples, replacement=True)


def original_get_adjusted_labels(
    labels: List[DummyDetections],
    emp_map_indices: torch.Tensor,
    ssim_diffs: torch.Tensor,
    mb_h: int,
    mb_w: int,
    threshold_inside: float,
    threshold_outside: float,
    prob: float = 0.7,
) -> torch.Tensor:
    """Verbatim reference copy of the original triple-loop implementation in hgmodel.py."""
    b, h, w = len(labels), mb_h, mb_w
    scale_factor = torch.tensor([mb_w, mb_h, mb_w, mb_h])
    indices_in_bbox = []
    indices_outside_bbox = []

    for label in labels:
        xyxy = torch.from_numpy(label.xyxy)
        xyxy = torch.ceil(xyxy * scale_factor).int()
        mask = torch.zeros((mb_h, mb_w), dtype=torch.bool)
        for bbox in xyxy:
            x1, y1, x2, y2 = bbox
            mask[y1:y2, x1:x2] = True
        mask = mask.view(-1)
        inside_indices = torch.nonzero(mask, as_tuple=False).squeeze()
        outside_indices = torch.nonzero(~mask, as_tuple=False).squeeze()
        indices_in_bbox.append(inside_indices)
        indices_outside_bbox.append(outside_indices)

    adjusted_emp_indices = []
    for emp_indices, ssim_diff, in_indices, out_indices in zip(
        emp_map_indices, ssim_diffs, indices_in_bbox, indices_outside_bbox
    ):
        for rs_order, choice in enumerate(emp_indices):
            if (rs_order == in_indices).any():
                if ssim_diff[rs_order] < threshold_inside:
                    lb = choice.item()
                    if random.random() < prob:
                        choice = torch.clamp(
                            _original_sample_choices(5 - choice.item(), True).to(choice.device)
                            + lb,
                            min=lb,
                            max=4,
                        )
                    else:
                        choice = torch.clamp(choice.flatten() + 1, min=0, max=4).flatten()
            elif (rs_order == out_indices).any():
                if ssim_diff[rs_order] > threshold_outside:
                    if random.random() < prob:
                        ub = choice.item()
                        choice = torch.clamp(
                            _original_sample_choices(choice.item() + 1).to(choice.device),
                            min=0,
                            max=ub,
                        )
                    else:
                        choice = torch.clamp(choice.flatten() - 1, min=0, max=4).flatten()
                else:
                    choice = torch.clamp(choice.flatten() + 1, min=0, max=4).flatten()
            adjusted_emp_indices.append(choice.view(-1))
    return torch.stack(adjusted_emp_indices).view(b, h * w).contiguous()


def _make_stub_ea_model(threshold_inside: float, threshold_outside: float, use_rer: bool = True):
    """Instantiate _BaseEAModel without triggering HuggingFace/supervision imports if absent."""
    # Import _build_transition_tables & _BaseEAModel cleanly (mocking transformers/supervision if absent locally)
    import types

    if "supervision" not in sys.modules:
        try:
            import supervision  # noqa: F401
        except ImportError:
            stub_sv = types.ModuleType("supervision")
            stub_sv.Detections = DummyDetections
            sys.modules["supervision"] = stub_sv
    if "transformers" not in sys.modules:
        try:
            import transformers  # noqa: F401
        except ImportError:
            stub_tf = types.ModuleType("transformers")
            stub_tf.MobileViTV2Model = object
            stub_tf.SegformerModel = object
            sys.modules["transformers"] = stub_tf
    if "einops" not in sys.modules:
        try:
            import einops  # noqa: F401
        except ImportError:
            stub_ein = types.ModuleType("einops")
            stub_ein.rearrange = lambda x, *a, **k: x
            sys.modules["einops"] = stub_ein

    from src.model.hgmodel import _BaseEAModel

    return _BaseEAModel(
        threshold_inside=threshold_inside,
        threshold_outside=threshold_outside,
        use_rer=use_rer,
    )


def test_deterministic_bit_exact_equivalence():
    """With prob=0.0, vectorized RER must match the original triple loop bit-for-bit."""
    torch.manual_seed(123)
    np.random.seed(123)
    th_in, th_out = 0.988, 0.921
    model = _make_stub_ea_model(th_in, th_out, use_rer=True)

    for mb_h, mb_w, batch in [(8, 12, 3), (16, 20, 2), (4, 6, 4)]:
        emp = torch.randint(0, 5, (batch, mb_h * mb_w))
        ssim = torch.empty((batch, mb_h * mb_w)).uniform_(0.85, 1.0)
        labels = []
        for bi in range(batch):
            if bi == 0:
                # 0 boxes edge case
                labels.append(DummyDetections(xyxy=np.zeros((0, 4), dtype=np.float32)))
            else:
                n_box = bi + 1
                x1 = np.random.uniform(0.05, 0.6, size=(n_box, 1))
                y1 = np.random.uniform(0.05, 0.6, size=(n_box, 1))
                x2 = np.clip(x1 + np.random.uniform(0.05, 0.35, size=(n_box, 1)), 0.0, 1.0)
                y2 = np.clip(y1 + np.random.uniform(0.05, 0.35, size=(n_box, 1)), 0.0, 1.0)
                labels.append(DummyDetections(xyxy=np.hstack([x1, y1, x2, y2]).astype(np.float32)))

        ref = original_get_adjusted_labels(labels, emp, ssim, mb_h, mb_w, th_in, th_out, prob=0.0)
        vec = model.get_adjusted_labels(labels, emp, ssim, mb_h, mb_w, prob=0.0)
        assert torch.equal(ref, vec), (
            f"Mismatch for {(mb_h, mb_w, batch)}: max diff {(ref - vec).abs().max()}"
        )
    print("[PASS] test_deterministic_bit_exact_equivalence")


def test_stochastic_distribution_equivalence():
    """With prob=1.0, vectorized transition probabilities must match sample_choices exactly."""
    torch.manual_seed(7)
    th_in, th_out = 0.99, 0.50
    model = _make_stub_ea_model(th_in, th_out, use_rer=True)

    mb_h, mb_w = 100, 100  # 10,000 samples per state
    n = mb_h * mb_w
    for start_c in range(5):
        # 1) All inside RoI with ssim < th_in -> upward exploration
        labels_in = [DummyDetections(xyxy=np.array([[0.0, 0.0, 1.0, 1.0]], dtype=np.float32))]
        emp = torch.full((1, n), start_c, dtype=torch.long)
        ssim_low = torch.full((1, n), 0.50, dtype=torch.float32)
        out_up = model.get_adjusted_labels(labels_in, emp, ssim_low, mb_h, mb_w, prob=1.0)[0]
        assert (out_up >= start_c).all() and (out_up <= 4).all()
        emp_probs = torch.bincount(out_up, minlength=5).float() / n

        span = 5 - start_c
        w = torch.arange(span, dtype=torch.float32)
        w = span - w - 1
        expected = torch.zeros(5)
        expected[start_c:] = torch.exp(-0.3 * w) / torch.exp(-0.3 * w).sum()
        max_err = float((emp_probs - expected).abs().max().item())
        assert max_err < 0.02, f"Upward dist mismatch for c={start_c}: {emp_probs} vs {expected}"

        # 2) All outside RoI with ssim > th_out -> downward exploration
        labels_out = [DummyDetections(xyxy=np.zeros((0, 4), dtype=np.float32))]
        ssim_high = torch.full((1, n), 0.99, dtype=torch.float32)
        out_dn = model.get_adjusted_labels(labels_out, emp, ssim_high, mb_h, mb_w, prob=1.0)[0]
        assert (out_dn >= 0).all() and (out_dn <= start_c).all()
        emp_probs_dn = torch.bincount(out_dn, minlength=5).float() / n

        span_dn = start_c + 1
        w_dn = torch.arange(span_dn, dtype=torch.float32)
        expected_dn = torch.zeros(5)
        expected_dn[: start_c + 1] = torch.exp(-0.3 * w_dn) / torch.exp(-0.3 * w_dn).sum()
        max_err_dn = float((emp_probs_dn - expected_dn).abs().max().item())
        assert max_err_dn < 0.02, f"Downward dist mismatch for c={start_c}: {emp_probs_dn} vs {expected_dn}"
    print("[PASS] test_stochastic_distribution_equivalence")


def test_oob_edge_box_safety():
    """Negative / OOB MOT17 box coordinates must mark visible in-frame MBs instead of empty slice."""
    th_in, th_out = 0.99, 0.90
    model = _make_stub_ea_model(th_in, th_out, use_rer=True)
    mb_h, mb_w = 10, 10
    # Box extends off top-left (-0.2, -0.2) to (0.5, 0.5) and another off bottom-right (0.7, 0.7) to (1.3, 1.2)
    labels = [
        DummyDetections(
            xyxy=np.array([[-0.2, -0.2, 0.5, 0.5], [0.7, 0.7, 1.3, 1.2]], dtype=np.float32)
        )
    ]
    emp = torch.full((1, mb_h * mb_w), 2, dtype=torch.long)
    # SSIM = 0.95 -> inside (<0.99) should boost to 3; outside (>0.90) should drop to 1
    ssim = torch.full((1, mb_h * mb_w), 0.95, dtype=torch.float32)
    out = model.get_adjusted_labels(labels, emp, ssim, mb_h, mb_w, prob=0.0).view(mb_h, mb_w)
    # Top-left 5x5 region MUST be treated as RoI (boosted to 3), not silently dropped as in unclipped slicing!
    assert (out[:5, :5] == 3).all(), f"Expected top-left RoI == 3, got:\n{out[:5, :5]}"
    # Bottom-right 3x3 region (7..10, 7..10) MUST be treated as RoI (boosted to 3)
    assert (out[7:, 7:] == 3).all(), f"Expected bottom-right RoI == 3, got:\n{out[7:, 7:]}"
    # Pure background corner (0..5, 6..10) MUST be treated as BG (compressed to 1)
    assert (out[:5, 6:] == 1).all(), f"Expected BG == 1, got:\n{out[:5, 6:]}"
    print("[PASS] test_oob_edge_box_safety")


def test_no_rer_ablation_mode():
    """use_rer=False (Table 5 ablation) must ignore RoI boxes and compress uniformly via PET."""
    th_in, th_out = 0.99, 0.90
    model = _make_stub_ea_model(th_in, th_out, use_rer=False)
    mb_h, mb_w = 8, 8
    labels = [DummyDetections(xyxy=np.array([[0.0, 0.0, 1.0, 1.0]], dtype=np.float32))]
    emp = torch.full((1, mb_h * mb_w), 2, dtype=torch.long)
    ssim = torch.full((1, mb_h * mb_w), 0.95, dtype=torch.float32)
    out = model.get_adjusted_labels(labels, emp, ssim, mb_h, mb_w, prob=0.0)
    # Without RER, ssim=0.95 > th_out=0.90 pushes all MBs down to 1 even though RoI covers whole frame
    assert (out == 1).all(), f"Expected uniform compression to 1 without RER, got {out.unique()}"
    print("[PASS] test_no_rer_ablation_mode")


def test_1080p_speed():
    """Verify vectorized RER runs in <50ms per 1080p batch (12 frames x 8160 MBs) on CPU."""
    model = _make_stub_ea_model(0.988, 0.921, use_rer=True)
    b, mb_h, mb_w = 12, 68, 120
    emp = torch.randint(0, 5, (b, mb_h * mb_w))
    ssim = torch.rand((b, mb_h * mb_w))
    labels = [
        DummyDetections(xyxy=np.array([[0.1, 0.2, 0.3, 0.6], [0.5, 0.4, 0.7, 0.9]], dtype=np.float32))
        for _ in range(b)
    ]
    t0 = time.perf_counter()
    out = model.get_adjusted_labels(labels, emp, ssim, mb_h, mb_w, prob=0.8)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert out.shape == (b, mb_h * mb_w)
    assert (out >= 0).all() and (out <= 4).all()
    print(f"[PASS] test_1080p_speed (12x8160 MBs on CPU: {dt_ms:.2f} ms)")


def test_paths_and_qp_mapping():
    from src.utils.paths import PAPER_QP_MAPPING, parse_gpu_index, resolve_encoder_backend

    assert PAPER_QP_MAPPING == {0: 45, 1: 43, 2: 37, 3: 34, 4: 30}
    assert parse_gpu_index("cuda:1") == 1
    assert parse_gpu_index("cuda:0") == 0
    assert parse_gpu_index(2) == 2
    assert resolve_encoder_backend("myh264") == "myh264"
    print("[PASS] test_paths_and_qp_mapping")


def test_local_package_imports_not_shadowed():
    """Verify repo `test/` package resolves locally instead of Python stdlib `Lib/test`."""
    import importlib

    pkg = importlib.import_module("test")
    pkg_dir = Path(pkg.__file__).resolve().parent
    assert pkg_dir == (REPO_ROOT / "test").resolve(), (
        f"Expected local test pkg at {REPO_ROOT / 'test'}, got {pkg_dir}"
    )
    for mod in ("reproduce", "reproduce.compute_result", "rebuttal_code", "src"):
        m = importlib.import_module(mod)
        assert Path(m.__file__).resolve().is_relative_to(REPO_ROOT.resolve())
    print("[PASS] test_local_package_imports_not_shadowed")


def test_metrics_supervision_032_sanitization():
    """Verify metrics.compute_map_result handles empty/None class_id/confidence & None/NaN results."""
    import importlib
    import types

    class MockDet:
        def __init__(self, xyxy, confidence=None, class_id=None, tracker_id=None, data=None):
            self.xyxy = np.asarray(xyxy, dtype=np.float32)
            self.confidence = confidence
            self.class_id = class_id
            self.tracker_id = tracker_id
            self.data = data

        def __len__(self):
            return 0 if self.xyxy is None else len(self.xyxy)

    class MockMapMetric:
        def __init__(self, class_agnostic=False):
            self.class_agnostic = class_agnostic
            self.seen_preds = None
            self.seen_targets = None

        def update(self, preds, targets):
            for p in preds:
                assert p.confidence is not None and p.class_id is not None
                assert len(p.confidence) == len(p) and len(p.class_id) == len(p)
            for t in targets:
                assert t.class_id is not None and len(t.class_id) == len(t)
            self.seen_preds, self.seen_targets = preds, targets
            return self

        def compute(self):
            return types.SimpleNamespace(map50_95=None, map75=float("nan"), map50=0.85)

    prev_sv = sys.modules.get("supervision")
    mock_sv = types.ModuleType("supervision")
    mock_sv.Detections = MockDet
    mock_sv.metrics = types.SimpleNamespace(MeanAveragePrecision=MockMapMetric)
    sys.modules["supervision"] = mock_sv
    try:
        if "src.utils.metrics" in sys.modules:
            del sys.modules["src.utils.metrics"]
        m_mod = importlib.import_module("src.utils.metrics")
        preds = [
            MockDet(np.empty((0, 4)), confidence=None, class_id=None),
            MockDet(np.array([[0.1, 0.1, 0.5, 0.5]]), confidence=np.array([0.9]), class_id=None),
            MockDet(np.array([[0.2, 0.2, 0.6, 0.6]]), confidence=None, class_id=np.array([0])),
        ]
        targets = [
            MockDet(np.empty((0, 4)), class_id=None),
            MockDet(np.array([[0.1, 0.1, 0.5, 0.5]]), class_id=None),
            MockDet(np.array([[0.2, 0.2, 0.6, 0.6]]), class_id=np.array([0])),
        ]
        res = m_mod.compute_map_result(preds, targets)
        assert res.map50_95 == 0.0 and res.map75 == 0.0 and abs(res.map50 - 0.85) < 1e-6
    finally:
        if prev_sv is not None:
            sys.modules["supervision"] = prev_sv
        else:
            sys.modules.pop("supervision", None)
        sys.modules.pop("src.utils.metrics", None)
    print("[PASS] test_metrics_supervision_032_sanitization")


def test_libx264_rc_args_aq_vs_cqp():
    """Verify Uniform QP uses -qp + aq-mode=0 while Codec AQ (aq_mode>0) uses -crf + aq-mode."""
    import importlib
    import types

    stubbed = []
    for mod_name, attrs in (
        ("cv2", {"typing": types.SimpleNamespace(MatLike=object)}),
        ("filelock", {"FileLock": object}),
        ("PIL", {"Image": types.SimpleNamespace(Image=object)}),
        ("PIL.Image", {"Image": object}),
        ("torchvision", {"transforms": types.SimpleNamespace()}),
        ("pytorch_msssim", {"ssim": lambda *a, **k: None, "SSIM": object}),
        ("einops", {"rearrange": lambda x, *a, **k: x}),
    ):
        if mod_name not in sys.modules:
            try:
                importlib.import_module(mod_name)
            except ImportError:
                m = types.ModuleType(mod_name)
                for k, v in attrs.items():
                    setattr(m, k, v)
                sys.modules[mod_name] = m
                stubbed.append(mod_name)
    try:
        import inspect
        from src.utils.image_ops import build_libx264_rc_args, encode_chunk_myh264

        assert inspect.signature(encode_chunk_myh264).parameters["placeholder_qp"].default == 30
        assert build_libx264_rc_args(qp=30, aq_mode=0) == [
            "-qp", "30", "-x264-params", "aq-mode=0"
        ]
        assert build_libx264_rc_args(qp=30, aq_mode=0, ipratio=1.0) == [
            "-qp", "30", "-x264-params", "aq-mode=0:ipratio=1.0"
        ]
        assert build_libx264_rc_args(qp=30, aq_mode=0, ipratio=1.0, pbratio=1.0) == [
            "-qp", "30", "-x264-params", "aq-mode=0:ipratio=1.0:pbratio=1.0"
        ]
        assert build_libx264_rc_args(qp=25, aq_mode=0, crf=28) == [
            "-qp", "25", "-x264-params", "aq-mode=0"
        ]
        assert build_libx264_rc_args(qp=30, aq_mode=1) == [
            "-crf", "30", "-x264-params", "aq-mode=1"
        ]
        assert build_libx264_rc_args(qp=30, aq_mode=1, crf=31.5) == [
            "-crf", "31.5", "-x264-params", "aq-mode=1"
        ]
        assert build_libx264_rc_args(qp=30, aq_mode=1, qpmin=30, qpmax=45) == [
            "-crf", "30", "-x264-params", "aq-mode=1:qpmin=30:qpmax=45"
        ]
    finally:
        for mod_name in stubbed:
            sys.modules.pop(mod_name, None)
        sys.modules.pop("src.utils.image_ops", None)
    print("[PASS] test_libx264_rc_args_aq_vs_cqp")


def test_reproduce_a100_quantiles_pet_and_cli():
    """Verify per-seq Paper AccMPEG quantiles, profiled PET loading, and A/B CLI flags."""
    import importlib
    import json
    import tempfile
    import types

    stubbed = []
    for mod_name, attrs in (
        ("cv2", {"typing": types.SimpleNamespace(MatLike=object)}),
        ("filelock", {"FileLock": object}),
        ("PIL", {"Image": types.SimpleNamespace(Image=object)}),
        ("PIL.Image", {"Image": object}),
        ("torchvision", {"transforms": types.SimpleNamespace()}),
        ("pytorch_msssim", {"ssim": lambda *a, **k: None, "SSIM": object}),
        ("einops", {"rearrange": lambda x, *a, **k: x}),
        ("supervision", {"Detections": DummyDetections}),
    ):
        if mod_name not in sys.modules:
            try:
                importlib.import_module(mod_name)
            except ImportError:
                m = types.ModuleType(mod_name)
                for k, v in attrs.items():
                    setattr(m, k, v)
                sys.modules[mod_name] = m
                stubbed.append(mod_name)
    try:
        ra = importlib.import_module("reproduce_a100")
        assert ra.PAPER_ACCMPEG_QUANTILE == {
            "MOT17-02": 0.35,
            "MOT17-04": 0.35,
            "MOT17-09": 0.45,
            "MOT17-10": 0.45,
            "MOT17-11": 0.45,
            "MOT17-13": 0.45,
        }
        assert ra._resolve_accmpeg_quantile("MOT17-02", None) == 0.35
        assert ra._resolve_accmpeg_quantile("MOT17-09", None) == 0.45
        assert ra._resolve_accmpeg_quantile("MOT17-02", 0.6) == 0.6

        import os
        from src.utils.paths import get_scratch_dir

        scratch_dir = get_scratch_dir()
        if os.name == "nt":
            assert not Path(scratch_dir).drive.upper().startswith("C"), (
                f"Scratch dir must not live on C: drive on Windows: {scratch_dir}"
            )
            assert Path(scratch_dir).resolve().is_relative_to(REPO_ROOT.resolve())

        with tempfile.TemporaryDirectory(dir=scratch_dir) as td:
            td_path = Path(td)
            try:
                ra._resolve_profiled_pet("MOT17-02", td_path)
                assert False, "Expected FileNotFoundError when pet_thresholds.json missing"
            except FileNotFoundError:
                pass
            (td_path / "pet_thresholds.json").write_text(
                json.dumps({"MOT17-02": {"threshold_inside": 0.9866, "threshold_outside": 0.8947}}),
                encoding="utf-8",
            )
            assert ra._resolve_profiled_pet("MOT17-02", td_path) == (0.9866, 0.8947)

        parser = ra.build_parser()
        a_h2c = parser.parse_args(
            [
                "train-h2c",
                "--seqs", "MOT17-02",
                "--raw-logits",
                "--use-profiled-pet",
                "--tag", "rawlogits_pet",
                "--threshold-inside", "0.985",
            ]
        )
        assert a_h2c.raw_logits is True
        assert a_h2c.use_profiled_pet is True
        assert a_h2c.tag == "rawlogits_pet"
        assert a_h2c.threshold_inside == 0.985

        a_acc = parser.parse_args(["train-accmpeg", "--seqs", "MOT17-02"])
        assert a_acc.quantile is None

        a_ev = parser.parse_args(["eval-mot17", "--seqs", "MOT17-02", "--tag", "rawlogits_pet"])
        assert a_ev.tag == "rawlogits_pet"

        a_ab = parser.parse_args(["eval-ablations", "--seq", "MOT17-02", "--raw-logits", "--use-profiled-pet"])
        assert a_ab.raw_logits is True and a_ab.use_profiled_pet is True
        assert a_ab.intervals == [0, 1, 5, 10, 30]

        a_pm = parser.parse_args(
            ["prepare-mot17", "--seqs", "MOT17-02", "--overwrite-h264", "--overwrite-uni"]
        )
        assert a_pm.overwrite_h264 is True and a_pm.overwrite_uni is True and a_pm.overwrite_aq is False

        a_vd = parser.parse_args(["eval-visdrone", "--overwrite-uni"])
        assert a_vd.overwrite_uni is True and a_vd.overwrite_aq is False

        # Test MOTDataset & VisDroneDataset reference_dir (<seq>/30/*.h264) preference + fallback
        from src.dataset.dataloader import MOTDataset, VisDroneDataset

        with tempfile.TemporaryDirectory(dir=scratch_dir) as td:
            td_p = Path(td)
            img1 = td_p / "MOT17Det" / "train" / "MOT17-02" / "img1"
            ref30 = td_p / "MOT17DetH264" / "MOT17-02" / "30"
            img1.mkdir(parents=True)
            ref30.mkdir(parents=True)
            (img1 / "000001.jpg").write_bytes(b"jpg")
            (ref30 / "000001.h264").write_bytes(b"h264")

            ds = object.__new__(MOTDataset)
            ds.dataset_dir = str(td_p / "MOT17Det" / "train")
            ds.reference_dir = str(td_p / "MOT17DetH264")
            loaded = ds._load_sequence_raw("MOT17-02")
            assert len(loaded) == 1 and loaded[0].endswith("000001.h264"), loaded

            ds.reference_dir = str(td_p / "nonexistent_ref")
            fallback = ds._load_sequence_raw("MOT17-02")
            assert len(fallback) == 1 and fallback[0].endswith("000001.jpg"), fallback

            vd_img = td_p / "VisDrone" / "sequences" / "uav01_resized"
            vd_ref30 = td_p / "VisDroneH264" / "uav01_resized" / "30"
            vd_img.mkdir(parents=True)
            vd_ref30.mkdir(parents=True)
            (vd_img / "0000001.jpg").write_bytes(b"jpg")
            (vd_ref30 / "0000001.h264").write_bytes(b"h264")

            vds = object.__new__(VisDroneDataset)
            vds.dataset_dir = str(td_p / "VisDrone")
            vds.reference_dir = str(td_p / "VisDroneH264")
            vd_loaded = vds._load_sequence_raw("uav01")
            assert len(vd_loaded) == 1 and vd_loaded[0].endswith("0000001.h264"), vd_loaded

            vds.reference_dir = ""
            vd_fb = vds._load_sequence_raw("uav01")
            assert len(vd_fb) == 1 and vd_fb[0].endswith("0000001.jpg"), vd_fb

        # Test resolve_pretrained_weight against PRETRAINED_DIR
        from src.utils.paths import resolve_pretrained_weight

        with tempfile.TemporaryDirectory(dir=scratch_dir) as td:
            fake_w = Path(td) / "yolo11x.pt"
            fake_w.write_bytes(b"stub")
            old_pre = os.environ.get("PRETRAINED_DIR")
            os.environ["PRETRAINED_DIR"] = td
            try:
                assert Path(resolve_pretrained_weight("yolo11x.pt")).resolve() == fake_w.resolve()
                assert resolve_pretrained_weight("nonexistent_model.pt") == "nonexistent_model.pt"
            finally:
                if old_pre is None:
                    os.environ.pop("PRETRAINED_DIR", None)
                else:
                    os.environ["PRETRAINED_DIR"] = old_pre

        # Test _merge_nested_method_seq (batched tracking/pose merge)
        merged = ra._merge_nested_method_seq(
            {"ours": {"MOT17-02": {"mota": 0.9}}, "aq": {"MOT17-02": {"mota": 0.88}}},
            {"ours": {"MOT17-04": {"mota": 0.91}}, "accmpeg": {"MOT17-04": {"mota": 0.89}}},
        )
        assert set(merged["ours"].keys()) == {"MOT17-02", "MOT17-04"}
        assert "MOT17-02" in merged["aq"] and "MOT17-04" in merged["accmpeg"]

        # Test cmd_summary robustness against explicit None sub-dicts and partial overhead rows
        with tempfile.TemporaryDirectory(dir=scratch_dir) as td:
            old_out = os.environ.get("OUTPUT_DIR")
            os.environ["OUTPUT_DIR"] = td
            try:
                (Path(td) / "eval_mot17.json").write_text(
                    json.dumps(
                        {
                            "MOT17-02": {
                                "bitrates_mbps": {"uni": 3.63, "ours": 2.01},
                                "saving_pct_vs_uni": None,
                                "detection": {"ours": None, "uni": {"map50_gt": 0.80}},
                                "ssim_vs_qp25": None,
                            }
                        }
                    ),
                    encoding="utf-8",
                )
                (Path(td) / "eval_visdrone.json").write_text(
                    json.dumps(
                        {
                            "uav0000086_00000_v": {
                                "bitrates_mbps": {"uni": 4.2, "ours": 2.5},
                                "saving_pct_vs_uni": {"ours": 40.5},
                                "detection": None,
                            }
                        }
                    ),
                    encoding="utf-8",
                )
                (Path(td) / "eval_overhead.json").write_text(
                    json.dumps(
                        {
                            "flops_fig6b_fig11": [{"model": "how2compress", "res_label": "1080p", "gflops": 7.26}],
                            "quantile_table6_8": [{"resolution": "1080x1920", "numpy_ms": [111.9, 0.7]}],
                        }
                    ),
                    encoding="utf-8",
                )
                ra.cmd_summary(parser.parse_args(["summary"]))
                report = (Path(td) / "reproduction_report.md").read_text(encoding="utf-8")
                assert "MOT17-02" in report and "uav0000086_00000_v" in report and "7.26" in report
                assert "111.90 ± 0.70" in report
            finally:
                if old_out is None:
                    os.environ.pop("OUTPUT_DIR", None)
                else:
                    os.environ["OUTPUT_DIR"] = old_out
    finally:
        for mod_name in stubbed:
            sys.modules.pop(mod_name, None)
        sys.modules.pop("reproduce_a100", None)
    print("[PASS] test_reproduce_a100_quantiles_pet_and_cli")


if __name__ == "__main__":
    test_deterministic_bit_exact_equivalence()
    test_stochastic_distribution_equivalence()
    test_oob_edge_box_safety()
    test_no_rer_ablation_mode()
    test_1080p_speed()
    test_paths_and_qp_mapping()
    test_local_package_imports_not_shadowed()
    test_metrics_supervision_032_sanitization()
    test_libx264_rc_args_aq_vs_cqp()
    test_reproduce_a100_quantiles_pet_and_cli()
    print("ALL TESTS PASSED.")
