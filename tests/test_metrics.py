import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import OPRBDataset, parse_annotation_file, parse_oprb_stem  # noqa: E402
from src.metrics import (aggregate_metrics, bootstrap_ci, cer, compute_sample_metrics,  # noqa: E402
                         has_repetition_loop, normalize_text, occluded_token_recall,
                         token_prf, visible_and_occluded_recall, wer)
from src.models.base import boxes_to_text, clean_generated_text  # noqa: E402


# ---------------------------------------------------------------- metrics
def test_perfect_match():
    m = compute_sample_metrics("Hello world", "Hello world")
    assert m["cer"] == 0 and m["wer"] == 0 and m["f1"] == 1


def test_empty_prediction():
    m = compute_sample_metrics("Hello world", "")
    assert m["cer"] == 1 and m["wer"] == 1 and m["recall"] == 0 and m["f1"] == 0


def test_cer_wer_values():
    assert cer("abc", "abd") == pytest.approx(1 / 3)
    assert wer("the cat sat", "the bat sat") == pytest.approx(1 / 3)
    assert wer("a b", "a b c d") == pytest.approx(1.0)  # 2 insertions / 2 ref words


def test_token_prf_is_order_free():
    r = token_prf(["a", "b", "c"], ["c", "b", "a"])
    assert r["precision"] == r["recall"] == r["f1"] == 1
    r = token_prf(["a", "a", "b"], ["a", "x"])
    assert r["tp"] == 1 and r["precision"] == 0.5 and r["recall"] == pytest.approx(1 / 3)


def test_normalization():
    assert normalize_text("  A\n\tb  ") == "A b"
    assert normalize_text("ﬁne", nfkc=True) == "fine"
    assert normalize_text("Hi, there!", lowercase=True, remove_punctuation=True) == "hi there"


def test_aggregate_micro_vs_macro():
    rows = [compute_sample_metrics("abcd", "abcd"), compute_sample_metrics("ab", "")]
    agg = aggregate_metrics(rows)
    assert agg["cer"] == pytest.approx(2 / 6)       # micro
    assert agg["cer_macro"] == pytest.approx(0.5)   # macro


def test_occluded_token_recall():
    out = occluded_token_recall(["a", "b", "c", "d"], ["a", "b"], ["a", "b", "c"])
    assert out["n_occ_tokens"] == 2 and out["occ_hit"] == 1
    assert occluded_token_recall(["a"], ["a"], ["a"]) is None


# ---------------------------------------------------------------- dataset
def test_parse_annotation_file(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("Hello\t10\t20\t50\t40\t0\t0\t0\tTimes\tparagraph\n"
                 "##LTFigure##\t0\t0\t1\t1\t0\t0\t0\tNone\tfigure\n"
                 "world\t60\t20\t90\t40\t0\t0\t0\tTimes\tparagraph\n", encoding="utf-8")
    recs = parse_annotation_file(f)
    assert [r["token"] for r in recs] == ["Hello", "world"]
    assert recs[0]["coords"][:4] == [10, 20, 50, 40]
    assert recs[0]["extra"][-1] == "paragraph"


def test_dataset_scan(tmp_path):
    from PIL import Image

    for subset in ("text", "nontext"):
        (tmp_path / "test" / subset / "img").mkdir(parents=True)
        (tmp_path / "test" / subset / "gt").mkdir(parents=True)
        for i in range(3):
            Image.new("RGB", (8, 8)).save(tmp_path / "test" / subset / "img" / f"p{i}_stamp.jpg")
            (tmp_path / "test" / subset / "gt" / f"p{i}_stamp.txt").write_text("hi\t0\t0\t1\t1\n")
    ds = OPRBDataset(tmp_path, limit=2, occlusion_type_regex=r"_(?P<type>stamp|ink)")
    assert len(ds) == 4
    s = ds[0]
    assert s.occlusion_type == "stamp" and ds.load_gt_text(s) == "hi"
    assert ds.load_image(s).mode == "RGB"


# ---------------------------------------------------------------- model helpers
def test_boxes_to_text_reading_order():
    items = [([[60, 0], [90, 0], [90, 10], [60, 10]], "world"),
             ([[0, 30], [40, 30], [40, 40], [0, 40]], "second"),
             ([[0, 1], [50, 1], [50, 11], [0, 11]], "Hello")]
    assert boxes_to_text(items) == "Hello world\nsecond"


def test_clean_generated_text():
    assert clean_generated_text("```text\nabc\n```") == "abc"
    assert clean_generated_text("Here is the text:\nabc") == "abc"


# ---------------------------------------------------------------- v2 upgrades
def test_parse_space_separated_annots(tmp_path):
    f = tmp_path / "annot.txt"
    f.write_text(
        "In    187    192    199    191    200    207    188    208    NimbusRom    paragraph\n"
        "the    202    191    219    190    220    206    203    207    NimbusRom    paragraph\n",
        encoding="utf-8",
    )
    recs = parse_annotation_file(f)
    assert [r["token"] for r in recs] == ["In", "the"]
    assert len(recs[0]["coords"]) == 8
    assert recs[0]["extra"][-1] == "paragraph"


def test_parse_oprb_stem():
    assert parse_oprb_stem("White_Whitener__2p0pct__105.tar_1804_0_ori") == ("White_Whitener", "2.0%")
    assert parse_oprb_stem("Black_Ink__0p5pct__1.tar_1401_ori") == ("Black_Ink", "0.5%")
    assert parse_oprb_stem("Sim__11.tar_1701_ori") == ("Sim", "none")
    assert parse_oprb_stem("Through_Stamp__22.tar_1601_ori") == ("Through_Stamp", "none")


def test_visible_and_occluded_recall_bounds():
    gt = ["a", "b", "c", "d"]
    vis = ["a", "b"]
    # Prediction == GT -> occ_recall == 1.0, vis_recall == 1.0
    r_gt = visible_and_occluded_recall(gt, vis, gt)
    assert r_gt["occ_recall"] == pytest.approx(1.0)
    assert r_gt["vis_recall"] == pytest.approx(1.0)
    # Prediction == visible only -> occ_recall == 0.0, vis_recall == 1.0
    r_vis = visible_and_occluded_recall(gt, vis, vis)
    assert r_vis["occ_recall"] == pytest.approx(0.0)
    assert r_vis["vis_recall"] == pytest.approx(1.0)


def test_repetition_loop_and_error_exclusion():
    assert not has_repetition_loop(["a", "b", "c", "d", "e"] * 2)
    assert has_repetition_loop(["the", "cat", "sat", "on", "mat"] * 6)
    rows = [
        compute_sample_metrics("hello world", "hello world"),
        {**compute_sample_metrics("hello world", ""), "error": "RuntimeError: OOM"},
    ]
    agg = aggregate_metrics(rows)
    assert agg["n_samples"] == 1 and agg["n_errors"] == 1 and agg["cer"] == 0.0


def test_bootstrap_ci_and_sharding(tmp_path):
    from PIL import Image

    rows = [compute_sample_metrics("abcd", "abcd"), compute_sample_metrics("abcd", "abce"),
            compute_sample_metrics("abcd", "abef")]
    ci = bootstrap_ci(rows, n_boot=200, seed=0)
    assert "cer" in ci and 0.0 <= ci["cer"][0] <= ci["cer"][1] <= 1.0

    for sub in ("text", "nontext"):
        (tmp_path / "test" / sub / "img").mkdir(parents=True)
        (tmp_path / "test" / sub / "gt").mkdir(parents=True)
        for i in range(5):
            Image.new("RGB", (4, 4)).save(tmp_path / "test" / sub / "img" / f"Black_Ink__1p0pct__{i}.jpg")
            (tmp_path / "test" / sub / "gt" / f"Black_Ink__1p0pct__{i}.txt").write_text("hi\t0\t0\t1\t1\n")
    ds = OPRBDataset(tmp_path)
    s0 = ds.shard(0, 2)
    s1 = ds.shard(1, 2)
    ids0 = {s.sample_id for s in s0}
    ids1 = {s.sample_id for s in s1}
    assert ids0.isdisjoint(ids1)
    assert ids0 | ids1 == {s.sample_id for s in ds}
