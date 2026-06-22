"""Unit tests for the segmentation-probe metrics. No downloads required."""
import torch

from src.seg_probe import IGNORE, NUM_CLASSES, _confusion, miou_from_confmat


def test_perfect_prediction_gives_100():
    target = torch.randint(0, 5, (32, 32))
    conf = _confusion(target.clone().flatten(), target.flatten())
    assert abs(miou_from_confmat(conf) - 100.0) < 1e-6


def test_ignore_pixels_excluded():
    target = torch.full((10, 10), IGNORE)
    target[0, 0] = 3
    pred = torch.zeros(100, dtype=torch.long)
    pred[0] = 3                                   # the only scored pixel is correct
    conf = _confusion(pred, target.flatten())
    assert conf.sum().item() == 1                 # ignored pixels contribute nothing
    assert abs(miou_from_confmat(conf) - 100.0) < 1e-6


def test_half_wrong_class_iou():
    # Two classes, predictions swapped for class 1 only.
    target = torch.tensor([0, 0, 1, 1])
    pred = torch.tensor([0, 0, 0, 0])            # class 1 never predicted
    conf = _confusion(pred, target)
    # class 0: inter=2, union = (#pred0=4) + (#tgt0=2) - 2 = 4 -> IoU 0.5
    # class 1: inter=0, union=2 -> IoU 0.0 ; mean over present classes = 0.25
    assert abs(miou_from_confmat(conf) - 25.0) < 1e-6


def test_confmat_shape():
    conf = _confusion(torch.zeros(4, dtype=torch.long), torch.zeros(4, dtype=torch.long))
    assert conf.shape == (NUM_CLASSES, NUM_CLASSES)
