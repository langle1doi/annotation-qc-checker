import tempfile
import unittest
from pathlib import Path

from qc import check_mot, check_yolo_dataset, check_yolo_file, iou


def kinds(issues):
    return [i[1] for i in issues]


class TestYolo(unittest.TestCase):
    def test_clean_file(self):
        self.assertEqual(check_yolo_file("0 0.5 0.5 0.2 0.2\n1 0.2 0.2 0.1 0.1", 2), [])

    def test_empty_file(self):
        self.assertEqual(kinds(check_yolo_file("\n", 2)), ["empty_label"])

    def test_errors(self):
        text = "\n".join([
            "0 0.5 0.5 0.2",          # 1 malformed
            "a 0.5 0.5 0.2 0.2",      # 2 malformed
            "5 0.5 0.5 0.2 0.2",      # 3 bad class
            "0 0.5 0.5 0 0.2",        # 4 degenerate
            "0 0.95 0.5 0.2 0.2",     # 5 out of bounds
            "0 0.3 0.3 0.005 0.005",  # 6 tiny
        ])
        self.assertEqual(kinds(check_yolo_file(text, 2)),
                         ["malformed", "malformed", "bad_class", "degenerate_box", "out_of_bounds", "tiny_box"])

    def test_duplicate_and_conflict(self):
        dup = check_yolo_file("0 0.5 0.5 0.2 0.2\n0 0.5 0.5 0.2 0.2", 2)
        self.assertEqual(kinds(dup), ["duplicate_box"])
        conflict = check_yolo_file("0 0.5 0.5 0.2 0.2\n1 0.501 0.5 0.2 0.2", 2)
        self.assertEqual(kinds(conflict), ["class_conflict"])

    def test_iou(self):
        self.assertAlmostEqual(iou((0, 0, 2, 2), (1, 1, 3, 3)), 1 / 7)
        self.assertEqual(iou((0, 0, 1, 1), (2, 2, 3, 3)), 0.0)

    def test_dataset_pairing(self):
        with tempfile.TemporaryDirectory() as d:
            img, lab = Path(d, "images"), Path(d, "labels")
            img.mkdir(), lab.mkdir()
            (img / "a.jpg").touch(); (lab / "a.txt").write_text("0 0.5 0.5 0.2 0.2")
            (img / "b.jpg").touch()
            (lab / "c.txt").write_text("0 0.5 0.5 0.2 0.2")
            issues = [(f, k) for f, _, k, _ in check_yolo_dataset(img, lab, 1)]
            self.assertEqual(issues, [("b.jpg", "missing_label"), ("c.txt", "orphan_label")])


class TestMot(unittest.TestCase):
    def test_clean_track(self):
        self.assertEqual(check_mot("1,1,10,10,20,20\n2,1,15,10,20,20\n3,1,20,10,20,20"), [])

    def test_duplicate_id(self):
        self.assertEqual(kinds(check_mot("1,1,10,10,20,20\n1,1,50,50,20,20")), ["duplicate_id"])

    def test_gap_and_jump(self):
        text = "1,1,0,0,10,10\n2,1,5,0,10,10\n5,1,8,0,10,10\n6,1,500,0,10,10"
        self.assertEqual(kinds(check_mot(text, max_jump=50)), ["track_gap", "id_jump"])

    def test_malformed_and_degenerate(self):
        self.assertEqual(kinds(check_mot("x,1,0,0,10,10\n1,2,0,0,0,10")), ["malformed", "degenerate_box"])


if __name__ == "__main__":
    unittest.main()
