"""Exercise review save/reload with real masks, without loading SAM or touching live data."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from pycocotools import mask as mask_util
from fastapi import FastAPI  # load framework before patching filesystem startup

# Pillow lazily imports image plugins; initialize before restoring sys.modules.
Image.init()


def rle(mask):
    result = mask_util.encode(np.asfortranarray(mask.astype(np.uint8)))
    result["counts"] = result["counts"].decode()
    return result


class SuggestionPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        fake_boxes = types.SimpleNamespace(VOCAB={"vehicle": ("seen", ["vehicle"])}, rle=rle)
        spec = importlib.util.spec_from_file_location("review_test_server", Path(__file__).with_name("server.py"))
        self.server = importlib.util.module_from_spec(spec)
        # Production imports GPU inference helpers; these tests only exercise storage.
        with patch.dict(sys.modules, {"boxes": fake_boxes, "study": types.ModuleType("study"),
                                     "size_filter": types.ModuleType("size_filter")}), \
                patch("os.makedirs"), patch("fastapi.staticfiles.StaticFiles"):
            spec.loader.exec_module(self.server)
        s = self.server
        s.ROOT = str(self.root)
        for attr in ["BOXES", "REVIEW", "OPENED"]:
            path = self.root / attr.lower()
            path.mkdir()
            setattr(s, attr, str(path))
        self.record = dict(id="tile", source="ign", region="test", file="tile.png", gsd_m=.25)
        s.rec_of = lambda tid: self.record
        s.arm = lambda tid: None
        s.dismissed = lambda a, gsd: {}
        objects = []
        for i, score in [(1, .9), (2, .4)]:
            m = np.zeros((64, 64), bool)
            x = i * 10
            m[10:20, x:x + 8] = True
            objects.append(dict(obj_id=i, category="vehicle", score=score, hbb=[x, 10, 8, 10],
                                obb=[[x, 10], [x + 8, 10], [x + 8, 20], [x, 20]], mask=rle(m)))
        self.raw = dict(image_id="tile", size=[64, 64], objects=objects)
        self.raw_path = Path(s.BOXES) / "tile.json"
        self.raw_path.write_text(json.dumps(self.raw))
        self.original_bytes = self.raw_path.read_bytes()
        approved = s.tile("tile")["objects"][0]
        self.body = dict(status="in progress", objects=[approved], suggestion_ids=[2], active_delta=0)

    def tearDown(self):
        self.assertEqual(self.raw_path.read_bytes(), self.original_bytes, "Raw SAM output was modified")
        self.tmp.cleanup()

    def test_unfinished_save_preserves_pending_mask_separately(self):
        s = self.server
        s.save("tile", self.body)
        review = s.review("tile")
        self.assertEqual(len(review["objects"]), 1)
        self.assertEqual(review["suggestion_ids"], [2])
        reloaded = s.tile("tile")["objects"]
        self.assertEqual(len(reloaded), 2)
        pending = next(o for o in reloaded if o["suggested"])
        self.assertEqual(pending["src_id"], 2)
        np.testing.assert_array_equal(s.png_crop_mask(pending["mask"], 64, 64), s.rle_mask(self.raw["objects"][1]["mask"]))
        np.testing.assert_array_equal(s.rle_mask(review["objects"][0]["mask"]), s.rle_mask(self.raw["objects"][0]["mask"]))

    def test_explicit_dismissal_survives_reload(self):
        self.body["suggestion_ids"] = []
        self.server.save("tile", self.body)
        self.assertEqual(len(self.server.tile("tile")["objects"]), 1)

    def test_finalized_tiles_do_not_restore_pending_proposals(self):
        for status in ["done", "rejected"]:
            with self.subTest(status=status):
                self.body["status"] = status
                self.server.save("tile", self.body)
                self.assertEqual(self.server.review("tile")["suggestion_ids"], [])
                self.assertEqual(len(self.server.tile("tile")["objects"]), 1)

    def test_accepting_proposal_does_not_duplicate_it(self):
        proposal = self.server.obj_out(self.raw["objects"][1], 2)
        self.body["objects"].append(proposal)
        self.body["suggestion_ids"] = [2, 2, 999]
        self.server.save("tile", self.body)
        self.assertEqual(self.server.review("tile")["suggestion_ids"], [])
        self.assertEqual(len(self.server.tile("tile")["objects"]), 2)

    def test_manual_comparison_does_not_restore_sam_proposals(self):
        self.server.arm = lambda tid: "manual"
        self.server.save("tile", self.body)
        self.assertEqual(self.server.review("tile")["suggestion_ids"], [])

    def test_reviewers_keep_separate_pending_state(self):
        s = self.server
        s.save("tile", self.body)
        token = s._second.set("second")
        try:
            body = copy.deepcopy(self.body)
            body["suggestion_ids"] = []
            s.save("tile", body)
            self.assertEqual(s.review("tile")["suggestion_ids"], [])
        finally:
            s._second.reset(token)
        self.assertEqual(s.review("tile")["suggestion_ids"], [2])


if __name__ == "__main__":
    unittest.main()
