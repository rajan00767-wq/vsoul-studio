from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from run_v13_3_13_multi_image_pilot import geometry
from score_v13_3_13_alternative_models import boundary_score,box_iou,match_boxes,transport_boxes


def test_detection_uses_one_to_one_matches_and_half_open_boxes():
    truth={"left":(0,0,10,10),"right":(20,0,30,10)}
    predicted=[{"box":(0,0,10,10)},{"box":(1,1,10,10)},{"box":(20,0,30,10)}]
    assert match_boxes(predicted,truth)=={0:("left",1.),2:("right",1.)}
    assert box_iou((0,0,10,10),(10,0,20,10))==0


def test_box_coordinates_share_valid_pose_geometry():
    native=np.ones((1024,800),bool)
    predicted=[{"box":(100,100,200,170)}]
    for pose,expected in (
        ("mirror",(600,100,700,170)),("translation",(125,120,225,190)),
        ("resize",(75,75,150,127.5)),("crop-shift",(100,70,200,140)),
    ):
        assert transport_boxes(predicted,pose,native.shape,geometry(native,pose))["0"]==expected


def test_boundary_measures_only_reviewed_interior():
    truth=np.zeros((24,24),bool)
    truth[6:14,5:11]=True
    valid=np.ones_like(truth)
    identical=boundary_score(truth,truth,valid)
    assert identical["precision_hits"]==identical["predicted_edge_px"]>0
    assert identical["recall_hits"]==identical["reference_edge_px"]>0
    valid[:]=False
    assert boundary_score(truth,truth,valid)["reference_edge_px"]==0
