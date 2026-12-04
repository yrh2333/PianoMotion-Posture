import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/'posture'), str(root/'vendor')]
from cross_priority import Palm,crossing,route_error,tier
from cross_track import choose_path


class CrossPriorityTests(unittest.TestCase):
    def test_crossing_is_mirrored_and_requires_played_keys(self):
        shoulders=np.array([-.11,.11]);sides=np.array([-1,1])
        np.testing.assert_array_equal(crossing([True,True],[-.4,-.22],shoulders,sides),[False,True])
        np.testing.assert_array_equal(crossing([True,True],[.22,.4],shoulders,sides),[True,False])
        np.testing.assert_array_equal(crossing([False,False],[.22,-.22],shoulders,sides),[False,False])
        np.testing.assert_array_equal(crossing([True,True],[.22,-.22],shoulders,sides),[True,True])

    def test_partner_can_use_reserve_but_cannot_buy_a_primary_failure(self):
        self.assertLess(tier(0.,9.),tier(.1,0.))
        self.assertLess(tier(0.,0.),tier(0.,.001))
        self.assertLess(tier(3.,8.),tier(2.,35.))

    def test_depth_constraint_uses_forward_shoulder_room(self):
        args=[np.array([n]) for n in (0.,.2,.35,.05,0.)]
        self.assertEqual(float(route_error(*args,np.array([.16]),.19)[0]),0.)
        self.assertGreater(float(route_error(*args,np.array([-.04]),.19)[0]),0.)

    def test_contact_projection_measures_region_and_height(self):
        p=Palm(np.zeros(6),np.array([[.01,.03,.73]]),
               np.array([[0.,.02,0.,.02,.02,.04,.73]]),np.array([.03]))
        self.assertEqual(p.error(np.zeros(3)),0.)
        np.testing.assert_allclose(p.error(np.array([[.03,0.,0.],[0.,0.,.01]])),[.02,.01])

    def test_continuity_considers_both_neighbours(self):
        def option(turn):
            return SimpleNamespace(cost=0.,primary_error=0.,secondary_error=0.,axes=np.array([0.,0.,turn]),
                upper=np.tile([0.,0.,-1.],(2,1)),wrists=np.zeros((2,6)))
        path=choose_path([[option(18)],[option(0),option(17)],[option(16)]],np.zeros((3,2,6)))
        self.assertEqual(path[1].axes[2],17)
