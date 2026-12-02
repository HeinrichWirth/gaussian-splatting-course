import unittest

import numpy as np

from render_geometry import (
    axis_angle_quaternion, camera_geometry, conic_from_covariance,
    covariance_from_scale_rotation, footprint_intersects_image, gaussian_shape,
    intrinsics_tuple, normalize_quaternion, principal_axes, project_gaussian,
    projection_jacobian, quaternion_matrix,
)


class RenderGeometryTests(unittest.TestCase):
    def test_quaternion_units_signs_and_axis_convention(self):
        for scale in [1, -3, 1e300, 1e-300]:
            q = normalize_quaternion(np.array([1,0,0,1])*scale)
            np.testing.assert_allclose(quaternion_matrix(q) @ [1,0,0], [0,1,0], atol=1e-14)
        q = axis_angle_quaternion([1,1,1], 120)
        np.testing.assert_allclose(q, [.5,.5,.5,.5])
        np.testing.assert_allclose(quaternion_matrix(q) @ [2,0,0], [0,2,0], atol=1e-14)

    def test_principal_directions_and_shape_are_coordinate_invariant(self):
        q = axis_angle_quaternion([1,2,-1], 37)
        r = quaternion_matrix(q)
        cov = covariance_from_scale_rotation([2,.75,1], q)
        axes = principal_axes(cov)
        np.testing.assert_allclose(axes['scales'], [2,1,.75])
        np.testing.assert_allclose(cov @ axes['directions'], axes['directions']*axes['scales']**2)
        delta = r @ ([2,.75,1]*np.array([.6,.8,0]))
        self.assertAlmostEqual(gaussian_shape(delta+[3,-1,4], [3,-1,4], cov), np.exp(-.5))
        self.assertEqual(gaussian_shape([3,-1,4], [3,-1,4], cov), 1)

    def test_rotated_covariance_keeps_cross_term_and_eigenvalues(self):
        cov = covariance_from_scale_rotation([2,.75,1], axis_angle_quaternion([0,0,1],45))
        np.testing.assert_allclose(cov, [[2.28125,1.71875,0],[1.71875,2.28125,0],[0,0,1]])
        _, camera_cov = camera_geometry([3,-1,4],cov,quaternion_matrix(axis_angle_quaternion([0,0,1],-90)),[2,-2,1])
        np.testing.assert_allclose(camera_cov, [[2.28125,-1.71875,0],[-1.71875,2.28125,0],[0,0,1]],atol=1e-14)

    def test_jacobian_matches_numerical_derivative_and_exposes_large_error(self):
        p=np.array([1.,.5,4.]); k=[80,64,100,60]
        project=lambda v: np.array(k[2:])+np.array(k[:2])*v[:2]/v[2]
        h=1e-5
        numerical=np.array([(project(p+h*a)-project(p-h*a))/(2*h) for a in np.eye(3)]).T
        np.testing.assert_allclose(projection_jacobian(p,k[:2]),numerical,atol=2e-9)
        local=project(p)+projection_jacobian(p,k[:2])@[0,0,-3]
        exact=project(p+[0,0,-3])
        self.assertAlmostEqual(exact[0]-local[0],45)

    def test_complete_nonsymmetric_projection_matches_manual_conic(self):
        a=np.array([[.4,0,0],[.2,.3,0],[0,.2,.6]])
        result=project_gaussian([1,.5,4],a@a.T,intrinsics=[80,64,100,60])
        np.testing.assert_allclose(result['center'],[120,68])
        np.testing.assert_allclose(result['covariance'],[[74,24.8],[24.8,31.04]])
        self.assertAlmostEqual(result['determinant'],1681.92)
        np.testing.assert_allclose(result['conic'] @ result['covariance'],np.eye(2),atol=1e-14)
        self.assertLess(np.array([6,4])@result['conic']@[6,4],np.array([6,-4])@result['conic']@[6,-4])

    def test_camera_change_and_world_unit_change_preserve_expected_picture(self):
        cov=covariance_from_scale_rotation([.5,.5,.25],[1,0,0,0])
        base=project_gaussian([0,0,4],cov,intrinsics=[8,8,4,3],image_size=[9,7])
        np.testing.assert_allclose(base['covariance'],np.eye(2))
        moved=project_gaussian([0,0,4],cov,camera_center=[.5,0,0],intrinsics=[8,8,4,3])
        np.testing.assert_allclose(moved['center'],[3,3])
        np.testing.assert_allclose(moved['covariance'],np.diag([1.00390625,1]))
        resized=project_gaussian([0,0,4000],cov*1e6,camera_center=[500,0,0],intrinsics=[8,8,4,3],near=50)
        np.testing.assert_allclose(resized['covariance'],moved['covariance'])
        np.testing.assert_allclose(resized['center'],moved['center'])

    def test_near_crossing_is_flagged_not_mistaken_for_center_clipping(self):
        cov=np.diag([.1,.1,1.])
        self.assertFalse(project_gaussian([0,0,.2],cov,near=.2)['valid'])
        large=project_gaussian([0,0,2],cov,near=.2)
        self.assertTrue(large['valid'])
        self.assertTrue(large['support_crosses_near'])

    def test_offscreen_center_can_cover_image_but_corner_bbox_can_miss(self):
        cov=np.diag([.25,.25,.01])
        result=project_gaussian([-2.5,0,4],cov,intrinsics=[8,8,4,3],image_size=[9,7])
        self.assertEqual(result['center'][0],-1)
        self.assertTrue(result['intersects_image'])
        # Unit circle centered (-1.3,-1.3) overlaps the image bounding intervals,
        # but its nearest point to the corner is sqrt(.8²+.8²)>1 away.
        self.assertFalse(footprint_intersects_image([-1.3,-1.3],np.eye(2),[9,7],1))
        self.assertTrue(footprint_intersects_image([-1,-1],np.eye(2),[9,7],1))

    def test_intrinsics_filter_and_invalid_shapes(self):
        np.testing.assert_allclose(intrinsics_tuple([[80,0,100],[0,64,60],[0,0,1]]),[80,64,100,60])
        base=project_gaussian([0,0,4],np.eye(3),pixel_variance=.3)
        np.testing.assert_allclose(base['covariance'],np.eye(2)*400.3)
        invalid=[lambda:normalize_quaternion([0,0,0,0]),
                 lambda:covariance_from_scale_rotation([1,0,1],[1,0,0,0]),
                 lambda:conic_from_covariance([[1,2],[2,1]]),
                 lambda:project_gaussian([0,0,4],np.eye(3),world_to_camera=np.diag([1,1,-1])),
                 lambda:intrinsics_tuple([[80,1,100],[0,64,60],[0,0,1]]),
                 lambda:project_gaussian([0,0,-1],np.eye(3),image_size=[2.5,7])]
        for operation in invalid:
            with self.assertRaises(ValueError):operation()


if __name__ == '__main__':
    unittest.main()
