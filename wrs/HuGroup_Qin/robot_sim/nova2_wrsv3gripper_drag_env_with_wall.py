""" 

Author: Liang Qin (qinl.drlrobot@gmail.com)
Created: 20241202 Osaka Univ.

"""
import math
import os
import numpy as np
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, "../../.."))
sys.path.append(root_dir)
import wrs.basis.constant as constant
import wrs.basis.robot_math as rm
import wrs.modeling.model_collection as mmc
import wrs.robot_sim._kinematics.jlchain as rkjlc
import wrs.robot_sim.manipulators.dobot_nova2.nova2 as nova2
import wrs.robot_sim.end_effectors.grippers.wrs_gripper.wrs_gripper_v3 as wrs_gripper_v3
import wrs.robot_sim.robots.single_arm_robot_interface as ri
from panda3d.core import NodePath, CollisionNode, CollisionBox, Point3, TransformState
from wrs.basis import data_adapter as da
from wrs.modeling import collision_model as mcm
from wrs import modeling as m

# slope.stl: 1m×1m 楔块, 斜面沿 +x 从 z=0.01 升到 z=1.0
SLOPE_U_RANGE = (-0.5, 0.5)
SLOPE_V_RANGE = (-0.5, 0.5)
_SLOPE_FACE_VERTS = np.array([
    [0.5, -0.5, 1.0], [0.5, 0.5, 1.0],
    [-0.5, -0.5, 0.01], [-0.5, 0.5, 0.01],
], dtype=np.float64)
_SLOPE_ALL_VERTS = np.array([
    [0.5, -0.5, 1.0], [0.5, 0.5, 1.0],
    [-0.5, -0.5, 0.01], [-0.5, 0.5, 0.01],
    [0.5, -0.5, 0.0], [0.5, 0.5, 0.0],
    [-0.5, -0.5, 0.0], [-0.5, 0.5, 0.0],
], dtype=np.float64)


def slope_local_frame():
    """斜面局部系: x 沿上坡, y 沿世界 y, z 为斜面法向. origin 为斜面中心."""
    vx = _SLOPE_FACE_VERTS[0] - _SLOPE_FACE_VERTS[2]
    n = np.array([-vx[2], 0.0, vx[0]])
    n = n / np.linalg.norm(n)
    y = np.array([0.0, 1.0, 0.0])
    x = np.cross(y, n)
    x = x / np.linalg.norm(x)
    return np.mean(_SLOPE_FACE_VERTS, axis=0), np.column_stack((x, y, n))


def slope_world_frame(slope_pos, slope_rotmat=None):
    """斜面支撑系: 原点在斜面中心, R 把桌面 +z 映到斜面法向."""
    if slope_rotmat is None:
        slope_rotmat = np.eye(3)
    origin_l, R_l = slope_local_frame()
    return np.asarray(slope_pos, dtype=np.float64) + slope_rotmat @ origin_l, slope_rotmat @ R_l


def apply_slope_tf(pos, rotmat, slope_pos, slope_rotmat=None):
    """桌面姿态 (pos, rotmat) 原样左乘斜面位姿."""
    origin, R = slope_world_frame(slope_pos, slope_rotmat)
    return origin + R @ np.asarray(pos, dtype=np.float64), R @ np.asarray(rotmat, dtype=np.float64)

# LHS / trajectory 采样的平面 x,y 范围（与 feasiblegrasp4drag / trajectory_cache 一致）
SAMPLE_X_RANGE = (-0.7, 0.7)
SAMPLE_Y_RANGE = (0.1, 1.0)


def attach_sample_xy_bbox(base, z=0.005, height=0.01, rgb=np.array([1., 0., 0.]), alpha=1., thickness=0.002):
    """在桌面高度画红色线框，标出物体位姿采样的 x,y 范围。"""
    import wrs.modeling.geometric_model as mgm
    x0, x1 = SAMPLE_X_RANGE
    y0, y1 = SAMPLE_Y_RANGE
    z0, z1 = z, z + height
    verts = np.array([
        [x1, y1, z0], [x1, y0, z0], [x0, y0, z0], [x0, y1, z0],
        [x1, y1, z1], [x1, y0, z1], [x0, y0, z1], [x0, y1, z1],
    ], dtype=np.float64)

    def vertices(i):
        return verts[int(i)]

    edges = np.array([
        [0, 1], [1, 2], [2, 3], [3, 0],
        [4, 5], [5, 6], [6, 7], [7, 4],
        [0, 4], [1, 5], [2, 6], [3, 7],
    ], dtype=np.int64)
    mgm.gen_wireframe(
        vertices=vertices, edges=edges, thickness=thickness, rgb=rgb, alpha=alpha,
    ).attach_to(base)


class nova2_gripper_v3(ri.SglArmRobotInterface):
    def __init__(self, pos=np.zeros(3), rotmat=np.eye(3), ik_solver='d', name="nova2_gripper_v3", enable_cc=True):
        super().__init__(pos=pos, rotmat=rotmat, name=name, enable_cc=enable_cc)
        current_file_dir = os.path.dirname(__file__)

        # the body anchor
        self.body = rkjlc.rkjl.Anchor(name="regrasp_nova2_base", pos=self.pos, rotmat=self.rotmat, n_flange=2,
                                      n_lnk=2)
        # need to be updated
        self.body.loc_flange_pose_list[0] = [np.array([0, 0, 0.03]),
                                             rm.rotmat_from_euler(0, 0, 0)]
        self.body.lnk_list[0].name = "regrasp_nova2_base_link"
        self.body.lnk_list[0].cmodel = mcm.CollisionModel(
                        initor=os.path.join(current_file_dir, "meshes", "regrasp_table_env.stl"),  # 1.2m 的桌子，之前是0.8m的桌子
                        cdprim_type=m.constant.CDPrimType.USER_DEFINED,
                        userdef_cdprim_fn=self._base_cdprim)
        self.body.lnk_list[0].cmodel.rgba = constant.hug_gray

        wall_pos = np.array([0, 0.68 + 0.2, 0])
        wall_rot = rm.rotmat_from_euler(0, 0, 0)
        self.body.loc_flange_pose_list[1] = [wall_pos, wall_rot]
        self.body.lnk_list[1].loc_pos = wall_pos
        self.body.lnk_list[1].loc_rotmat = wall_rot
        self.body.lnk_list[1].name = "drag_wall_link"
        self.body.lnk_list[1].cmodel = mcm.CollisionModel(
                        initor=os.path.join(current_file_dir, "meshes", "drag_wall.stl"),  
                        cdprim_type=m.constant.CDPrimType.USER_DEFINED,
                        userdef_cdprim_fn=self._wall_cdprim)
        self.body.lnk_list[1].cmodel.rgba = constant.hug_gray

        self.manipulator = nova2.Nova2(pos=self.body.gl_flange_pose_list[0][0],
                                       rotmat=self.body.gl_flange_pose_list[0][1],
                                       ik_solver=ik_solver, name=name + "_manipulator",
                                       enable_cc=False)

        self.end_effector = wrs_gripper_v3.WRSGripper3(pos=self.manipulator.gl_flange_pos,
                                            rotmat=self.manipulator.gl_flange_rotmat,
                                            name=name + "_eef")

        # tool center point - mount the end effector to the manipulator's end.
        self.manipulator.loc_tcp_pos = self.end_effector.loc_acting_center_pos
        self.manipulator.loc_tcp_rotmat = self.end_effector.loc_acting_center_rotmat

        if self.cc is not None:
            self.setup_cc()

    @staticmethod
    def _base_cdprim(name=None, ex_radius=None):
        pdcnd = CollisionNode('regrasp_nova2_base')
        pdcnd.addSolid(CollisionBox(Point3(0, 0.5, -.22), 1, 1, .22))
        cdprim = NodePath("user_defined")
        cdprim.attachNewNode(pdcnd)
        return cdprim

    @staticmethod
    def _wall_cdprim(name=None, ex_radius=None):
        pdcnd = CollisionNode('drag_wall')
        pdcnd.addSolid(CollisionBox(Point3(0, 0, 0), 1, 0.2, 1)) # wall, center follows the link
        cdprim = NodePath("user_defined")
        cdprim.attachNewNode(pdcnd)
        return cdprim

    def setup_cc(self):
        # end effector
        ee_cces = []
        for id, cdlnk in enumerate(self.end_effector.cdelements):
            ee_cces.append(self.cc.add_cce(cdlnk))
        # base
        bd = self.cc.add_cce(self.body.lnk_list[0])
        wall = self.cc.add_cce(self.body.lnk_list[1])

        # manipulator
        mlb = self.cc.add_cce(self.manipulator.jlc.anchor.lnk_list[0])
        ml0 = self.cc.add_cce(self.manipulator.jlc.jnts[0].lnk)
        ml1 = self.cc.add_cce(self.manipulator.jlc.jnts[1].lnk)
        ml2 = self.cc.add_cce(self.manipulator.jlc.jnts[2].lnk)
        ml3 = self.cc.add_cce(self.manipulator.jlc.jnts[3].lnk)
        ml4 = self.cc.add_cce(self.manipulator.jlc.jnts[4].lnk)
        ml5 = self.cc.add_cce(self.manipulator.jlc.jnts[5].lnk)
        from_list =  ee_cces + [ml4, ml5]
        into_list = [mlb, ml0, ml1, bd, wall]
        self.cc.set_cdpair_by_ids(from_list, into_list)
        self.cc.set_cdpair_by_ids(ee_cces, [ml2, ml3])
        self.cc.set_cdpair_by_ids([ml1, ml2, ml3], [bd, wall])
        self.cc.enable_extcd_by_id_list(id_list=[ml0, ml1, ml2, ml3, ml4, ml5], type="from")
        self.cc.enable_innercd_by_id_list(id_list=[bd, wall, mlb, ml0, ml1, ml2, ml3, ml4], type="into")
        self.cc.dynamic_ext_list = ee_cces
        self.cc.dynamic_into_list = [bd, wall]


    def fix_to(self, pos, rotmat):
        self.pos = pos
        self.rotmat = rotmat
        self.manipulator.fix_to(pos=pos, rotmat=rotmat)
        self.update_end_effector()

    def get_jaw_width(self):
        return self.end_effector.get_jaw_width()

    def change_jaw_width(self, jaw_width):
        self.end_effector.change_jaw_width(jaw_width=jaw_width)

    def is_collided(self, obstacle_list=None, other_robot_list=None, toggle_contacts=False, toggle_dbg=False):
        collision_info = self.cc.is_collided(obstacle_list=obstacle_list,
                                             other_robot_list=other_robot_list,
                                             toggle_contacts=toggle_contacts)
        return collision_info

    def gen_meshmodel(self,
                      rgb=None,
                      alpha=None,
                      toggle_tcp_frame=False,
                      toggle_jnt_frames=False,
                      toggle_flange_frame=False,
                      toggle_cdprim=False,
                      toggle_cdmesh=False,
                      name='nova2_regrasp_exp'):

        m_col = mmc.ModelCollection(name=self.name+'_meshmodel')
        self.body.gen_meshmodel(rgb=rgb, alpha=1, toggle_flange_frame=toggle_flange_frame,
                                toggle_root_frame=toggle_jnt_frames, toggle_cdprim=toggle_cdprim,
                                toggle_cdmesh=toggle_cdmesh, name=name + "_body").attach_to(m_col)
        
        if self._manipulator is not None:
            self._manipulator.gen_meshmodel(rgb=rgb,
                                            alpha=alpha,
                                            toggle_tcp_frame=toggle_tcp_frame,
                                            toggle_jnt_frames=toggle_jnt_frames,
                                            toggle_flange_frame=toggle_flange_frame,
                                            toggle_cdprim=toggle_cdprim,
                                            toggle_cdmesh=toggle_cdmesh).attach_to(m_col)
        if self.end_effector is not None:
            self.end_effector.gen_meshmodel(rgb=rgb,
                                            alpha=alpha,
                                            toggle_tcp_frame=toggle_tcp_frame,
                                            toggle_jnt_frames=toggle_jnt_frames,
                                            toggle_cdprim=toggle_cdprim,
                                            toggle_cdmesh=toggle_cdmesh).attach_to(m_col)
        return m_col

def obj_setup(name, pos, rotmat, rgb=None, alpha=None, initor=None):
    # we only consider SE(2) DOF for the object
    obj_cmodel = mcm.CollisionModel(name=name, rgb=rgb, alpha=alpha, initor=initor)
    obj_cmodel.pos = pos
    obj_cmodel.rotmat = rotmat
    obj_cmodel.show_local_frame()
    obj_cmodel.attach_to(base)
    return obj_cmodel

if __name__ == '__main__':
    import time 
    import wrs.basis.robot_math as rm
    import wrs.visualization.panda.world as wd
    import wrs.modeling.geometric_model as mgm


    # world configuration
    base = wd.World(cam_pos=[1.7, -1.7, 1.7], lookat_pos=[0, 0, .3])
    mgm.gen_frame(ax_length=0.3).attach_to(base)
    attach_sample_xy_bbox(base)
    robot = nova2_gripper_v3(enable_cc=True)
    current_jnv = np.array([0.32, 40.21, -82.64, -50.25, 89.32, -80.69]) * np.pi / 180
    robot.goto_given_conf(jnt_values=current_jnv)
    robot.change_jaw_width(.05)
    robot.gen_meshmodel(alpha=1, toggle_tcp_frame=True, toggle_jnt_frames=True).attach_to(base)
    # robot.show_cdprim()

    def _print_cam(task=None):
        cam = np.asarray(base.cam.getPos(), dtype=float)
        look = np.asarray(base.inputmgr.lookatpos_pdv3, dtype=float)
        print(f"cam_pos=[{cam[0]:.4f}, {cam[1]:.4f}, {cam[2]:.4f}]")
        print(f"lookat_pos=[{look[0]:.4f}, {look[1]:.4f}, {look[2]:.4f}]")
        return task.cont if task is not None else None

    base.accept("mouse1-up", _print_cam)
    base.accept("mouse2-up", _print_cam)
    print("orbit with left mouse, pan with middle mouse; release to print cam_pos and lookat_pos")
    base.run()
    # robot.gen_stickmodel(toggle_jnt_frames=False).attach_to(base)

    tgt_pos, tgt_rotmat = robot.fk(current_jnv)
    mgm.gen_frame(pos=tgt_pos, rotmat=tgt_rotmat, ax_length=0.05 ,alpha=0.7).attach_to(base)
    ik_jnvs = robot.ik(tgt_pos, tgt_rotmat, option='multiple')
    for jnv in ik_jnvs:
        print("ik solution: ", jnv * 180/np.pi, "\n")

    for ik_jnv in ik_jnvs:
        robot.goto_given_conf(ik_jnv)
        robot.gen_meshmodel(alpha=0.3, toggle_tcp_frame=True, toggle_jnt_frames=False).attach_to(base)
        # robot.show_cdprim()
        if not robot.is_collided(toggle_dbg=True):
            robot.gen_meshmodel(alpha=0.3, toggle_tcp_frame=True, toggle_jnt_frames=False).attach_to(base)
    robot.show_cdprim()

    base.run()

    target_pos = [0.11929658 ,0.19255743 ,0.02712538]
    target_rotmat = np.array([[0.67696922, 0.28883446, -0.67696922],
                              [0.2042368, -0.95737906, -0.2042368],
                              [-0.70710678, 0., -0.70710678]])
    ik_jnvs = robot.ik(target_pos, target_rotmat, option='multiple')
    print(ik_jnvs * 180/np.pi)
    for ik_jnv in ik_jnvs:
        robot.goto_given_conf(ik_jnv)
        robot.gen_meshmodel(alpha=0.3, toggle_tcp_frame=True, toggle_jnt_frames=False).attach_to(base)
        robot.show_cdprim()
        if not robot.is_collided(toggle_dbg=True):
            robot.gen_meshmodel(alpha=0.3, toggle_tcp_frame=True, toggle_jnt_frames=False).attach_to(base)

    # robot.unshow_cdprim()


    base.run()
