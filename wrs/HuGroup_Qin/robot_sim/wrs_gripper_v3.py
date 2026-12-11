import os
import numpy as np
from panda3d.core import CollisionNode, CollisionBox, Point3, NodePath
import sys
sys.path.append("/home/lqin/Desktop/wrs")
import wrs.basis.robot_math as rm
import wrs.modeling.geometric_model as mgm
import wrs.modeling.collision_model as mcm
import wrs.modeling.model_collection as mmc
import wrs.robot_sim._kinematics.jlchain as rkjlc
import wrs.robot_sim.end_effectors.grippers.gripper_interface as gpi


class WRSGripper3(gpi.GripperInterface):
    """
    This class is the second version of the Lite6 WRS grippers. It is designed to be used with the xArm Lite 6 robot.
    Hao developed the original code for this grippers.
    Weiwei kept it updated.
    author: hao, weiwei
    date: 20240318
    """

    def __init__(self, pos=np.zeros(3), rotmat=np.eye(3),
                 cdmesh_type=mcm.const.CDMeshType.DEFAULT, name="wrs_gripper3"):
        super().__init__(pos=pos, rotmat=rotmat, cdmesh_type=cdmesh_type, name=name)
        current_file_dir = os.path.dirname(__file__)
        # jaw range
        self.jaw_range = np.array([0.0, .104])
        # jlc
        self.jlc = rkjlc.JLChain(pos=self.coupling.gl_flange_pose_list[0][0],
                                 rotmat=self.coupling.gl_flange_pose_list[0][1], n_dof=2, name=name)
        # anchor
        self.jlc.anchor.lnk_list[0].cmodel = mcm.CollisionModel(os.path.join(current_file_dir, "meshes", "base_v3.stl"),
                                                                name="wg_v3_base",
                                                                cdmesh_type=self.cdmesh_type)
        self.jlc.anchor.lnk_list[0].cmodel.rgba = rm.const.tab20_list[14]
        # the 1st joint (left finger, +y direction)
        self.jlc.jnts[0].change_type(rkjlc.const.JntType.PRISMATIC, motion_range=np.array([0, self.jaw_range[1] / 2]))
        self.jlc.jnts[0].loc_pos = np.array([.0, .0, .0])
        self.jlc.jnts[0].loc_motion_ax = rm.const.y_ax
        self.jlc.jnts[0].lnk.loc_rotmat = rm.rotmat_from_euler(0, 0, np.pi)
        self.jlc.jnts[0].lnk.cmodel = mcm.CollisionModel(os.path.join(current_file_dir, "meshes", "finger_v3.stl"),
                                                         name="wg_v3_finger1",
                                                         cdmesh_type=self.cdmesh_type,
                                                         cdprim_type=mcm.const.CDPrimType.USER_DEFINED,
                                                         userdef_cdprim_fn=self._finger_cdprim, ex_radius=.005)
        self.jlc.jnts[0].lnk.cmodel.rgba = np.array([.5, .5, 1, 1])
        # the 2nd joint (right finger, -y direction)
        self.jlc.jnts[1].change_type(rkjlc.const.JntType.PRISMATIC, motion_range=np.array([0.0, self.jaw_range[1]]))
        self.jlc.jnts[1].loc_pos = np.array([.0, .0, .0])
        self.jlc.jnts[1].loc_motion_ax = -rm.const.y_ax
        self.jlc.jnts[1].lnk.cmodel = mcm.CollisionModel(os.path.join(current_file_dir, "meshes", "finger_v3.stl"),
                                                         name="wg_v3_finger2",
                                                         cdmesh_type=self.cdmesh_type,
                                                         cdprim_type=mcm.const.CDPrimType.USER_DEFINED,
                                                         userdef_cdprim_fn=self._finger_cdprim, ex_radius=.005)
        self.jlc.jnts[1].lnk.cmodel.rgba = np.array([1, .5, .5, 1])
        # reinitialize
        self.jlc.finalize()
        # acting center
        self.loc_acting_center_pos = np.array([0, 0, .16])
        # collision detection
        # collisions
        self.cdelements = (self.jlc.anchor.lnk_list[0],
                           self.jlc.jnts[0].lnk,
                           self.jlc.jnts[1].lnk)

    @staticmethod
    def _finger_cdprim(name="auto", ex_radius=None):
        pdcnd = CollisionNode(name + "_cnode")
        collision_primitive_c0 = CollisionBox(Point3(.005, -.0085, .12),
                                              x=.015 + ex_radius, y=0.0 + ex_radius, z=.06 + ex_radius)
        pdcnd.addSolid(collision_primitive_c0)
        # collision_primitive_c1 = CollisionBox(Point3(.008, .0, .008),
        #                                       x=.018 + ex_radius, y=0.011 + ex_radius, z=.011 + ex_radius)
        # pdcnd.addSolid(collision_primitive_c1)
        cdprim = NodePath(name + "_cdprim")
        cdprim.attachNewNode(pdcnd)
        return cdprim
    
    def _gen_urdf_spheres(self, m_col):
        """生成URDF文件中定义的球体碰撞模型用于可视化"""
        # base_link的球体 (来自URDF第20-65行)
        base_spheres = [
            (0.034924, np.array([-3.773670179695564e-05, 0.013303428933989378, 0.022959965496991423])),
            (0.033039, np.array([-0.01869573670179696, -0.02254557106601062, 0.06944696549699142])),
            (0.038001, np.array([-0.0008987367017969563, -0.010252571066010623, 0.028919965496991423])),
            (0.016332, np.array([0.017930263298203044, -0.03151657106601062, 0.012777965496991422])),
            (0.018305, np.array([0.013908263298203043, 0.02822342893398938, 0.010956965496991426])),
            (0.014172, np.array([-0.019552736701796955, -0.03057357106601062, 0.00934096549699142])),
            (0.020264, np.array([-0.013192736701796956, 0.027929428933989378, 0.01126996549699142])),
            (0.013282, np.array([-0.007681736701796955, -0.03164857106601062, 0.046846965496991425])),
        ]
        
        # 手指的球体 (来自URDF第82-129行，左右手指相同)
        finger_spheres = [
            (0.019224, np.array([0.005002000000000001, 0.003, 0.171501])),
            (0.01885, np.array([0.005001000000000001, 0.003, 0.15522])),
            (0.019292, np.array([0.004986000000000001, 0.003, 0.089889])),
            (0.018782, np.array([0.004856000000000001, 0.003, 0.123278])),
            (0.015734, np.array([0.0115, 0.003, 0.07014999999999999])),
            (0.018919, np.array([0.005006000000000001, 0.003, 0.10742299999999999])),
            (0.018959, np.array([0.005017000000000001, 0.003, 0.138547])),
            (0.018046, np.array([-0.0015009999999999989, 0.003, 0.07346])),
        ]
        
        # 绘制base_link的球体
        base_pos = self.jlc.anchor.pos
        base_rotmat = self.jlc.anchor.rotmat
        for radius, local_pos in base_spheres:
            gl_pos = base_pos + base_rotmat.dot(local_pos)
            sphere = mgm.gen_sphere(pos=gl_pos, radius=radius, rgb=rm.const.green, alpha=0.8)
            sphere.attach_to(m_col)
        
        # 绘制左手指的球体 (第0个关节)
        # 注意：左手指link有180度旋转 (loc_rotmat = rotmat_from_euler(0, 0, np.pi))
        # 需要手动应用loc_rotmat，因为gl_rotmat_q不包含它
        left_finger_pos = self.jlc.jnts[0].gl_pos_q
        left_finger_rotmat = self.jlc.jnts[0].gl_rotmat_q
        left_finger_loc_rotmat = self.jlc.jnts[0].lnk.loc_rotmat  # 180度旋转
        for radius, local_pos in finger_spheres:
            # 先应用局部旋转，再应用全局旋转和平移
            rotated_local_pos = left_finger_loc_rotmat.dot(local_pos)
            gl_pos = left_finger_pos + left_finger_rotmat.dot(rotated_local_pos)
            sphere = mgm.gen_sphere(pos=gl_pos, radius=radius, rgb=rm.const.blue, alpha=0.8)
            sphere.attach_to(m_col)
        
        # 绘制右手指的球体 (第1个关节)
        # 右手指没有额外旋转，loc_rotmat是单位矩阵
        right_finger_pos = self.jlc.jnts[1].gl_pos_q
        right_finger_rotmat = self.jlc.jnts[1].gl_rotmat_q
        right_finger_loc_rotmat = self.jlc.jnts[1].lnk.loc_rotmat  # 单位矩阵
        for radius, local_pos in finger_spheres:
            rotated_local_pos = right_finger_loc_rotmat.dot(local_pos)
            gl_pos = right_finger_pos + right_finger_rotmat.dot(rotated_local_pos)
            sphere = mgm.gen_sphere(pos=gl_pos, radius=radius, rgb=rm.const.red, alpha=0.8)
            sphere.attach_to(m_col)

    def fix_to(self, pos, rotmat, jaw_width=None):
        self._pos = pos
        self._rotmat = rotmat
        if jaw_width is not None:
            self.change_jaw_width(jaw_width=jaw_width)
        self.coupling.fix_to(pos=self._pos, rotmat=self._rotmat)
        self.jlc.fix_to(self.coupling.gl_flange_pose_list[0][0], self.coupling.gl_flange_pose_list[0][1])
        self.update_oiee()

    def get_jaw_width(self):
        return self.jlc.jnts[1].motion_value

    @gpi.ei.EEInterface.assert_oiee_decorator
    def change_jaw_width(self, jaw_width):
        side_jawwidth = jaw_width / 2.0
        if self.jaw_range[0] / 2 <= side_jawwidth <= self.jaw_range[1] / 2:
            self.jlc.goto_given_conf(jnt_values=[side_jawwidth, jaw_width])
        else:
            raise ValueError("The angle parameter is out of range!")

    def gen_stickmodel(self, toggle_tcp_frame=False, toggle_jnt_frames=False):
        m_col = mmc.ModelCollection(name=self.name + '_stickmodel')
        self.coupling.gen_stickmodel(toggle_root_frame=False, toggle_flange_frame=False).attach_to(m_col)
        self.jlc.gen_stickmodel(toggle_jnt_frames=toggle_jnt_frames, toggle_flange_frame=False).attach_to(m_col)
        if toggle_tcp_frame:
            self._toggle_tcp_frame(m_col)
        return m_col

    def gen_meshmodel(self, rgb=None, alpha=None, toggle_tcp_frame=False, toggle_jnt_frames=False,
                      toggle_cdprim=False, toggle_cdmesh=False, toggle_urdf_spheres=False):
        m_col = mmc.ModelCollection(name=self.name + '_meshmodel')
        self.coupling.gen_meshmodel(rgb=rgb,
                                    alpha=alpha,
                                    toggle_flange_frame=False,
                                    toggle_root_frame=False,
                                    toggle_cdmesh=toggle_cdmesh,
                                    toggle_cdprim=toggle_cdprim).attach_to(m_col)
        self.jlc.gen_meshmodel(rgb=rgb,
                               alpha=alpha,
                               toggle_flange_frame=False,
                               toggle_jnt_frames=toggle_jnt_frames,
                               toggle_cdmesh=toggle_cdmesh,
                               toggle_cdprim=toggle_cdprim).attach_to(m_col)
        if toggle_tcp_frame:
            self._toggle_tcp_frame(m_col)
        # oiee
        self._gen_oiee_meshmodel(m_col=m_col, rgb=rgb, alpha=alpha, toggle_cdprim=toggle_cdprim,
                                 toggle_cdmesh=toggle_cdmesh)
        # urdf spheres
        if toggle_urdf_spheres:
            self._gen_urdf_spheres(m_col)
        return m_col


if __name__ == '__main__':
    import wrs.visualization.panda.world as wd

    base = wd.World(cam_pos=[.5, .5, .5], lookat_pos=[0, 0, 0], auto_rotate=False)
    # mgm.gen_frame().attach_to(base)
    gripper = WRSGripper3()
    gripper.change_jaw_width(.104)
    
    # 显示夹爪mesh模型
    gripper.gen_meshmodel(toggle_tcp_frame=False, rgb=rm.const.green, 
                         toggle_cdprim=False, toggle_urdf_spheres=False, alpha=0.9).attach_to(base)
    
    print("绿色球体: base_link的碰撞球体")
    print("蓝色球体: 左手指的碰撞球体")
    print("红色球体: 右手指的碰撞球体")
    
    base.run()
