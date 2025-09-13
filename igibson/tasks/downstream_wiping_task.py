'''
A downstream wiping task for demonstration purposes.
'''

import numpy as np
import pybullet as p

from igibson.reward_functions.collision_reward import CollisionReward
from igibson.scenes.gibson_indoor_scene import StaticIndoorScene
from igibson.scenes.igibson_indoor_scene import InteractiveIndoorScene
from igibson.tasks.wiping_task import WipeTask
from igibson.termination_conditions.timeout import Timeout
from igibson.utils.utils import cartesian_to_polar, l2_distance, rotate_vector_3d
from igibson.objects.ycb_object import YCBObject
from igibson import object_states

from igibson.utils.utils import restoreState, rotate_vector_2d
from igibson.utils.mesh_util import quat2rotmat, xyzw2wxyz
from igibson.utils.assets_utils import get_ig_avg_category_specs, get_ig_category_path, get_ig_model_path
import os
from igibson.objects.articulated_object import URDFObject
from igibson.external.pybullet_tools.utils import quat_from_euler, euler_from_quat
from igibson.objects.visual_marker import VisualMarker

def generate_dir_xy():
	delta_y = np.random.uniform(-0.15, 0.55)
	delta_z = np.random.uniform(-0.5, 0.3)
	return delta_y, delta_z


class DSWipeTask(WipeTask):
	def __init__(self, env, task_type):
		super().__init__(env)

		self.task_type = task_type
		self.dirt_num = 1
		self.dirt_list = []
		setting = {'shadow_caster': False}
		for _ in range(self.dirt_num):
			mark = VisualMarker(
				visual_shape=p.GEOM_CYLINDER,
				rgba_color= [0.5, 0.4, 0.2, 0.3],
				radius=0.05,
				length=0.005,
				rendering_params=setting,
			)
			env.simulator.import_object(mark)

			mark.set_position_orientation([0, 0, 100], [0, 0.7071068, 0, 0.7071068])
			self.dirt_list.append(mark)

	def reset_agent(self, env):
		super().reset_agent(env)
		for robot in env.robots:
			for joint in robot.joints:
				if 'head' in joint:
					actual_joint = robot.joints[joint]
					random_position = np.random.uniform(-0.2, 0.2)
					target_pos = actual_joint.get_state()[0]
					actual_joint.reset_state(target_pos + random_position, 0.0)

	def set_initial_robot_pos(self):
		x_init_pose = 0.0
		self.initial_pos = np.array(self.config.get("initial_pos", [x_init_pose, -1.5, 0]))
		self.initial_orn = np.array(self.config.get("initial_orn", [0, 0, np.pi]))

	def reset_initial_robot_pos(self, visual_state):
		self.r_pose_noise = 0.1
		self.r_ori_noise = 0.2
		if visual_state in ['seg']:
			x_init_pose = -0.5
		elif visual_state in ["none", "rgb"]:
			x_init_pose = -1.25
		elif visual_state in ["3d"]:
			x_init_pose = -0.8
			self.r_pose_noise = 0.4
		else:
			raise ValueError("Invalid visual state")

		self.initial_pos = np.array(self.config.get("initial_pos", [x_init_pose, -1.5, 0]))
		self.initial_orn = np.array(self.config.get("initial_orn", [0, 0, np.pi]))

	def reset_interactive_objects(self, env):
		# Reset the interactive objects
		super().reset_interactive_objects(env)

		board_pose = self.board.get_position()

		for dirt in self.dirt_list:
			# Change the y and z by sampling random values
			delta_y, delta_z = generate_dir_xy()
			dirt.set_position([board_pose[0]+0.01, board_pose[1] + delta_y, board_pose[2] + delta_z])
		self.dir_removed = [False] * len(self.dirt_list) # reset the counter for dir removed

	def get_task_obs(self, env):
		# Get the task observation
		task_obs = super().get_task_obs(env)

		rg_contact = []
		collision_links = env.collision_links
		for collision_link in collision_links:
			bodyA, bodyB, linkA, linkB = collision_link[1:5]
			linkA_name = env.robots[0].link_idx_to_name[linkA]

			if self.board.get_body_ids()[0] == bodyB:
				# We only calculate contact with board
				if linkA_name == "wiping_gripper_right":
					rg_contact.append(collision_link)

		if len(rg_contact) > 0:
			# Update contact w/ board
			example_point = rg_contact[0][6]  # 6 is position on B, we just use the first point

			# Calculate the distance between example point and the dirt
			for idx, dirt in enumerate(self.dirt_list):
				if self.dir_removed[idx] == True:
					continue
				dirt_pos = dirt.get_position()
				dist = l2_distance(dirt_pos, example_point)
				if dist < 0.10:
					self.dir_removed[idx] = True

		return task_obs

	def get_ds_reward(self, env, factored=False):
		'''
		reward: remove dirt
		'''
		if self.task_type == "full":
			reward = []
			pos_reward = -1.0
			for dirt in self.dirt_list:
				dirt_pos = dirt.get_position()
				robot_pos = env.robots[0].get_position()
				if abs(robot_pos[1] + self.y_offset - dirt_pos[1]) < 0.2: # The first 0.2 is the offset to centralize the arm
					pos_reward = 1.0
					break

			# left_hand reward
			left_hand_pose = env.robots[0].get_relative_eef_position("left")
			if np.abs(left_hand_pose[2] - self.dirt_list[0].get_position()[2]) < 0.2:
				hand_reward = 1.0
			else:
				hand_reward = -1.0
			reward = [pos_reward, np.sum(self.dir_removed), hand_reward]

		else:
			raise NotImplementedError

		reward = np.array(reward)
		if not factored:
			reward = np.sum(reward)

		return reward

	def get_end_skill_reward(self, observation, meta_action, env, visual_state):
		reward_scale = 1.0
		if visual_state == 'seg':
			seg = observation["seg"]
			from collections import Counter
			counter = Counter(seg.flatten())
			if counter[1] >= 1:  # As long as there is a plate in sight we are good
				reward = reward_scale
			else:
				reward = -reward_scale
		else:
			reward = -reward_scale
			for dirt in self.dirt_list:
				dirt_pos = dirt.get_position()
				dist = self.get_viz_dist(env, dirt_pos)
				if dist < 0.10:
					reward = reward_scale
					break
		return [reward]
