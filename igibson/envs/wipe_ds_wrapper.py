"""
This wrapper environment implements the API for hierarchical reinforcement learning
"""

import gym
from gym import spaces
import numpy as np
import torch
from igibson.envs.igibson_env import iGibsonEnv
from igibson.sensors.vision_sensor import VisionSensor
import pybullet as p
from igibson.external.pybullet_tools.utils import ContactResult, get_constraint_violation, get_link_pose
import igibson.utils.transform_utils as T


from collections import OrderedDict
import cv2

def get_relative_pose(origin_body, origin_link, target_body, target_link):
    """Get the pose of target related to origin."""
    origin_in_world_frame = get_link_pose(origin_body, origin_link)
    target_in_world_frame = get_link_pose(target_body, target_link)
    world_in_origin_frame = p.invertTransform(*origin_in_world_frame)
    target_in_origin_frame = p.multiplyTransforms(*world_in_origin_frame, *target_in_world_frame)
    return target_in_origin_frame

class DownstreamWipeWrapper(gym.Env):
	def __init__(self, env, factored, visual_state='seg'):
		self._env = env

		assert visual_state in ['rgb', 'seg', 'none', '3d']
		self.visual_state = visual_state
		self._env.task.reset_initial_robot_pos(self.visual_state)

		self.factored = factored
		self.initialize_parameters()
		self.initialize_action_space()
		self.initialize_state_space()

	def initialize_parameters(self):
		self.cycle_step = 50

	def initialize_action_space(self):
		self.action_space = self._env.action_space

	def initialize_state_space(self):
		original_observation_space = self._env.observation_space

		extra_task_obs_dim = 2 # time counter
		remove_task_obs_dim = 33 + 20 # We remove the low-level control obs
		obs_space = OrderedDict()

		# This is where we specify the downstream visual modality
		if self.visual_state == 'rgb':
			image_obs_space = spaces.Box(
				low=-np.float32(0.0),
				high=+np.float32(1.0),
				shape=(self._env.image_height, self._env.image_width, 3),
				dtype=np.float32,
			)
			obs_space['rgb'] = image_obs_space
			vision_modalities = ["rgb"]
		elif self.visual_state == 'seg':
			image_obs_space = spaces.Box(
				low=-np.float32(0.0),
				high=+np.float32(3.0),
				shape=(48, 64, 1),
				dtype=np.float32,
			)
			obs_space['seg'] = image_obs_space
			vision_modalities = ["seg"]
		elif self.visual_state == 'none':
			vision_modalities = []
			extra_task_obs_dim += 2 * len(self._env.task.dirt_list) # let's say that we know the position of the dirt (relative to the y position of the robot & the absolute z position)
		elif self.visual_state == '3d':
			self.num_points = 50
			image_obs_space = spaces.Box(
				low=-np.inf,
				high=np.inf,
				shape=(self.num_points, 3),
				dtype=np.float32,
			)
			vision_modalities = ["seg"] # "pc", we don't need pc because of the internal issue of igibson
			obs_space['3d'] = image_obs_space

		state_dim = original_observation_space.shape[0] + extra_task_obs_dim - remove_task_obs_dim # We have an additional indicator variable, plus time counter
		task_obs_space = spaces.Box(
			low=-np.float32(np.inf),
			high=+np.float32(np.inf),
			shape=(state_dim,),
			dtype=np.float32,
		)

		obs_space['task_obs'] = task_obs_space


		self._env.sensors["vision"] = VisionSensor(self, vision_modalities)
		self.observation_space = gym.spaces.Dict(obs_space)

	def step(self, action):
		self.step_count += 1.0

		state, _, done, infos = self._env.step(action)
		reward = self.get_reward(state)

		if self.step_count % self.cycle_step == 0:
			self.ds_state_update()

		return state, reward, done, infos

	def reset(self, seed=None):
		# self.prev_high_action = np.zeros()
		obs = self._env.reset()
		self.step_count = 0.0
		self.downstream_reset()
		return obs

	# This function is called at the end of each high-level step, potentially set task progress
	def ds_state_update(self):
		pass

	def get_reward(self, state):
		reward = self._env.task.get_ds_reward(self._env, self.factored)
		return reward

	def get_end_skill_reward(self, observation, meta_action):
		return self._env.task.get_end_skill_reward(observation, meta_action, self._env, self.visual_state)

	def downstream_reset(self):
		self.progress_idx = 0
		self.charge_counter = 0

	# Defines additional states needed for the upper policy
	def get_additional_states(self, obs):

		dict_obs = OrderedDict()

		vision_obs = self._env.sensors["vision"].get_obs(self)
		for modality in vision_obs:
			dict_obs[modality] = vision_obs[modality]

		if self.visual_state == '3d':
			dict_obs.pop("seg")

			dirt_position = self._env.task.dirt_list[0].get_position()
			point_list = []
			num_noise_points = np.random.randint(5, 25)
			for i in range(self.num_points - num_noise_points):
				# sample uniformly around the dirt position
				sample_point = []
				sample_point.append(dirt_position[0] + np.random.uniform(-0.02, 0.02))
				sample_point.append(dirt_position[1] + np.random.uniform(-0.15, 0.15))
				sample_point.append(dirt_position[2] + np.random.uniform(-0.10, 0.10))
				point_list.append(sample_point)
			for i in range(num_noise_points):
				# sample uniformly on the board
				board_position = self._env.task.board.get_position()
				sample_point = []
				sample_point.append(dirt_position[0] + np.random.uniform(-0.02, 0.02))
				sample_point.append(board_position[1] + np.random.uniform(-0.6, 0.6))
				sample_point.append(board_position[2] + np.random.uniform(-0.4, 0.4))
				point_list.append(sample_point)

			pc = np.array(point_list)

			robot_pose = self._env.robots[0].get_position()
			pc[:, 0] = robot_pose[0] - pc[:, 0]
			pc[:, 1] = pc[:, 1] - robot_pose[1]

			dict_obs["3d"] = pc

		if self.visual_state == 'seg':
			# Post-process the segmentation map
			instance_classes = dict_obs["seg"]

			if instance_classes.shape[0] != 48:
				# Downsample when visualizing
				assert instance_classes.shape[0] == 480
				instance_classes = cv2.resize(instance_classes, (64, 48), interpolation=cv2.INTER_NEAREST)
				instance_classes = instance_classes[:, :, np.newaxis]

			to_binary = True
			if to_binary:
				# Convert to binary mask
				instance_classes = np.where(instance_classes == 2, 1, 0)
				dict_obs["seg"] = instance_classes
			else:
				mapped_classes = np.where(instance_classes == 391, 0,
										  np.where(instance_classes == 1, 1,
										  np.where(instance_classes == 2, 2, 3)))
				dict_obs["seg"] = mapped_classes

		# obs 36 onward removes the arm position and board contact, but kept the head q_pos as well as the distance to board
		dict_obs["task_obs"] = np.concatenate([obs[36:41], [self.step_count / self.cycle_step, np.sum(self._env.task.dir_removed)]])

		# Append the additional states
		if self.visual_state == 'none':
			dirt_positions = np.zeros(2*len(self._env.task.dirt_list))
			for i, dirt in enumerate(self._env.task.dirt_list):
				dp = dirt.get_position()
				rp = self._env.robots[0].get_position()
				dirt_positions[i*2] = dp[1] - rp[1]
				dirt_positions[i*2+1] = dp[2]
			dict_obs["task_obs"] = np.concatenate([dict_obs["task_obs"], dirt_positions])
		return dict_obs

	def render(self, mode='human'):
		return self._env.render()

	def __getattr__(self, name):
		return getattr(self._env, name)

# We can use this for processing the seg map but we are not using it at the moment
def downsample_segmentation(seg_map, block_size=(10, 10), target_size=(48, 64), target_value=2):
	""" Downsamples a segmentation mask using a custom rule:
		- The output pixel is 1 if any value in the corresponding region is `target_value`.
		- Otherwise, the output pixel is 0.

	Args:
		seg_map (numpy array): Original high-res segmentation map (480x640).
		block_size (tuple): The size of the region to condense (height, width).
		target_size (tuple): The desired low-resolution output size (height, width).
		target_value (int): The value to check for in each region (default=2).

	Returns:
		numpy array: The downsampled segmentation map (48x64).
	"""
	h, w = target_size
	low_res_seg = np.zeros((h, w), dtype=np.uint8)

	for i in range(h):
		for j in range(w):
			# Extract the corresponding 10x10 region
			region = seg_map[i * block_size[0]:(i + 1) * block_size[0],
					 j * block_size[1]:(j + 1) * block_size[1]]

			# If any pixel in the region is target_value (2), set low-res pixel to 1
			if np.any(region == target_value):
				low_res_seg[i, j] = 1

	return low_res_seg