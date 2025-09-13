
import numpy as np
import pybullet as p

from igibson.reward_functions.collision_reward import CollisionReward
from igibson.scenes.gibson_indoor_scene import StaticIndoorScene
from igibson.scenes.igibson_indoor_scene import InteractiveIndoorScene
from igibson.tasks.task_base import BaseTask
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


class WipeTask(BaseTask):
	"""
	Spawn an environment where compositional skills can be learned
	This is the environment where the robot can use the right arm to wipe the board
	"""

	def __init__(self, env):
		super(WipeTask, self).__init__(env)
		self.termination_conditions = [
			Timeout(self.config),
		]
		self.reward_functions = []

		self.load_manip_idx = []
		self.load_furniture_idx = [0]
		self.load_object_idx = self.load_furniture_idx

		# Initial position noise
		self.noise_scale = 0.0
		self.floor_num = 0

		# left and right arm have different offset
		self.y_offset = 0.19
		self.force_limit = 800

		# Robot Pose
		self.set_initial_robot_pos()

		self.interactive_objects, self.furniture_obj = self.load_added_objects(env)
		self.board = env.scene.objects_by_name["whiteboard_1"]
		self.visual_offset = [[-0.3, 0.4], [0.2, 0.4], [-0.3, -0.2], [0.2, -0.2]]
		self.left_hold_offset = [[-0.25, 1.1], [-0.35,1.0], [-0.25, 0.7], [-0.35, 0.8]] # y, z
		self.target_robot_goal = [
			[1.00, 0.1],
			[1.00, -0.1],
			[0.80, 0.15],
			[0.80, -0.15]
		]

		# This is the force cap that we don't want to exceed
		self.cap_force = 70

		assert len(env.scene.robots) == 1
		env.scene.robots[0].tracking_obj = self.interactive_objects

		env.collision_ignore_body_b_ids |= set([bid for obj in self.interactive_objects for bid in obj.get_body_ids()])

		self.switch_skill_freqeuncy = self.config["switch_skill_frequency"]

		if self.config["enable_ft_sensor"]:
			env.robots[0].enable_ft_sensor()

		self.return_dist = self.config["return_dist"]

	def set_initial_robot_pos(self):
		x_init_pose = -1.0
		self.r_pose_noise = 0.25
		self.r_ori_noise = 0.2

		self.initial_pos = np.array(self.config.get("initial_pos", [x_init_pose, -1.5, 0]))  # originally [0.4, -1.2, 0]
		self.initial_orn = np.array(self.config.get("initial_orn", [0, 0, np.pi]))  # originally np.pi + 0.8

	def load_added_objects(self, env):
		self.object_pos = [[-2, -1.5, 1.0], ]
		self.object_orn = [(0, 0, 0, 1),  ]

		objects_to_load = {
			"main_whiteboard": {
				"category": "whiteboard",
				"pos": self.object_pos[0],
				"orn": self.object_orn[0],
			}
		}

		# Load the specs of the object categories, e.g., common scaling factor
		avg_category_spec = get_ig_avg_category_specs()
		scene_objects = {}
		interactive_objects = []
		furniture_objects = []

		for idx, obj in enumerate(objects_to_load.values()):
			if idx not in self.load_object_idx:
				continue
			category = obj["category"]
			if category in scene_objects:
				scene_objects[category] += 1
			else:
				scene_objects[category] = 1

			# Get the path for all models of this category
			category_path = get_ig_category_path(category)

			# If the specific model is given, we use it. If not, we select one randomly
			if "model" in obj:
				model = obj["model"]
			else:
				model = np.random.choice(os.listdir(category_path))

			# Create the full path combining the path for all models and the name of the model
			model_path = get_ig_model_path(category, model)
			filename = os.path.join(model_path, model + ".urdf")

			# Create a unique name for the object instance
			obj_name = "{}_{}".format(category, scene_objects[category])

			assert idx in self.load_furniture_idx
			if category == "sofa":
				simulator_obj = URDFObject(
					filename,
					name=obj_name,
					category=category,
					model_path=model_path,
					texture_randomization=False,
					overwrite_inertial=True,
					fixed_base=True,
					scale=np.array([5, 2, 2]),  # np.array([2.5, 2, 2]),
				)
			elif category == "whiteboard":
				simulator_obj = URDFObject(
					filename,
					name=obj_name,
					category=category,
					model_path=model_path,
					texture_randomization=False,
					overwrite_inertial=True,
					fixed_base=True,
					scale=np.array([1, 3, 2]),
				)
				print("loading whiteboad")
			else:
				simulator_obj = URDFObject(
					filename,
					name=obj_name,
					category=category,
					model_path=model_path,
					avg_obj_dims=avg_category_spec.get(category),
					fit_avg_dim_volume=True,
					texture_randomization=False,
					fixed_base=True,
					overwrite_inertial=True,
				)
			furniture_objects.append(simulator_obj)
			env.simulator.import_object(simulator_obj)

			simulator_obj.set_position_orientation(obj["pos"], obj["orn"])
		return interactive_objects, furniture_objects

	def reset_interactive_objects(self, env):
		"""
		Reset the poses of interactive objects to have no collisions with the scene or the robot

		:param env: environment instance
		"""

		if env.robots[0]._ag_obj_cid[env.robots[0].default_arm] is not None:
			env.robots[0]._release_grasp()

		for idx, obj in enumerate(self.interactive_objects):
			true_idx = self.load_manip_idx[idx]
			obj.set_position_orientation(self.object_pos[true_idx], self.object_orn[true_idx])
			obj.set_velocities([[[0.0] * 3, [0.0] * 3]] * len(obj.get_body_ids()))

	def reset_scene(self, env):
		"""
		Task-specific scene reset: reset scene objects or floor plane

		:param env: environment instance
		"""
		if isinstance(env.scene, InteractiveIndoorScene):
			env.scene.reset_scene_objects()
		elif isinstance(env.scene, StaticIndoorScene):
			env.scene.reset_floor(floor=self.floor_num)
		self.reset_interactive_objects(env)

	def reset_agent(self, env):
		"""
		Task-specific agent reset: land the robot to initial pose, compute initial potential

		:param env: environment instance
		"""
		noise = np.random.uniform(low=-self.r_pose_noise, high=self.r_pose_noise, size=3)
		ori_noise = np.random.uniform(low=-self.r_ori_noise, high=self.r_ori_noise, size=3)
		noise[1:] = 0
		ori_noise[:-1] = 0
		env.land(env.robots[0], self.initial_pos + noise, self.initial_orn + ori_noise)

	def reset_variables(self, env):
		self.robot_pos = self.initial_pos[:2]
		self.step_count = 0
		self.contact_map = None
		# Keep track of previous pos to calculate the relative position
		self.previous_pos = self.initial_pos[:2]
		self.previous_action = np.zeros_like(env.action_space.sample())

	def global_to_local(self, env, pos):
		"""
		Convert a 3D point in global frame to agent's local frame

		:param env: environment instance
		:param pos: a 3D point in global frame
		:return: the same 3D point in agent's local frame
		"""
		return rotate_vector_3d(np.array(pos) - np.array(env.robots[0].get_position()), *env.robots[0].get_rpy())

	def global_to_eef(self, env, pos):
		rpy = p.getEulerFromQuaternion(env.robots[0].get_eef_orientation())
		return rotate_vector_3d(np.array(pos) - np.array(env.robots[0].get_eef_position()), *rpy)

	def get_viz_dist(self, env, pos):
		# visual features
		orn_dir = env.robots[0].eyes.get_orientation()
		mat = quat2rotmat(xyzw2wxyz(orn_dir))[:3, :3]
		view_direction = mat.dot(np.array([1, 0, 0]))
		eye_pos = env.robots[0].eyes.get_position()

		delta_vector = pos - eye_pos
		cos_angle = np.dot(delta_vector, view_direction) / np.linalg.norm(delta_vector)
		return 1 - cos_angle # 0 means exact match, 0 to 2

	def get_visual_features(self, env):
		# visual features
		orn_dir = env.robots[0].eyes.get_orientation()
		mat = quat2rotmat(xyzw2wxyz(orn_dir))[:3, :3]
		view_direction = mat.dot(np.array([1, 0, 0]))
		eye_pos = env.robots[0].eyes.get_position()

		# Visual cue can only be one image
		max_vis_idx = 3
		max_vis_value = 0.86  # degree <= 30
		visual_binary_candidate = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]] # probably removable

		cos_dist = []

		# We get the y position when the robot starts
		starting_y = self.previous_pos[1]

		for idx, offset in enumerate(self.visual_offset):
			# find whether in FOV
			obj_vector = self.board.get_position() # [-2. , -1.5,  1.]
			obj_vector[1] = starting_y # So, we want the point that is the projection of the robot onto the board

			obj_vector[2] += offset[0]
			obj_vector[1] += offset[1]

			delta_vector = obj_vector - eye_pos
			cos_angle = np.dot(delta_vector, view_direction) / np.linalg.norm(delta_vector)

			cos_dist.append(1 - cos_angle) # 0 means exact match, 0 to 2
			# Currently: 60 degree fov
			if cos_angle > max_vis_value:
				max_vis_value = cos_angle
				max_vis_idx = idx

		visual_binary = visual_binary_candidate[max_vis_idx]
		return visual_binary, cos_dist

	def register_contact_for_each_arm(self, contact_list, force, arm):
		"""
		Takes in the contact list and process the information
		"""
		assert arm in ["left", "right"]

		def get_z_idx(z_value):
			if z_value < 0.7 or z_value > 1.1:
				return None
			elif z_value < 0.8:
				return 0
			elif z_value < 0.9:
				return 1
			elif z_value < 1.0:
				return 2
			else:
				return 3

		def get_y_idx(y_value):
			# centered around 0, distance is 0.2
			if y_value < -0.2 or y_value > 0.2:
				return None
			elif y_value < -0.1:
				return 0
			elif y_value < 0:
				return 1
			elif y_value < 0.1:
				return 2
			else:
				return 3

		robot_prev_y = self.previous_pos[1]

		if len(contact_list) > 0:
			force_norm = np.linalg.norm(force[:3])

			if force_norm < self.force_limit: # Add additional check for orientation

				# Calculate the center of the contact points
				z_value = 0
				y_value = 0
				for contact in contact_list:
					contact_point = contact[6]
					z_value += contact_point[-1]
					y_value += contact_point[1]
				z_value /= len(contact_list)
				y_value /= len(contact_list)

				if arm == "left":
					y_value = y_value - robot_prev_y + self.y_offset
					arm_idx = 0
				else:
					y_value = y_value - robot_prev_y - self.y_offset
					arm_idx = 1

				z_idx = get_z_idx(z_value)
				y_idx = get_y_idx(y_value)

				# We only consider the contact point within range
				if z_idx is not None and y_idx is not None:
					idx = z_idx * 4 + y_idx
					self.contact_map[arm_idx, idx] += 1
				else:
					# For contact outside of the region, treat it as if there is no contact
					force_norm = 0
		else:
			force_norm = 0
		return force_norm

	def get_board_contact_map(self, env, l_force, r_force):
		if self.contact_map is None:
			self.contact_map = np.zeros([2, 16])

		lg_contact = []
		rg_contact = []
		collision_links = env.collision_links
		for collision_link in collision_links:
			bodyA, bodyB, linkA, linkB = collision_link[1:5]
			linkA_name = env.robots[0].link_idx_to_name[linkA]

			if self.board.get_body_ids()[0] == bodyB:
				# We only calculate contact with board
				if linkA_name == "wiping_gripper_left":
					lg_contact.append(collision_link)
				elif linkA_name == "wiping_gripper_right":
					rg_contact.append(collision_link)

		l_force_norm = self.register_contact_for_each_arm(lg_contact, l_force, "left")
		r_force_norm = self.register_contact_for_each_arm(rg_contact, r_force, "right")

		# added an additional constraint
		self.l_arm_in_contact = len(lg_contact) > 0 # l_force_norm > 0 and l_force_norm < self.cap_force
		self.r_arm_in_contact = r_force_norm > 0 and r_force_norm < self.cap_force

		return np.array(self.contact_map), l_force_norm, r_force_norm

	def get_task_obs(self, env):
		"""
		Get task-specific observation, including goal position, current velocities, etc.

		:param env: environment instance
		:return: task-specific observation
		- Binary indication of whether the pictures and lamp are in the fov of the robot (3d)
		- Location of ball (3d)
		- Location of box (3d)
		- Location of EEF (3d)
		- Orientation of EEF (4d)
		- Joint value of the head joints (2d)
		- Location of robot (xy) + 1d ori (3d)
		- Velocity of robot forward + turn （2d)
		"""

		left_eef_pos = env.robots[0].get_relative_eef_position("left")
		left_eef_ori = env.robots[0].get_relative_eef_orientation("left")

		right_eef_pos = env.robots[0].get_relative_eef_position("right")
		right_eef_ori = env.robots[0].get_relative_eef_orientation("right")

		# This essentially represents eef to board
		self.right_eef_global = env.robots[0].get_eef_position("right")
		self.left_eef_global = env.robots[0].get_eef_position("left")
		self.left_eef_ori_global = p.getEulerFromQuaternion(env.robots[0].get_eef_orientation("left")) # euler is in zyx format
		self.right_eef_ori_global = p.getEulerFromQuaternion(env.robots[0].get_eef_orientation("right"))

		# Gripper is pointing to the negative z direction
		# Here we align z with global x so that the gripper points to the board
		y_vec = p.getMatrixFromQuaternion(env.robots[0].get_eef_orientation("right"))[2]
		self.right_angle = np.arccos(np.clip(y_vec, -1.0, 1.0))

		y_vec = p.getMatrixFromQuaternion(env.robots[0].get_eef_orientation("left"))[2]
		mt = np.array(p.getMatrixFromQuaternion(env.robots[0].get_eef_orientation("left"))).reshape(3, 3)
		self.left_angle = np.arccos(np.clip(y_vec, -1.0, 1.0)) # Clip here accounts for numerical error

		head_qpos = env.robots[0].joint_positions[env.robots[0].camera_control_idx]
		visual_binary, cos_dist = self.get_visual_features(env)

		# linear velocity along the x-axis
		linear_velocity = rotate_vector_3d(env.robots[0].get_linear_velocity(), *env.robots[0].get_rpy())[0]
		# angular velocity along the z-axis
		angular_velocity = rotate_vector_3d(env.robots[0].get_angular_velocity(), *env.robots[0].get_rpy())[2]

		robot_pose = env.robots[0].get_position()[:2]  # z is not important
		base_orientation = env.robots[0].get_rpy()[2]  # yaw is enough

		current_step = self.step_count % self.switch_skill_freqeuncy
		current_time = current_step / self.switch_skill_freqeuncy

		# This marks the start of a new episode
		if current_time == 0:
			self.contact_map = None
			self.previous_pos = robot_pose

		board_pose = self.board.get_position()
		absolute_x = robot_pose[0] - board_pose[0]
		relative_y = robot_pose[1] - self.previous_pos[1]
		############################
		####  get board contact ####
		############################

		left, right = env.robots[0].get_ft_sensor_reading() # 6d force, torque

		board_contact, l_force, r_force = self.get_board_contact_map(env, left, right)
		board_contact /= (current_step+1) # Calculate the ratio of contact

		# Now that we have an external reward to encourage contact, we can just focus on the board distance now
		def process_force(force):
			if force == 0 or force > self.cap_force:
				# distance is always max if force is bad
				F_dist = np.array([self.cap_force]*4)
				F_idx = 0

			else:
				F_target = np.array([10, 25, 40, 55]) # np.array([40, 80, 120, 160]) # increased range
				F_dist = np.abs(force - F_target)
				F_idx = np.argmin(F_dist)

			return F_dist, F_idx

		def process_contact(board_contact):
			ncw = 0.0
			cw = 1.0 / 6
			target_1 = np.array([
				cw, cw, cw, ncw,
				cw, cw, ncw, ncw,
				cw, ncw, ncw, ncw,
				ncw, ncw, ncw, ncw
			], dtype=np.float32)

			target_2 = np.array([
				ncw, ncw, ncw, ncw,
				cw, ncw, ncw, ncw,
				cw, cw, ncw, ncw,
				cw, cw, cw, ncw
			], dtype=np.float32)

			target_3 = np.array([
				ncw, cw, cw, cw,
				ncw, ncw, cw, cw,
				ncw, ncw, ncw, cw,
				ncw, ncw, ncw, ncw,
			], dtype=np.float32)

			target_4 = np.array([
				ncw, ncw, ncw, ncw,
				ncw, ncw, ncw, cw,
				ncw, ncw, cw, cw,
				ncw, cw, cw, cw,
			], dtype=np.float32)

			dist_list = np.zeros([2, 4])
			use_contact_ratio = True
			if use_contact_ratio:
				for idx, target in enumerate([target_1, target_2, target_3, target_4]):
					dist_list[:, idx] = 1.0 - np.sum(np.minimum(target, board_contact), axis=-1) # 0 to 1
			else:
				for idx, target in enumerate([target_1, target_2, target_3, target_4]):
					dist_list[:, idx] = np.sum(np.abs(target - board_contact), axis=-1)
			return dist_list

		cover_dist = process_contact(board_contact)

		r_force_dist, _ = process_force(r_force)
		l_force_dist = np.zeros_like(r_force_dist)

		############################
		# end of get board contact #
		############################

		if self.return_dist:
			robot_dist = np.zeros(4)
			for idx, target in enumerate(self.target_robot_goal):
				robot_dist[idx] = l2_distance([absolute_x, relative_y], target) * 3

			vis_dist = np.array(cos_dist)
			vis_dist = np.maximum(vis_dist, 0.1)

			l_cover_dist = cover_dist[0] * 2.0 # / 5.0
			r_cover_dist = cover_dist[1] * 2.0 # / 5.0

			# Normalize the force
			l_force_dist = l_force_dist / 500
			r_force_dist = r_force_dist / 100

			l_yz_dist = self.get_left_arm_dist()

			# Step
			self.dist = np.concatenate([vis_dist, robot_dist,
										r_cover_dist, r_force_dist,
										l_yz_dist])

		else:
			self.dist = 0

		self.r_force = r_force # This is mostly for debug purpose
		self.l_force = l_force


		# Add noise to board perception:
		x_noise = np.random.normal(0, 0.05)
		orientation_noise = 0

		# Add noise to ft sensor, first 3 are force, last 3 are torque, with different magnitude
		right = np.array(right)
		right += np.random.normal(0, np.array([2, 2, 2, 0.3, 0.3, 0.3]), size=6)

		task_obs = np.concatenate([
								   board_contact[1], right, # 16, 6
								   left_eef_pos, left_eef_ori,  # 3, 4
								   right_eef_pos, right_eef_ori,  # 3, 4 # 36 till here
								   head_qpos,  # 2
								   [absolute_x + x_noise, relative_y], # 2
			[base_orientation + orientation_noise, linear_velocity, angular_velocity],  # 2, 3 #
								   env.action,  # 17
								   [current_time],  # 1
								   ], dtype=np.float32)
		return task_obs

	def get_left_arm_dist(self):
		l_yz_dist = np.zeros(4)
		l_y_pos = self.left_eef_global[1] - self.previous_pos[1]
		l_z_pos = self.left_eef_global[2]
		for idx, offset in enumerate(self.left_hold_offset):
			l_yz_dist[idx] = l2_distance([l_y_pos, l_z_pos], offset)

		l_yz_dist = np.maximum(l_yz_dist, 0.05)
		return l_yz_dist

	def step(self, env):
		"""
		Perform task-specific step: step visualization and aggregate path length

		:param env: environment instance
		"""
		new_robot_pos = env.robots[0].get_position()[:2]
		self.robot_pos = new_robot_pos
		self.step_count += 1.0

	def get_reward(self, env, collision_links=[], action=None, info={}):
		"""
		This implements the safty reward that accompany the MI reward

		:param env: environment instance
		:param collision_links: collision links after executing action
		:param action: the executed action
		:param info: additional info
		:return reward: total reward of the current timestep
		:return info: additional info
		"""

		reward = 0.0

		# left arm collision reward
		arm_r_scale = 0.2
		reward -= self.l_arm_in_contact * arm_r_scale

		# penalize excessive rotation
		if -1.5 > self.left_eef_global[0] > -1.76:
			pass
		else:
			reward -= 0.05  # penalize for not being in the right position

		####### action  reward #######
		# Action penalty reward
		reward -= np.linalg.norm(action)**2 * 0.01

		# penalize deviation from previous action
		reward -= np.linalg.norm(action - self.previous_action) * 0.1
		self.previous_action = action

		######## shaping reward #########
		# right orientation reward as a guide
		if self.right_angle > 0.45:
			reward -= (self.right_angle - 0.45) * 0.05
		# Contact with the board
		reward += self.r_arm_in_contact * arm_r_scale

		base_orientation = env.robots[0].get_rpy()[2]
		reward -= base_orientation / np.pi

		# We add to the info the distance information, for calculating intrinsic reward
		info["dist"] = self.dist

		return reward, info

