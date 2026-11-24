Header header
uint32[] box_ids

# centroid of 3D box
float32[] centroid_x
float32[] centroid_y
float32[] centroid_z

float32[] thickness
float32[] width
float32[] height

# 2D box in camera plan
uint32[] box_x # top-left point list
uint32[] box_y
uint32[] box_width
uint32[] box_height

# mask
sensor_msgs/Image[] mask # 仅保留box内的部分rgb信息
sensor_msgs/Image binary_mask # for pointcloud, only dynamic-obstacles zone is not 0

# Fearture
std_msgs/Float32MultiArray[] features

# History trajectory
nav_msgs/Path[] obstacles_history_pos

# observed
bool[] observed

# confidence: 1.0 = isDynamic confirmed (passed hysteresis),
#             0.5 = candidate (early-published, motion suspected but not yet confirmed),
#             0.0 = static / undecided. Downstream (e.g. MPC) may use this to
#             tighten/loosen safety margin.
float32[] confidence

# v1.1 (K3): raw associated detection, output frame. NaN when observed=false.
float32[] meas_x
float32[] meas_y
float32[] meas_z
float32[] meas_depth     # optical-axis depth z_cam of the detection (m); NaN when not observed
float32[] meas_cov       # 9 per obstacle, row-major R in output frame; NaN x9 when not observed

# v1.1 switch 1 (tracked-point velocity, masktrack_node): velocity measurement of the detection, same frame as meas_*
# (header.frame_id). Empty arrays, or meas_vel_n[i] == 0, mean "no velocity measurement" for obstacle i.
float32[] meas_vel       # 3 per obstacle (vx, vy, vz in m/s)
float32[] meas_vel_cov   # 9 per obstacle, row-major covariance of meas_vel
uint32[] meas_vel_n      # number of tracked points behind meas_vel[i]; 0 = none

# v1.1 switch B v2 (coarse-stage latch, legacy/dyntest): the switch-1 velocity reading that made the coarse track dynamic, same frame as meas_*
# (header.frame_id). The fine stage initialises a track BORN from this entry with v = init_vel and P_vv = init_vel_cov. Empty arrays, or an
# all-zero init_vel_cov for obstacle i, mean "none" (the fine stage then keeps its default birth velocity).
float32[] init_vel       # 3 per obstacle
float32[] init_vel_cov   # 9 per obstacle, row-major
# The same message type also carries /model_output/velmeas_all (masktrack_node -> coarse node): header, box_ids, meas_vel, meas_vel_cov and
# meas_vel_n only, one entry per observed detection (meas_vel_n == 0: no reading).
