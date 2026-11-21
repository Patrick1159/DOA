# One Gaussian mode of a tracked obstacle (SCOT v2 interface).
# State x = [px, py, vx, vy] in the parent array's header.frame_id (odom),
# valid at the parent array's header.stamp (sensor time, NOT publish time).
float64 weight      # posterior weight of this mode; weights of one track sum to 1
float64[4] x        # [m, m, m/s, m/s]
float64[16] P       # 4x4 covariance of x, row-major [m^2, m^2/s, (m/s)^2]
