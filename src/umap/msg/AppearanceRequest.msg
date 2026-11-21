# Tracker -> appearance worker. header.stamp = stamp of the RGB image to crop
# (the image the detections came from), header.frame_id = camera optical frame.
Header header
uint32[] det_ids            # detection ids, unique within this stamp
uint32[] box_x              # 2D box top-left x [px]
uint32[] box_y
uint32[] box_w
uint32[] box_h
float32[] depth_min         # [m] foreground depth range for masking the crop
float32[] depth_max
uint8[] reason              # 0 = new track, 1 = ambiguity cluster, 2 = periodic refresh
