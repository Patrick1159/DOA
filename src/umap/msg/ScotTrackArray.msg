# Published once per sensor frame, also when empty (empty = observed, nothing tracked).
# header.stamp = sensor time all states refer to; header.frame_id = odom.
# Absence of messages means "unknown", never "no obstacles" (see n1_upgrade_plan 7.3).
Header header
ScotTrack[] tracks
