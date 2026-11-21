# Appearance worker -> tracker. header.stamp copied from the request.
Header header
uint32[] det_ids
bool[] valid                # false if the crop was invalid (no evidence, NOT a mismatch)
std_msgs/Float32MultiArray[] embeddings   # L2-normalised embeddings, same order as det_ids
