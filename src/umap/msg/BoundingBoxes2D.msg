Header header
uint32[] box_ids
uint32 image_width
uint32 image_height

uint32[] x # top-left point list
uint32[] y
uint32[] width
uint32[] height

float32[] confidence  # deprecated

# U-map continuation (V6): the U-map surface continues past the left / right edge of the box (umap_core.h uvBoxContinuation).
# Index-aligned with box_ids; may be empty (old bags) = not flagged.
uint8[] cont_left
uint8[] cont_right
