# TrackFeedbackArray.msg (switch 2, legacy/instsel): published by the fine stage after each fine update on /rematch/track_feedback.
# header.stamp = stamp of the fine frame, header.frame_id = rematch output frame.
# R(z) of a position measurement at optical-axis depth z, as the fine filter uses it:
#   legacy_R: 0.1 I (legacy/R); else diag(s_l^2, s_l^2, s_d^2), s_d = a_d + b_d z^2, s_l = a_l + b_l z (output frame = optical frame).
Header header
bool legacy_R
float32 a_d
float32 b_d
float32 a_l
float32 b_l
TrackFeedback[] tracks
