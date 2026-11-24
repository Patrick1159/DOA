# TrackFeedback.msg (switch 2, legacy/instsel): one fine-stage track as the masktrack node needs it for instance selection.
# State and covariance are those after the track's last update of this fine frame (post position and velocity update), in the
# frame of the parent array's header, referring to state_time (the time the KF state refers to).
int32 id
float64 state_time
float64[6] x          # [x y z vx vy vz]
float64[36] P         # 6x6 covariance, row-major
float32[] feat        # the track's stored appearance descriptor (association backbone feature of the last detection that updated it)
