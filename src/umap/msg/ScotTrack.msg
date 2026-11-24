# One tracked obstacle (SCOT v2 interface). 1 mode unless the track is inside
# an open ambiguity episode, then 1..K modes (one per kept joint hypothesis).
int32 id
uint8 STATUS_TENTATIVE=0
uint8 STATUS_CONFIRMED=1
uint8 STATUS_COASTING=2
uint8 status
bool mover                  # passed the motion-significance test (with hysteresis)
float32 existence           # Bernoulli existence probability r in [0,1]
float32 radius              # [m] footprint radius from the low-pass size estimate
float32 z                   # [m] low-pass centroid height in odom
float32 height              # [m] low-pass height
float64 last_update         # [s] sensor time of the last associated measurement
ScotTrackMode[] modes
# ambiguity signals (N1 3.2)
int32 episode_id            # -1 if not in an ambiguity episode
float32 ambiguity_mass      # a_C = 1 - max_h w_h of this track's gating cluster (0 if unambiguous)
int32 n_candidates          # detections inside this track's gate this frame
float32 appearance_margin   # appearance log-likelihood-ratio margin; NaN if unknown
