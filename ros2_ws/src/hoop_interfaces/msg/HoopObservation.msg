std_msgs/Header header
uint32 frame_index
bool processed
bool rim_found
float64[5] rim_ellipse
float32 rim_fit_rms
float32 rim_arc_coverage
uint8 rim_plane_source
float32[8] board_corners
uint8[4] board_corner_status
float32 board_reproj_rms
float32 support
uint8 depth_evidence
float32 depth_dz
float32 depth_valid_ratio
uint8 error_code
string error_detail

uint8 REASON_NONE=0
uint8 REASON_PREDICTED_FILL=1
uint8 REASON_NO_TARGET=2
uint8 REASON_NO_RIM=3
uint8 REASON_NO_BOARD=4
uint8 REASON_NO_PLANE=5
uint8 REASON_OCCLUDED=6
uint8 REASON_BLUR=7
uint8 REASON_ROLLING_SHUTTER=8
uint8 REASON_DEGENERATE=9
uint8 REASON_TIMEOUT=10
uint8 REASON_CONFLICT=11
uint8 REASON_CLOCK_ANOMALY=12
uint8 REASON_PROCESS_ERROR=13

uint8 STATUS_MEASURED=1
uint8 STATUS_PREDICTED=2
uint8 STATUS_INVALID=3

uint8 BASIS_NONE=0
uint8 BASIS_RIM=1
uint8 BASIS_BOARD=2

# --- E1G delivery confidence fields ---
float32 board_conf
float32 rim_conf
string publish_label
