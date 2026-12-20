std_msgs/Header header
uint32 frame_index
geometry_msgs/Point position
float32 position_std
uint8 status
uint8 basis
float32 horizon_ms
uint8 reason
string reason_detail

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

# --- E1G+OPT3 delivery fields ---
string status_label        # "MEASURED" | "INVALID"
string publish_label       # full publish label, e.g. MEASURED, MEASURED+DEPTH_CONFLICT_LOCALIZED, INVALID:...
string publish_confidence  # TRUSTED | TENTATIVE (legacy confidence label)
float32 board_conf         # 0..1 online visual-tracking proxy confidence
float32 rim_conf           # 0..1 online rim-localization proxy confidence
string algorithm           # "E1G+OPT3" or "E1G"

# --- G1-depthcheck shadow dual-status fields (visual vs depth radar) ---
string visual_status        # MEASURED | INVALID (same as visual publish status)
string depth_status         # MEASURED | INVALID | UNKNOWN
geometry_msgs/Point depth_position  # depth radar hoop center in base_link; valid when depth_status==MEASURED
float64 center_diff_mm      # |depth center - visual center| in mm; NaN if unavailable
string consistency          # OK | FAIL | UNKNOWN

# --- confidence semantics: board_conf/rim_conf are raw visual confidence proxies;
# publishable is the explicit downstream eligibility flag (status_label==MEASURED) ---
bool publishable
