from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "raw"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "best.pt"
LABEL_MAP_PATH = MODEL_DIR / "label_map.json"
CONFUSION_PATH = MODEL_DIR / "confusion_matrix.png"

# 先跑通这3个，再增加到10个
CLASSES = [
    "nihao",
    "xiexie",
    "zaijian",
    "duibuqi",          # 对不起
    "meiguanxi",
    "zaoshanghao",   # 早上好
    "wanshanghao",   # 晚上好
    "wanan",     # 晚安
    "zaoan",     #早安
    "cesuo", #厕所
]

SEQ_LEN = 60          # 每段录制60帧
WINDOW = 30           # 实时使用最近30帧
FEATURE_DIM = 128     # 双手关键点 + 左右手是否存在
HIDDEN_SIZE = 128
NUM_LAYERS = 2
DROPOUT = 0.2

EPOCHS = 30
BATCH_SIZE = 16
LR = 1e-3
VAL_RATIO = 0.2
TEST_PERSONS = ["p03"]
VAL_PERSONS = ["p02"]

CONF_THRESHOLD = 0.60
VOTE_SIZE = 5
MAX_EMPTY_FRAMES = 15

MODEL_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)
