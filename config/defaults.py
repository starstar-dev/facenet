from yacs.config import CfgNode as CN

# -----------------------------------------------------------------------------
# Convention about Training / Test specific parameters
# -----------------------------------------------------------------------------
# Whenever an argument can be either used for training or for testing, the
# corresponding name will be post-fixed by a _TRAIN for a training parameter,

# -----------------------------------------------------------------------------
# Config definition
# -----------------------------------------------------------------------------

_C = CN()
# -----------------------------------------------------------------------------
# MODEL
# -----------------------------------------------------------------------------
_C.MODEL = CN()
# Using cuda or cpu for training
_C.MODEL.DEVICE = "cuda"
# ID number of GPU
_C.MODEL.DEVICE_ID = '0'
# Name of backbone
_C.MODEL.NAME = 'resnet50'
# Last stride of backbone
_C.MODEL.LAST_STRIDE = 1
# Path to pretrained model of backbone
_C.MODEL.PRETRAIN_PATH = ''

_C.MODEL.FINETUNE_CHOICE = False
_C.MODEL.FINETUNE_PATH = ''
_C.MODEL.USE_FLARE_CONF = False
_C.MODEL.FCE_CONF_MIN = 0.0
_C.MODEL.FCE_CONF_MAX = 0.7

_C.MODEL.TEMPORAL_REPAIR=True
_C.MODEL.TEMPORAL_LEN= 3
_C.MODEL.TEMPORAL_D_STATE=16
_C.MODEL.TEMPORAL_D_CONV=4
_C.MODEL.TEMPORAL_EXPAND= 2
_C.MODEL.TEMPORAL_DROPOUT=0.05
_C.MODEL.TEMPORAL_INIT_SCALE=0.01
_C.MODEL.TEMPORAL_GATE_HIDDEN_RATIO=0.25
_C.MODEL.TEMPORAL_GATE_BIAS= -2.0

_C.MODEL.MAMBA_ENHANCE = False
_C.MODEL.MAMBA_D_STATE = 16
_C.MODEL.MAMBA_D_CONV = 4
_C.MODEL.MAMBA_EXPAND = 2
_C.MODEL.MAMBA_DROPOUT = 0.05
_C.MODEL.MAMBA_INIT_SCALE = 0.01
_C.MODEL.MAMBA_ZERO_MEAN = True


_C.MODEL.MAMBA_GATE_HIDDEN_RATIO= 0.25
_C.MODEL.MAMBA_GATE_BIAS=-2.0

_C.MODEL.FCE_MAMBA=True
_C.MODEL.FCE_MAMBA_AS_CANDIDATE= True

_C.MODEL.FCE_SOFT_ALPHA= 0.10
_C.MODEL.FCE_SOFT_TAU= 0.10
_C.MODEL.FCE_GATE_CAP= 0.80

_C.MODEL.FCE_USE_PATCH_MASK= True
_C.MODEL.FCE_PATCH_SIZE= 16
_C.MODEL.FCE_MASK_BRIGHT_THR= 0.85
_C.MODEL.FCE_MASK_BRIGHT_TAU= 0.05
_C.MODEL.FCE_MASK_DIFF_K= 0.75
_C.MODEL.FCE_MASK_DIFF_TAU= 0.05
_C.MODEL.FCE_MASK_GAIN= 2.0

_C.MODEL.FCE_MAMBA_CAND_ALPHA= 0.15
_C.MODEL.FCE_MAMBA_D_STATE= 16
_C.MODEL.FCE_MAMBA_D_CONV= 4
_C.MODEL.FCE_MAMBA_EXPAND= 2
_C.MODEL.FCE_MAMBA_DROPOUT= 0.05
_C.MODEL.FCE_MAMBA_INIT_SCALE= 0.005
_C.MODEL.FCE_HISTORY_ALPHA= 0.2
_C.MODEL.FCE_USE_CONF= True
_C.MODEL.FCE_USE_HISTORY=True
_C.MODEL.FCE_MAMBA_GAMMA_CAP= 0.0015
_C.MODEL.FCE_LOCAL_SCALE= 0.25
_C.MODEL.FCE_TI_SCALE= 0.7
_C.MODEL.FCE_HIST_SCALE= 0.8
_C.MODEL.FCE_REPAIR_START_EPOCH= 0
_C.MODEL.FCE_REPAIR_WARMUP_EPOCHS= 10
_C.MODEL.FCE_USE_PROMPT= True
_C.MODEL.FCE_TAU= 0.1

_C.MODEL.FCE_PROMPT_ALPHA= 0.1

_C.MODEL.FCE_CLS_ALPHA= 0.0
_C.MODEL.FCE_LATE_ENHANCE= True
_C.MODEL.FCE_LATE_START_EPOCH= 35
_C.MODEL.FCE_LATE_WARMUP_EPOCHS= 45
_C.MODEL.FCE_LATE_MAX_RATIO= 1.25
_C.MODEL.FCE_LATE_MODE= 'linear'
_C.MODEL.FCE_MAMBA_CAND_ALPHA= 0.15
_C.MODEL.SG_MPR=True
_C.MODEL.SG_MPR_D_STATE= 16
_C.MODEL.SG_MPR_D_CONV= 4
_C.MODEL.SG_MPR_EXPAND= 2
_C.MODEL.SG_MPR_DROPOUT=0.05
_C.MODEL.SG_MPR_INIT_SCALE=0.002
_C.MODEL.SG_MPR_GATE_BIAS= -3.0
_C.MODEL.SG_MPR_CLS_ALPHA= 0.015
_C.MODEL.SG_MPR_CONS_LOSS_WEIGHT= 0.01

_C.MODEL.MOE_CLS= True
_C.MODEL.MOE_NUM_EXPERTS= 4
_C.MODEL.MOE_HIDDEN_RATIO= 0.25
_C.MODEL.MOE_ALPHA= 0.01
_C.MODEL.MOE_DROPOUT= 0.05

_C.MODEL.SSAA= True
_C.MODEL.SSAA_CENTER_WEIGHT= 0.02
_C.MODEL.SSAA_PROMPT_WEIGHT= 0.005
_C.MODEL.SSAA_PROMPT_DIV_WEIGHT= 0.001
_C.MODEL.SSAA_PROMPT_MARGIN= 0.2

_C.MODEL.MCPA= True
_C.MODEL.MCPA_ALPHA=0.03
_C.MODEL.MCPA_DROPOUT=0.05
_C.MODEL.MCPA_GATE_BIAS=-3.0

_C.MODEL.LEARNABLE_FUSION= True

_C.MODEL.CLS_CROSS_ATTENTION= False
_C.MODEL.CLS_CROSS_HEADS=4
_C.MODEL.CLS_CROSS_DROPOUT= 0.05
_C.MODEL.CLS_CROSS_INIT_SCALE= 0.02

_C.MODEL.MG_POOL=True
_C.MODEL.MG_ALPHA= 0.05

_C.MODEL.FUSION_RES_LAMBDA=0.02
# Use ImageNet pretrained model to initialize backbone or use self trained model to initialize the whole model
# Options: 'imagenet' , 'self' , 'finetune'
_C.MODEL.PRETRAIN_CHOICE = 'imagenet'

# If train with BNNeck, options: 'bnneck' or 'no'
_C.MODEL.NECK = 'bnneck'
# If train loss include center loss, options: 'yes' or 'no'. Loss with center loss has different optimizer configuration
_C.MODEL.IF_WITH_CENTER = 'no'

_C.MODEL.ID_LOSS_TYPE = 'softmax'
_C.MODEL.ID_LOSS_WEIGHT = 1.0
_C.MODEL.TRIPLET_LOSS_WEIGHT = 1.0
_C.MODEL.FCE = False
_C.MODEL.MCLOSS = False
_C.MODEL.MFMP = False
_C.MODEL.PSEUDO_FCE= False
_C.MODEL.PSEUDO_FCE_START_EPOCH= 15
_C.MODEL.PSEUDO_FCE_WARMUP_EPOCH= 25
_C.MODEL.PSEUDO_FCE_MAX_ALPHA= 0.5
_C.MODEL.SOFT_FCE= True               # 开启闭环 Soft-FCE
_C.MODEL.SOFT_FCE_TAU= 0.1            # sigmoid 温度 (0.05=陡峭, 0.2=平滑)
_C.MODEL.KL_FEEDBACK_TEMP= 1.0        # batch 内 softmax 温度
_C.MODEL.KL_FEEDBACK_START=10        # KL 反馈 warmup 起始 epoch
_C.MODEL.KL_FEEDBACK_WARMUP= 20       # warmup 持续 epoch 数
_C.MODEL.METRIC_LOSS_TYPE = 'triplet'
# If train with multi-gpu ddp mode, options: 'True', 'False'
_C.MODEL.DIST_TRAIN = True
# If train with soft triplet loss, options: 'True', 'False'
_C.MODEL.NO_MARGIN = False
# If train with label smooth, options: 'on', 'off'
_C.MODEL.IF_LABELSMOOTH = 'on'
# If train with arcface loss, options: 'True', 'False'
_C.MODEL.COS_LAYER = False
# Transformer setting
_C.MODEL.DROP_PATH = 0.1
_C.MODEL.DROP_OUT = 0.0
_C.MODEL.ATT_DROP_RATE = 0.0
_C.MODEL.TRANSFORMER_TYPE = 'None'
_C.MODEL.STRIDE_SIZE = [16, 16]


# JPM Parameter
_C.MODEL.JPM = False
_C.MODEL.SHIFT_NUM = 5
_C.MODEL.SHUFFLE_GROUP = 2
_C.MODEL.DEVIDE_LENGTH = 4
_C.MODEL.RE_ARRANGE = True

# SIE Parameter
_C.MODEL.SIE_COE = 3.0
_C.MODEL.SIE_CAMERA = False
_C.MODEL.SIE_VIEW = False

# -----------------------------------------------------------------------------
# INPUT
# -----------------------------------------------------------------------------
_C.INPUT = CN()
# Size of the image during training
_C.INPUT.SIZE_TRAIN = [128, 256]
# Size of the image during test
_C.INPUT.SIZE_TEST = [128, 256]
# Random probability for image horizontal flip
_C.INPUT.PROB = 0.5
# Random probability for random erasing
_C.INPUT.RE_PROB = 0.5
# Values to be used for image normalization
_C.INPUT.PIXEL_MEAN = [0.485, 0.456, 0.406]
# Values to be used for image normalization
_C.INPUT.PIXEL_STD = [0.229, 0.224, 0.225]
# Value of padding size
_C.INPUT.PADDING = 10

# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------
_C.DATASETS = CN()
# List of the dataset names for training, as present in paths_catalog.py
_C.DATASETS.NAMES = ('market1501')
# Root directory where datasets should be used (and downloaded if not found)
_C.DATASETS.ROOT_DIR = ('../data')


# -----------------------------------------------------------------------------
# DataLoader
# -----------------------------------------------------------------------------
_C.DATALOADER = CN()
# Number of data loading threads
_C.DATALOADER.NUM_WORKERS = 8
# Sampler for data loading
_C.DATALOADER.SAMPLER = 'softmax'
# Number of instance for one batch
_C.DATALOADER.NUM_INSTANCE = 16

# ---------------------------------------------------------------------------- #
# Solver
# ---------------------------------------------------------------------------- #
_C.SOLVER = CN()
# Name of optimizer
_C.SOLVER.OPTIMIZER_NAME = "Adam"
# Number of max epoches
_C.SOLVER.MAX_EPOCHS = 100
# Base learning rate
_C.SOLVER.BASE_LR = 3e-4
# Whether using larger learning rate for fc layer
_C.SOLVER.LARGE_FC_LR = False
# Factor of learning bias
_C.SOLVER.BIAS_LR_FACTOR = 1
# Factor of learning bias
_C.SOLVER.SEED = 1234
# Momentum
_C.SOLVER.MOMENTUM = 0.9
# Margin of triplet loss
_C.SOLVER.MARGIN = 0.3
# Learning rate of SGD to learn the centers of center loss
_C.SOLVER.CENTER_LR = 0.5
# Balanced weight of center loss
_C.SOLVER.CENTER_LOSS_WEIGHT = 0.0005

# Settings of weight decay
_C.SOLVER.WEIGHT_DECAY = 0.0005
_C.SOLVER.WEIGHT_DECAY_BIAS = 0.0005

# decay rate of learning rate
_C.SOLVER.GAMMA = 0.1
# decay step of learning rate
_C.SOLVER.STEPS = (40, 70)
# warm up factor
_C.SOLVER.WARMUP_FACTOR = 0.01
#  warm up epochs
_C.SOLVER.WARMUP_EPOCHS = 5
# method of warm up, option: 'constant','linear'
_C.SOLVER.WARMUP_METHOD = "linear"
_C.SOLVER.WARMUP_EPOCHS= 5          # 新增：前5轮线性热身
_C.SOLVER.LR_SCHEDULER= 'cosine'    # 新增：指定学习率调度器为余弦退火
_C.SOLVER.COSINE_T_MAX= 120         # 新增：余弦周期 = 总轮数120
_C.SOLVER.COSINE_MIN_LR= 1e-6       # 新增：学习率下限 1e-6
_C.SOLVER.COSINE_MARGIN = 0.5
_C.SOLVER.COSINE_SCALE = 30

# epoch number of saving checkpoints
_C.SOLVER.CHECKPOINT_PERIOD = 10
# iteration of display training log
_C.SOLVER.LOG_PERIOD = 100
# epoch number of validation
_C.SOLVER.EVAL_PERIOD = 10
# Number of images per batch
# This is global, so if we have 8 GPUs and IMS_PER_BATCH = 128, each GPU will
# contain 16 images per batch
_C.SOLVER.IMS_PER_BATCH = 64

# ---------------------------------------------------------------------------- #
# TEST
# ---------------------------------------------------------------------------- #

_C.TEST = CN()
# Number of images per batch during test
_C.TEST.IMS_PER_BATCH = 128
# If test with re-ranking, options: 'True','False'
_C.TEST.RE_RANKING = False
# Path to trained model
_C.TEST.WEIGHT = ""
# Which feature of BNNeck to be used for test, before or after BNNneck, options: 'before' or 'after'
_C.TEST.NECK_FEAT = 'after'
# Whether feature is nomalized before test, if yes, it is equivalent to cosine distance
_C.TEST.FEAT_NORM = 'yes'

# Name for saving the distmat after testing.
_C.TEST.DIST_MAT = "dist_mat.npy"
# Whether calculate the eval score option: 'True', 'False'
_C.TEST.EVAL = False
# ---------------------------------------------------------------------------- #
# Misc options
# ---------------------------------------------------------------------------- #
# Path to checkpoint and saved log of trained model
_C.OUTPUT_DIR = ""

_C.IC_param = 1.0
_C.BI_param = 1.0

_C.SAVE_DIR = ""
_C.Description=""