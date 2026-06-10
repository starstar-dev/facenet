import sys
import os
import torch

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import cfg
from datasets.make_dataloader import make_dataloader
from model.make_model import make_model

cfg.merge_from_file("/home/asus/projects/facenet/configs/WMVeID863/facenet_wmveid863.yml")
cfg.freeze()

train_loader, train_loader_normal, val_loader, num_query, num_classes, cam_num = make_dataloader(cfg)

print("dataloader created")

# 注意：你的项目里 view_num 一般就是 cam_num 或从 dataset 统计出的 num_views
# 如果你原训练脚本里有专门的 view_num，就用原来的
view_num = cam_num

model = make_model(cfg, num_class=num_classes, camera_num=cam_num, view_num=view_num)
model = model.cuda()
model.eval()

print("model created")

for batch in train_loader:
    img1, img2, img3, pid, camid, viewid, flare = batch

    print("img1 shape:", img1.shape)
    print("img2 shape:", img2.shape)
    print("img3 shape:", img3.shape)

    img1 = img1.cuda()
    img2 = img2.cuda()
    img3 = img3.cuda()
    pid = pid.cuda()
    flare = flare.cuda()

    with torch.no_grad():
        out = model(img1, img2, img3, pid, flare_label=flare)

    if isinstance(out, tuple):
        print("forward ok, tuple output")
        for i, x in enumerate(out):
            if x is None:
                print(f"out[{i}] = None")
            elif isinstance(x, (list, tuple)):
                print(f"out[{i}] is list/tuple")
            else:
                print(f"out[{i}] shape: {x.shape}")
    else:
        print("forward ok, output shape:", out.shape)

    break