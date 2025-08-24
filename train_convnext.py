#!/usr/bin/env python3
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from datasets import load_dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode, RandAugment, RandomErasing
from torch.utils.data import DataLoader, IterableDataset
import timm
from timm.data.mixup import Mixup
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import csv

# -----------------------------------------
# 1. Konfiguration (hart kodiert)
# -----------------------------------------
BATCH_SIZE   = 128
NUM_EPOCHS   = 50
BASE_LR      = 7e-5
# —————————————————————————————
# HIER ANPASSEN für Cars / Flowers / Food:
DATASET_ID   = "tanganke/stanford_cars"  # oder "nkirschi/oxford-flowers" oder "food101" oder "tanganke/stanford_cars" oder "maurice-fp/stanford-dogs"
NUM_CLASSES  = 196                       # 196 für Cars, 102 für Flowers, 101 für Food, 120 für dogs
# —————————————————————————————
DEVICE       = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
LOG_FILE     = f'finetune_log_{DATASET_ID.replace("/", "_")}.csv'
CKPT_PATH    = f'checkpoint_{DATASET_ID.replace("/", "_")}.pth'

# -----------------------------------------
# 2. Transforms (immer gleich)
# -----------------------------------------
train_tf = transforms.Compose([
    transforms.Lambda(lambda img: img.convert("RGB")),
    transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
    transforms.RandomResizedCrop(224, scale=(0.8,1.0)),
    RandAugment(num_ops=2, magnitude=9),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    RandomErasing(p=0.25, scale=(0.02,0.33))
])
val_tf = transforms.Compose([
    transforms.Lambda(lambda img: img.convert("RGB")),
    transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# -----------------------------------------
# 3. Einfacher IterableDataset-Wrapper
# -----------------------------------------
class StreamSplit(IterableDataset):
    def __init__(self, hf_ds, transform):
        self.hf_ds = hf_ds
        self.transform = transform

    def __iter__(self):
        for item in self.hf_ds:
            img = self.transform(item["image"])
            lbl = item["label"]
            yield img, lbl

# -----------------------------------------
# 4. Daten laden (Streaming) & offizielle Splits
# -----------------------------------------
print(f"🚀 Laden {DATASET_ID} via HF (streaming)…")
ds = load_dataset(DATASET_ID, streaming=True)
train_hf = ds["train"]
# wenn "validation" existiert, nimm es, sonst "test"
val_hf   = ds["validation"] if "validation" in ds else ds["test"]

train_ds = StreamSplit(train_hf, train_tf)
val_ds   = StreamSplit(val_hf,   val_tf)

train_loader = DataLoader(
    train_ds, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=0, pin_memory=True, drop_last=True
)
val_loader = DataLoader(
    val_ds, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=0, pin_memory=True
)

# -----------------------------------------
# 5. Modell & Setup
# -----------------------------------------
model = timm.create_model('convnext_tiny', pretrained=True) #swin_tiny_patch4_window7_224, convnext_tiny 
model.reset_classifier(num_classes=NUM_CLASSES)
model.to(DEVICE)

optimizer = optim.AdamW([
    {'params': model.get_classifier().parameters(),     'lr': BASE_LR},
    {'params': [p for n,p in model.named_parameters() if 'head' not in n], 'lr': BASE_LR * 0.1}
], weight_decay=1e-6)

#optimizer = optim.AdamW(
#    model.parameters(),
#    lr=BASE_LR,
#    weight_decay=1e-6)


criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
scaler    = GradScaler()
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)
mixup_fn  = Mixup(
    mixup_alpha=0.8, cutmix_alpha=1.0,
    label_smoothing=0.1, num_classes=NUM_CLASSES
)

# -----------------------------------------
# 6. Resume checkpoint & Logging init
# -----------------------------------------
start_epoch = 1
if DEVICE.type=='cuda':
    torch.cuda.empty_cache()
if os.path.isfile(CKPT_PATH):
    state = torch.load(CKPT_PATH, map_location=DEVICE)
    model.load_state_dict(state['model'])
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    start_epoch = state['epoch'] + 1
    print(f"🔄 Resume from epoch {start_epoch}")

if start_epoch == 1:
    with open(LOG_FILE, 'w', newline='') as f:
        csv.writer(f).writerow(['epoch','lr','train_loss','train_acc','val_loss','val_acc','time_s'])

# -----------------------------------------
# 7. Trainings- und Eval‑Funktionen
# -----------------------------------------
def train_epoch():
    model.train()
    total_loss, total_correct, total = 0.0, 0, 0
    for imgs, lbls in tqdm(train_loader, desc='Train', leave=False):
        imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)
        optimizer.zero_grad()
        if mixup_fn:
            imgs, lbls = mixup_fn(imgs, lbls)
            lbls = lbls.argmax(dim=1)
        with autocast():
            outs = model(imgs); loss = criterion(outs, lbls)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_correct += (outs.argmax(1)==lbls).sum().item()
        total_loss   += loss.item()*imgs.size(0)
        total       += imgs.size(0)
    return total_loss/total, total_correct/total

def eval_epoch(loader):
    model.eval()
    total_loss, total_correct, total = 0.0, 0, 0
    with torch.no_grad():
        for imgs, lbls in tqdm(loader, desc='Eval', leave=False):
            imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)
            with autocast():
                outs = model(imgs); loss = criterion(outs, lbls)
            total_correct += (outs.argmax(1)==lbls).sum().item()
            total_loss   += loss.item()*imgs.size(0)
            total       += imgs.size(0)
    return total_loss/total, total_correct/total

# -----------------------------------------
# 8. Hauptloop
# -----------------------------------------
for epoch in range(start_epoch, NUM_EPOCHS+1):
    t0 = time.time()
    lr = scheduler.get_last_lr()[0]
    print(f"\n🌱 Epoch {epoch}/{NUM_EPOCHS} | LR: {lr:.6f}")
    tr_l, tr_a = train_epoch()
    val_l, val_a = eval_epoch(val_loader)
    dt = time.time() - t0
    print(f"📊 Train: loss={tr_l:.4f}, acc={tr_a:.4f} | 📈 Val: loss={val_l:.4f}, acc={val_a:.4f} | ⏱ {dt:.1f}s")

    scheduler.step()
    with open(LOG_FILE, 'a', newline='') as f:
        csv.writer(f).writerow([epoch, lr, tr_l, tr_a, val_l, val_a, round(dt,1)])
    torch.save({
        'epoch':    epoch,
        'model':    model.state_dict(),
        'optimizer':optimizer.state_dict(),
        'scheduler':scheduler.state_dict()
    }, CKPT_PATH)
