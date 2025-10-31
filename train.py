import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import os
import random

print('loading images')

all_imgs = []
all_labels = []

straight_folder = 'dataset/straight'
for f in os.listdir(straight_folder):
    if f.endswith('.jpg') or f.endswith('.png'):
        all_imgs.append(os.path.join(straight_folder, f))
        all_labels.append(0)

left_folder = 'dataset/left'
for f in os.listdir(left_folder):
    if f.endswith('.jpg') or f.endswith('.png'):
        all_imgs.append(os.path.join(left_folder, f))
        all_labels.append(1)

right_folder = 'dataset/right'
for f in os.listdir(right_folder):
    if f.endswith('.jpg') or f.endswith('.png'):
        all_imgs.append(os.path.join(right_folder, f))
        all_labels.append(2)

up_folder = 'dataset/up'
for f in os.listdir(up_folder):
    if f.endswith('.jpg') or f.endswith('.png'):
        all_imgs.append(os.path.join(up_folder, f))
        all_labels.append(3)

down_folder = 'dataset/down'
for f in os.listdir(down_folder):
    if f.endswith('.jpg') or f.endswith('.png'):
        all_imgs.append(os.path.join(down_folder, f))
        all_labels.append(4)

drowsy_folder = 'dataset/drowsy'
for f in os.listdir(drowsy_folder):
    if f.endswith('.jpg') or f.endswith('.png'):
        all_imgs.append(os.path.join(drowsy_folder, f))
        all_labels.append(5)

print('got', len(all_imgs), 'images')

model = models.resnet18(pretrained=False)
model.fc = nn.Linear(512, 6)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('using', device)

model = model.to(device)
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=0.001)

print('starting training')

for epoch in range(10):
    total_loss = 0
    correct = 0
    total = 0
    
    stuff = list(zip(all_imgs, all_labels))
    random.shuffle(stuff)
    
    batch_size = 8
    for i in range(0, len(stuff), batch_size):
        batch = stuff[i:i+batch_size]
        
        batch_imgs = []
        batch_labels = []
        
        for img_path, label in batch:
            img = Image.open(img_path).convert('RGB')
            img = img.resize((224, 224))
            t = transforms.ToTensor()
            img = t(img)
            batch_imgs.append(img)
            batch_labels.append(label)
        
        imgs = torch.stack(batch_imgs).to(device)
        labels = torch.tensor(batch_labels).to(device)
        
        opt.zero_grad()
        out = model(imgs)
        loss = loss_fn(out, labels)
        loss.backward()
        opt.step()
        
        total_loss += loss.item()
        pred = torch.argmax(out, dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
    
    acc = correct / total * 100
    num_batches = len(stuff) // batch_size
    print('epoch', epoch+1, 'loss =', total_loss/num_batches, 'acc =', acc)

torch.save(model.state_dict(), 'model.pth')
print('saved model')
