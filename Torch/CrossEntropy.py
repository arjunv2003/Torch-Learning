import torch
import torch.nn as nn
import numpy as np

loss = nn.CrossEntropyLoss()

y = torch.tensor([0])

y_pred_good = torch.tensor([[2.0, 1.0, 0.1]])
y_pred_bad = torch.tensor([[0.5, 2.0, 0.3]])

l1 = loss(y_pred_good, y)
l2 = loss(y_pred_bad, y)

print(l1.item())
print(l2.item())
