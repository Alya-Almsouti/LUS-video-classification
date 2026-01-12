import torch.nn as nn
import torchvision.models as models
from models.image_encoder.fpn import *
# from image_encoder.fpn import *

class ResNetUSCL(nn.Module):
    ''' The ResNet feature extractor + projection head + classifier for USCL '''

    def __init__(self, out_dim):
        super(ResNetUSCL, self).__init__()
        self.features = FPNresnet18(True)     
        self.l2 = nn.Linear(256*56*56, out_dim)
        self.l3 = nn.Linear(256*28*28, out_dim)
        self.l4 = nn.Linear(256*14*14, out_dim)
        self.l5 = nn.Linear(256*7*7, out_dim)
        # resnet50fpn 更改 512 为 2048
        self.lf = nn.Linear(512*1*1, out_dim)

        self.linear = nn.Linear(5*out_dim, out_dim)

    def forward(self, x):
        p2, p3, p4, p5, h = self.features(x)
        f2, f3, f4, f5, fp = \
            torch.flatten(p2, start_dim=1), torch.flatten(p3, start_dim=1), torch.flatten(p4, start_dim=1), torch.flatten(p5, start_dim=1), torch.flatten(h, start_dim=1)
        x2 = F.relu(self.l2(f2))
        x3 = F.relu(self.l3(f3))
        x4 = F.relu(self.l4(f4))
        x5 = F.relu(self.l5(f5))
        xf = F.relu(self.lf(fp))

        x = torch.cat((x2,x3,x4,x5,xf), 1)
        x = self.linear(x)
        return x
