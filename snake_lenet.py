import torch
from graphviz import Digraph

from lenet import LeNet5Modern

COLS = 4                    # số khối mỗi hàng
DX, DY = 3.2, 2.3           # khoảng cách ngang, dọc (inch)
INPUT_SIZE = (1, 1, 28, 28)

model = LeNet5Modern().eval()

# 1) Chạy thử 1 lần để lấy tên layer và shape thật
blocks = [("Input", str(INPUT_SIZE), "#ffffe0")]

def hook(layer, inputs, output):
    text = f"{tuple(inputs[0].shape)}\n→ {tuple(output.shape)}"
    blocks.append((layer.__class__.__name__, text, "#c1ffc1"))

for layer in model.modules():
    if not list(layer.children()):      # chỉ lấy layer "lá"
        layer.register_forward_hook(hook)

with torch.no_grad():
    out = model(torch.zeros(INPUT_SIZE))
blocks.append(("Output", str(tuple(out.shape)), "#ffffe0"))

# 2) Tự đặt vị trí các khối theo hình con rắn
g = Digraph(engine="neato", format="png")
g.attr(dpi="300", pad="0.1")
g.attr("node", shape="box", style="filled", fixedsize="true",
       width="2.5", height="1.3", fontname="Arial", fontsize="15")
g.attr("edge", penwidth="2")

for i, (name, text, color) in enumerate(blocks):
    row, col = divmod(i, COLS)
    if row % 2 == 1:        # hàng lẻ chạy từ phải sang trái
        col = COLS - 1 - col
    g.node(str(i), f"{name}\n{text}", fillcolor=color,
           pos=f"{col * DX},{-row * DY}!")

for i in range(len(blocks) - 1):
    g.edge(str(i), str(i + 1))

g.render("lenet_snake", cleanup=True)
