from torchview import draw_graph

from mlp import MLP

model = MLP()

model_graph = draw_graph(
    model,
    input_size=(1, 1, 28, 28),
    expand_nested=True,
)

model_graph.visual_graph.render(
    "mlp_architecture",
    format="png",
)
