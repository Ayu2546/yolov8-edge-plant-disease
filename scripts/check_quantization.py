from collections import Counter
import onnx

model = onnx.load(
    "runs/classify/yolov8n-cls/weights/best_int8.onnx"
)

operators = Counter(
    node.op_type for node in model.graph.node
)

print(operators)