
from pygrabber.dshow_graph import FilterGraph

graph = FilterGraph()

devices = graph.get_input_devices()

print("\nAVAILABLE CAMERA DEVICES")
print("------------------------")

for index, name in enumerate(devices):
    print(f"Index {index}: {name}")

print("\nCamera detection completed.")
