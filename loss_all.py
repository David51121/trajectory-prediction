import matplotlib.pyplot as plt

epochs = []
loss = []

with open("train_log.txt", "r") as f:
    next(f)  # 跳过表头
    for line in f:
        items = line.strip().split(",")
        epochs.append(int(items[0]))
        loss.append(float(items[1]))

plt.figure(figsize=(8,4))
plt.plot(epochs, loss, marker='o')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss Curve')
plt.grid(True)
plt.tight_layout()
plt.show()
