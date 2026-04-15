import matplotlib.pyplot as plt

# 读取数据
epochs = []
loss = []
ADE = []
FDE = []
Smooth = []
Curv = []
Kin = []

with open("train_log.txt", "r") as f:
    next(f)  # 跳过表头
    for line in f:
        items = line.strip().split(",")
        epochs.append(int(items[0]))
        loss.append(float(items[1]))
        ADE.append(float(items[2]))
        FDE.append(float(items[3]))
        Smooth.append(float(items[4]))
        Curv.append(float(items[5]))
        Kin.append(float(items[6]))

# 画 loss 曲线
plt.plot(epochs, loss, label='Loss')
plt.plot(epochs, ADE,  label='ADE')
plt.plot(epochs, FDE,  label='FDE')
plt.plot(epochs, Smooth, label='Smooth')
plt.plot(epochs, Curv, label='Curv')
plt.plot(epochs, Kin, label='Kin')

plt.xlabel('Epoch')
plt.ylabel('Value')
plt.legend()
plt.grid(True)
plt.title('Training Losses')
plt.show()
