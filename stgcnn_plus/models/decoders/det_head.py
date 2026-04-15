import torch
import torch.nn as nn

class DeterministicHead(nn.Module):
    """
    一个简单的自回归解码头：
    - 输入: h [B, N, T, C]，来自 temporal 模块的时序特征
    - 只用最后一个时间步的特征 h[:, :, -1, :] 作为初始状态
    - 用 GRU 在特征空间里滚动 pred_steps 次
    - 每一步通过 Linear 输出一个 [Δx, Δy]
    - 输出: [B, N, T_pred, 2]
    """
    def __init__(self, hidden=256, layers=1, pred_steps=30):
        super().__init__()
        self.pred_steps = pred_steps

        # 用 GRU 在“特征空间”里做自回归
        self.gru = nn.GRU(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True
        )
        self.out = nn.Linear(hidden, 2)

    def forward(self, h):
        """
        h: [B, N, T, C]
        return: [B, N, T_pred, 2]
        """
        B, N, T, C = h.shape

        # 用最后一个历史时间步的特征作为初始状态 [B, N, C]
        state = h[:, :, -1, :]          # [B, N, C]

        # 把 (B, N) 展成一个 batch 维度，方便喂给 GRU
        state = state.reshape(B * N, 1, C)   # [B*N, 1, C]

        preds = []
        hx = None  # GRU 的隐状态

        for _ in range(self.pred_steps):
            # 输入当前 state，得到新的输出和隐状态
            out, hx = self.gru(state, hx)     # out: [B*N, 1, C]
            step_feat = out[:, -1, :]         # [B*N, C]

            # 映射到坐标增量 Δx, Δy
            delta = self.out(step_feat)       # [B*N, 2]

            # 恢复回 [B, N, 2]，append 到预测序列里
            preds.append(delta.view(B, N, 2))

            # 下一步的输入就是当前 step 的特征
            state = step_feat.unsqueeze(1)    # [B*N, 1, C]

        # 把 pred_steps 个 [B, N, 2] 堆叠成 [B, N, T_pred, 2]
        pred = torch.stack(preds, dim=2)
        return pred
