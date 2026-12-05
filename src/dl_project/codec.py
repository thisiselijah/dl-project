import torch


class Codec:
    def __init__(self, input_size=(1024, 768), stride=4, sigma=2.0) -> None:
        self.stride = stride
        self.sigma = sigma
        self.hm_w = input_size[0] // self.stride
        self.hm_h = input_size[1] // self.stride

    def encode(self, kpts, vis):
        """This method is to encode the ground truth to heatmap format
        - kpts: input-image pixel coords
        - vis : visibility, >0 means labeled
        kpts (K, 2), vis (K, ) -> heatmap (K, hm_h, hm_w), weight (K, )
        """
        
        # Note: view is similar to reshape but coping would not happend  
        k = kpts / self.stride
        xs = torch.arange(self.hm_w, dtype=torch.float32).view(1, 1, self.hm_w)
        ys = torch.arange(self.hm_h, dtype=torch.float32).view(1, self.hm_h, 1)
        x0 = k[:, 0].view(-1, 1, 1)
        y0 = k[:, 1].view(-1, 1, 1)
        heatmap = torch.exp(-((xs - x0) ** 2 + (ys - y0) ** 2) / (2 * self.sigma**2))

        inside = (
            (k[:, 0] >= 0)
            & (k[:, 0] < self.hm_w)
            & (k[:, 1] >= 0)
            & (k[:, 1] < self.hm_h)
        )
        weight = ((vis > 0) & inside).float()
        return heatmap, weight

    def decode(self, heatmaps):
        """This method is to decode the heatmap when evaluation and inference.
        heatmaps (B, K, hm_h, hm_w) -> coords (B, K, 2) input-image coords, maxvals (B, K)
        """
        B, K, H, W = heatmaps.shape
        maxvals, idx = heatmaps.flatten(2).max(-1)  # (B, K)
        
        # 1d indices -> 2d coords
        x = (idx % W).float()
        y = (idx // W).float()

        # quarter offset: shift 0.25 px toward the larger neighbour
        for b in range(B):
            for j in range(K):
                hm = heatmaps[b, j]
                px, py = int(x[b, j]), int(y[b, j])
                if 0 < px < W - 1:
                    x[b, j] += 0.25 * torch.sign(hm[py, px + 1] - hm[py, px - 1])
                if 0 < py < H - 1:
                    y[b, j] += 0.25 * torch.sign(hm[py + 1, px] - hm[py - 1, px])

        coords = torch.stack([x, y], dim=-1) * self.stride  # (B, K, 2)
        return coords, maxvals
