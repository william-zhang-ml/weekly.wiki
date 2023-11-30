```
class ClassAvgEntropy:
    def __init__(
            self, 
            label_smoothing: int = None,
            focal_gamma: float = None) -> int:
        self.smooth = label_smoothing
        self.focal = focal_gamma
    
    def __call__(self, logits, labels):

        # convert labels to (potentially-smoothed) onehot vectors
        onehot = torch.eye(logits.shape[1])[labels]
        if self.smooth is not None:
            onehot = (1 - self.smooth) * onehot
            onehot = onehot + self.smooth / logits.shape[1]
        
        # convert logits to (potentially-enveloped) log-confidence scores
        soft = logits.softmax(dim=1)
        logsoft = soft.log()
        if self.focal is not None:
            logsoft = (1 - soft) ** self.focal * logsoft
        
        # compute per-sample loss
        loss_vector = -(onehot * logsoft).sum(dim=1)

        # compute class-averaged loss
        loss = 0
        unique_labels = labels.unique()
        for curr_label in unique_labels:
            mask = (labels == curr_label)
            loss = loss + loss_vector[mask].mean()
        loss = loss / len(unique_labels)
        
        return loss


class SumLogitHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.parent_to_child_map = {
            0: [0],
            1: [1, 7],
            2: [2, 5],
            3: [3, 8],
            4: [4, 6, 9]
        }
        for parent_label in range(len(self.parent_to_child_map)):
            assert parent_label in self.parent_to_child_map
        self.summer = torch.zeros(10, self.num_classes)
        for parent, children in self.parent_to_child_map.items():
            self.summer[children, parent] = 1
    
    @property
    def num_classes(self) -> int:
        return len(self.parent_to_child_map)
    
    def forward(self, logits):
        return logits @ self.summer  # (B, 10) x (10, C) -> (B, C)

```