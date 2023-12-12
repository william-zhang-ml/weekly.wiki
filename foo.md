"""
Multi-ontology task heads, loss functions, and metrics.

Consider a set of labels grouped into an ontology of coarser labels.
There can be different but still-valid ontologies.

For example, consider the following labels and ontologies.
Labels -> apple, orange, beet, carrot
Color ontology -> {apple, beet}, {orange, carrot}
Fruit ontology -> {apple, orange}, {beet, carrot}
"""
from typing import Callable, Dict, List
import torch
from torch import nn


def invert_ontology(ontology: Dict[int, List[int]]) -> Dict[int, int]:
    """Invert a "ontology group to members" map.

    Args:
        ontology (Dict[int, List[int]]): ontology group to member labels map

    Returns:
        Dict[int, int]: labels to ontology groupmap
    """
    inverse = {}
    for group, group_labels in ontology.items():
        for label in group_labels:
            inverse[label] = group
    return inverse


MNIST_ONTOLOGY = {
    0: [0],
    1: [1, 7],
    2: [2, 5],
    3: [3, 8],
    4: [4, 6, 9]
}
MNIST_LABEL_TO_GROUP = invert_ontology(MNIST_ONTOLOGY)


def apply_ontology(
    labels: torch.Tensor,
    ontology: Dict[int, List[int]]
) -> torch.Tensor:
    """Map labels to coarser labels according to an ontology.

    Args:
        labels (torch.Tensor): labels to map
        ontology (Dict[int, List[int]]): ontology group to member labels map

    Returns:
        torch.Tensor: mapped labels
    """
    inverse = invert_ontology(ontology)
    return torch.tensor([inverse[int(curr)] for curr in labels])


class FocalEntropyWithSmoothing:
    """Cross-entropy with focal loss envelopes and label smoothing. """
    def __init__(
        self,
        focal_gamma: float = None,
        label_smoothing: float = None
    ) -> None:
        self.focal = focal_gamma
        self.smooth = label_smoothing

    def __call__(
        self,
        soft: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        """Compute cross-entropy.

        Args:
            soft (torch.Tensor): class confidence score.
            labels (torch.Tensor): true class labels

        Returns:
            torch.Tensor: cross-entropy
        """
        assert soft.ndim == 2
        assert labels.ndim == 1

        # apply focal envelope
        logsoft = soft.log()
        if self.focal is not None:
            logsoft = (1 - soft) ** self.focal * logsoft

        # apply label smoothing
        onehot = torch.eye(soft.shape[1])[labels]
        if self.smooth is not None:
            onehot = (1 - self.smooth) * onehot
            onehot = onehot + self.smooth / soft.shape[1]

        return -(onehot * logsoft).sum(dim=1).mean()


class ClassBalancedLoss:
    """Utility class that averages loss by class not by sample. """
    def __init__(self, dependency: Callable) -> None:
        self.loss_func = dependency

    def __call__(
        self,
        output: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        """Compute loss averaged by class.

        Args:
            output (torch.Tensor): network output
            labels (torch.Tensor): class labels

        Returns:
            torch.Tensor: loss
        """
        per_class_loss = []
        for curr_label in labels.unique():
            mask = labels == curr_label
            per_class_loss.append(self.loss_func(output[mask], labels[mask]))
        return torch.stack(per_class_loss).mean()


class OntologyHead(nn.Module):
    """Task head for labels and multiple label ontologies. """
    def __init__(
        self,
        in_features: int,
        num_classes: int,
        ontologies: List[Dict[int, List[int]]]
    ) -> None:
        super().__init__()
        if isinstance(ontologies, dict):
            ontologies = [ontologies]

        self.linear = nn.Linear(in_features, num_classes)
        self.ontologies = ontologies
        self.adders = []
        for ontology in ontologies:
            # convert ontology to a matrix that implements score-adding
            adder = torch.zeros(num_classes, len(ontology))
            for parent, children in ontology.items():
                adder[children, parent] = 1
            self.adders.append(adder)
        
        # sanity check
        for outp in self(torch.rand(10, in_features)):
            assert torch.allclose(outp.sum(dim=1), torch.tensor(1.))

    def forward(self, features: torch.Tensor) -> List[torch.Tensor]:
        """Compute class confidence scores and ontology confidence scores.

        Args:
            features (torch.Tensor): feature vectors from some backbone (B, C)

        Returns:
            List[torch.Tensor]: class and ontology confidence scores
        """
        scores = self.linear(features).softmax(dim=1)
        outputs = [scores]
        for adder in self.adders:
            outputs.append(scores @ adder)
        return outputs

    def compute_loss(
        self,
        outputs: List[torch.Tensor],
        labels: torch.Tensor,
        focal_gamma: float = None,
        label_smoothing: float = None
    ) -> List[torch.Tensor]:
        """_summary_

        Args:
            outputs (List[torch.Tensor]): _description_
            labels (torch.Tensor): _description_
            focal_gamma (float, optional): _description_. Defaults to None.
            label_smoothing (float, optional): _description_. Defaults to None.

        Returns:
            List[torch.Tensor]: _description_
        """
        loss_func = ClassBalancedLoss(
            FocalEntropyWithSmoothing(focal_gamma, label_smoothing)
        )
        losses = []
        losses.append(loss_func(outputs[0], labels))
        for curr_output, ontology in zip(outputs[1:], self.ontologies):
            losses.append(
                loss_func(
                    curr_output,
                    apply_ontology(labels, ontology)
                )
            )
        return losses

    def compute_ontology_metrics(self):
        pass
