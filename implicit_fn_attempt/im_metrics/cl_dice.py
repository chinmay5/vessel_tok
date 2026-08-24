from __future__ import annotations
import numpy as np
from skimage.morphology import skeletonize
import typing
import torch
from contextlib import contextmanager
from timeit import default_timer
if typing.TYPE_CHECKING:
    from typing import Tuple, List, Dict, Union, Literal, Callable, Generator
    LossOutputName = str
    from torch import Tensor

# See https://stackoverflow.com/a/30024601
@contextmanager
def elapsed_timer() -> Generator[Callable[[],float], None, None]:
    start = default_timer()
    elapser = lambda: default_timer() - start
    yield lambda: elapser()
    end = default_timer()
    elapser = lambda: end-start

class ClDiceMetric(torch.nn.modules.loss._Loss):
    def __init__(self) -> None:
        super().__init__()

    @staticmethod
    def cl_score(v, s):
        """[this function computes the skeleton volume overlap]
        Args:
            v ([bool]): [image]
            s ([bool]): [skeleton]
        Returns:
            [float]: [computed skeleton volume intersection]
        """
        return np.sum(v*s)/np.sum(s)

    @classmethod
    def cl_dice(cls, v_p, v_l):
        """[this function computes the cldice metric]
        Args:
            v_p ([bool]): [predicted image]
            v_l ([bool]): [ground truth image]
        Returns:
            [float]: [cldice metric]
        """
        if len(v_p.shape) == 2:
            tprec = cls.cl_score(v_p, skeletonize(v_l))
            tsens = cls.cl_score(v_l, skeletonize(v_p))
        elif len(v_p.shape) == 3:
            tprec = cls.cl_score(v_p, skeletonize(v_l))
            tsens = cls.cl_score(v_l, skeletonize(v_p))
        else:
            raise RuntimeError("Inputs to cl_dice have wrong shape. Shapes 2 and 3 are supported.")
        return 2 * tprec * tsens / (tprec + tsens)

    def forward(self,
                input,
                target
                ):

        with elapsed_timer() as elapsed_cl_dice:
            cl_dice_metrics = [
                self.cl_dice(input_batch_element.squeeze(0), target_batch_element.squeeze(0))
                for input_batch_element, target_batch_element in zip(input.detach().cpu().numpy(), target.detach().cpu().numpy())
            ]

        batch_size = input.shape[0]
        dic: Dict[LossOutputName, Union[float, torch.Tensor]] = {**{
            'ClDice Metric': float(np.mean(cl_dice_metrics)),
            'ClDice Metric computation time (s)': elapsed_cl_dice() / batch_size
        }}
        metric: float = dic['ClDice Metric'] # type: ignore
        return metric, dic


if __name__ == '__main__':
    # Example usage
    metric = ClDiceMetric()
    input_tensor = torch.rand((2, 1, 64, 64, 64)) > 0.5  # Random binary tensor
    target_tensor = torch.rand((2, 1, 64, 64, 64)) > 0.5  # Random binary tensor
    metric_value, metric_dict = metric(input_tensor, target_tensor)
    print(f"ClDice Metric: {metric_value}, Computation time: {metric_dict['ClDice Metric computation time (s)']}")