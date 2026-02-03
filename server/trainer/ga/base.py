from __future__ import annotations
import math, random
import numpy as np
from typing import Optional
from server.trainer.utils.algo_utils import Structure

class Individual(Structure):
    def __init__(
        self,
        body: np.ndarray,
        connections: np.ndarray,
        label: int,
        controller_params: Optional[np.ndarray] = None,
    ):
        super().__init__(body, connections, label)
        n_cells = int(body.size)  # 5x5なら25

        if controller_params is None:
            base = np.array(
                [
                    random.uniform(0.01, 0.07),       # frequency
                    random.uniform(0.5,  1.5),        # amplitude
                    random.uniform(0.0,  2*math.pi),  # phase
                ],
                dtype=np.float32,
            )
            controller_params = np.tile(base, (n_cells, 1))  # (n_cells,3)
        else:
            controller_params = np.asarray(controller_params, dtype=np.float32)

            # 旧形式 (3,) が来たら (n_cells,3) に拡張
            if controller_params.shape == (3,):
                controller_params = np.tile(controller_params, (n_cells, 1))

        if controller_params.shape != (n_cells, 3):
            raise ValueError(
                f"controller_params shape invalid: {controller_params.shape}, expected ({n_cells},3)"
            )

        self.controller_params = controller_params

        if not hasattr(Individual, "_printed_cp_info"):
            Individual._printed_cp_info = True
            print(self.controller_params.shape, self.controller_params.dtype)
