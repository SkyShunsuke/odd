import torch
import torch.nn as nn

from src.flow_matching.path.scheduler import CondOTScheduler, VPScheduler, \
    CosineScheduler, LinearVPScheduler
from src.flow_matching.path import AffineProbPath

import logging
logger = logging.getLogger(__name__)

PRED_TYPES = ['data', 'noise', 'velocity']
LOSS_TYPES = ['data', 'noise', 'velocity']

def build_scheduler(scheduler_name: str, scheduler_params: dict) -> CondOTScheduler:
    """Build scheduler for flow matching.

    Args:
        scheduler_name (str): Name of the scheduler.
        scheduler_params (dict): Parameters for the scheduler.

    Returns:
        CondOTScheduler: Configured scheduler.
    """
    if scheduler_name == 'affine_prob':
        scheduler = CondOTScheduler(**scheduler_params)
        return AffineProbPath(scheduler)
    elif scheduler_name == 'vp':
        scheduler = VPScheduler(**scheduler_params)
        return AffineProbPath(scheduler)
    elif scheduler_name == 'cosine':
        scheduler = CosineScheduler(**scheduler_params)
        return AffineProbPath(scheduler)
    elif scheduler_name == 'linear_vp':
        scheduler = LinearVPScheduler(**scheduler_params)
        return AffineProbPath(scheduler)
    else:
        raise ValueError(f'Unknown scheduler name: {scheduler_name}')

def logit_t(bs: int, device: torch.device, mu=0., sigma=1.) -> torch.Tensor:
    # -- sample t from gaussian
    t = torch.randn(bs, device=device) * sigma + mu
    # -- apply sigmoid
    t = torch.sigmoid(t)
    return t
    
class WrappedModel(nn.Module):
    """A wrapper for the velocity model to handle additional conditioning information."""
    def __init__(self, model: nn.Module, path, pred_type: str, cfg_interval=[0.1, 1.0], cfg_scale=1.0, eps=0.05):
        super(WrappedModel, self).__init__()
        self.model = model
        self.path = path
        self.pred_type = pred_type
        self.cfg_interval = cfg_interval
        self.cfg_scale = cfg_scale
        self.eps = eps

    @staticmethod
    def _batch_time(t: torch.Tensor, batch_size: int, device, dtype) -> torch.Tensor:
        if not torch.is_tensor(t):
            t = torch.as_tensor(t, device=device, dtype=dtype)
        else:
            t = t.to(device=device, dtype=dtype)
        if t.ndim == 0:
            t = t.expand(batch_size)
        if t.ndim != 1 or t.shape[0] != batch_size:
            raise ValueError(
                f"Expected scalar time or shape ({batch_size},), got {tuple(t.shape)}."
            )
        return t
        
    def forward(self, x: torch.Tensor, t: torch.Tensor, y=None, **extras) -> torch.Tensor:
        t = self._batch_time(t, x.shape[0], x.device, x.dtype)
        assert self.cfg_scale == 1.0 or y is not None, "Classifier-free guidance requires conditioning information y."
        
        if self.cfg_scale != 1.0:
            extras.update({'cfg_scale': self.cfg_scale, 'cfg_interval': self.cfg_interval})
            model_out = self.model.forward_with_cfg(x, t, y=y, **extras)
        else:
            model_out = self.model(x, t, y=y, **extras)
        
        if self.pred_type == 'data':
            out = self.data_to_velocity(x, t, model_out)
        elif self.pred_type == 'noise':
            out = self.noise_to_velocity(x, t, model_out)
        else:  # velocity
            out = model_out
        return out

    def noise_to_velocity(self, x_t: torch.Tensor, t: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """Convert noise prediction to velocity field.
        Args:
            x_t (torch.Tensor): The intermediate points along the path.
            t (torch.Tensor): The time steps.
            out (torch.Tensor): The noise prediction from the model.
        Returns:
            torch.Tensor: The velocity field at x_t.
        """
        return self.path.epsilon_to_velocity(epsilon=out, x_t=x_t, t=t)
    
    def data_to_velocity(self, x_t: torch.Tensor, t: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """Convert data prediction to velocity field.
        Args:
            x_t (torch.Tensor): The intermediate points along the path.
            t (torch.Tensor): The time steps.
            out (torch.Tensor): The data prediction from the model.
        Returns:
            torch.Tensor: The velocity field at x_t.
        """
        return self.path.target_to_velocity(x_1=out, x_t=x_t, t=t)

class VelocityField(nn.Module):
    def __init__(self, model: nn.Module, input_sz: tuple, scheduler_name: str,  solver_name: str, \
        pred_type:str='velocity', loss_type:str='velocity', loss_fn:str='mse', train_steps: int = -1, 
        t_scheduler_train: str = 'linear', t_scheduler_infer: str = 'linear', t_mu: float=0.0, t_sigma: float=1.0, \
        cfg_interval: list = [0.1, 1.0], cfg_scale: float = 1.0, div_eps: float=0.05, scheduler_params: dict=None, solver_params: dict = None
    ):
        """Velocity field module for flow matching.
        Args:
            model (nn.Module): The neural network model representing the velocity field.
            input_sz (tuple): The size of the input data.
            scheduler_name (str): The name of the scheduler to use.
            solver_name (str): The name of the solver to use.
            pred_type (str, optional): Type of prediction ('data', 'noise', 'velocity'). Defaults to 'velocity'.
            loss_type (str, optional): Type of loss ('data', 'noise', 'velocity'). Defaults to 'velocity'.
            train_steps (int, optional): Number of training steps. Defaults to -1.
            t_scheduler_train (str, optional): Name of the t scheduler for training. Defaults to 'linear'.
            t_scheduler_infer (str, optional): Name of the t scheduler for inference. Defaults to 'linear'.
            t_mu (float, optional): Mean of the Gaussian distribution for sampling t. Defaults to 0.0.
            t_sigma (float, optional): Standard deviation of the Gaussian distribution for sampling t. Defaults to 1.0.
            cfg_interval (list, optional): Time interval which use classifier-free guidance. Defaults to [0.1, 1.0].
            cfg_scale (int): Cfg scale value. 
            div_eps (float, optional): Epsilon value for numerical stability in velocity calculation. Defaults to 0.05.
            scheduler_params (dict, optional): Additional parameters for the scheduler. Defaults to None.
            solver_params (dict, optional): Additional parameters for the solver. Defaults to None.
        Usage: 
            - initialization
            vf = VelocityField(model, input_sz, scheduler_name, solver_name, scheduler_params, solver_params)
            - training
            loss = vf(x1, y)
            - sampling
            x0 = torch.randn(batch_size, *input_sz).to(device)
            x1 = vf.sample(x0, y, steps=10)
        Assumptions:
            - The model takes input of shape (batch_size, *input_sz) and returns output of the same shape.
            - The scheduler and solver are implemented elsewhere and are compatible with this module.
        """
        assert pred_type in PRED_TYPES, f"pred_type must be one of {PRED_TYPES}"
        assert loss_type in LOSS_TYPES, f"loss_type must be one of {LOSS_TYPES}"
        super(VelocityField, self).__init__()

        self.model = model
        self.input_sz = input_sz
        self.pred_type = pred_type
        self.loss_type = loss_type
        self.loss_fn = loss_fn
        self.cfg_interval = cfg_interval
        self.cfg_scale = cfg_scale
        self.div_eps = div_eps
        self.t_scheduler_train = t_scheduler_train
        self.t_scheduler_infer = t_scheduler_infer
        self.t_mu = t_mu
        self.t_sigma = t_sigma
        self.train_steps = train_steps
        self.scheduler_name = scheduler_name
        self.path = build_scheduler(scheduler_name, scheduler_params or {})

    def _call_model(self, x, t, y=None, *, use_cfg: bool = False, **model_kwargs):
        if use_cfg and self.cfg_scale != 1.0:
            if y is None:
                raise ValueError("Classifier-free guidance requires conditioning labels.")
            if not hasattr(self.model, "forward_with_cfg"):
                raise AttributeError("The wrapped model does not implement forward_with_cfg().")
            extras = dict(model_kwargs)
            extras.update({'cfg_scale': self.cfg_scale, 'cfg_interval': self.cfg_interval})
            return self.model.forward_with_cfg(x, t, y=y, **extras)
        return self.model(x, t, y=y, **model_kwargs)

    def compute_loss(self, x0, x1, path_sample, y=None, **model_kwargs):
        """Compute a representation-consistent affine-path loss."""
        xt = path_sample.x_t
        t = path_sample.t
        v = path_sample.dx_t

        out = self._call_model(xt, t, y=y, **model_kwargs)

        if self.loss_type == 'velocity':
            target = v
            if self.pred_type == 'velocity':
                pred = out
            elif self.pred_type == 'data':
                pred = self.path.target_to_velocity(x_1=out, x_t=xt, t=t)
            elif self.pred_type == 'noise':
                pred = self.path.epsilon_to_velocity(epsilon=out, x_t=xt, t=t)
        elif self.loss_type == 'data':
            target = x1
            if self.pred_type == 'velocity':
                pred = self.path.velocity_to_target(velocity=out, x_t=xt, t=t)
            elif self.pred_type == 'data':
                pred = out
            elif self.pred_type == 'noise':
                pred = self.path.epsilon_to_target(epsilon=out, x_t=xt, t=t)
        elif self.loss_type == 'noise':
            target = x0
            if self.pred_type == 'velocity':
                pred = self.path.velocity_to_epsilon(velocity=out, x_t=xt, t=t)
            elif self.pred_type == 'data':
                pred = self.path.target_to_epsilon(x_1=out, x_t=xt, t=t)
            elif self.pred_type == 'noise':
                pred = out
        else:
            raise NotImplementedError(f"Loss type {self.loss_type} not implemented.")

        if self.loss_fn == 'mse':
            return (pred - target).square().mean()
        raise NotImplementedError(f"Loss function {self.loss_fn} not implemented.")

    def forward(self, x1, y=None, **model_kwargs):
        """Sample a path point and evaluate the configured training objective."""
        bs = x1.shape[0]
        device = x1.device
        x0 = torch.randn_like(x1)

        if self.t_scheduler_train == 'linear':
            if self.train_steps > 0:
                # A discrete uniform grid in [0, 1), avoiding the singular data endpoint.
                indices = torch.randint(self.train_steps, (bs,), device=device)
                t = indices.to(x1.dtype) / self.train_steps
            else:
                t = torch.rand(bs, device=device, dtype=x1.dtype)
        elif self.t_scheduler_train == 'logistic':
            t = logit_t(bs, device, self.t_mu, self.t_sigma).to(x1.dtype)
        elif self.t_scheduler_train in {'ddpm', 'discrete_uniform'}:
            n_steps = self.train_steps if self.train_steps > 0 else 1000
            s = torch.randint(1, n_steps + 1, (bs,), device=device)
            t = 1.0 - s.to(x1.dtype) / n_steps
        else:
            raise NotImplementedError(
                f"t_scheduler_name {self.t_scheduler_train} not implemented."
            )

        path_sample = self.path.sample(t=t, x_0=x0, x_1=x1)
        return self.compute_loss(x0, x1, path_sample, y=y, **model_kwargs)

    def sample(self, x0, y, steps: int, return_intermediate: bool=False, solver_name: str='euler', solver_params: dict=None, start_t: float=0.0, **model_kwargs):
        """Sample from the velocity field using the specified solver.
        Args:
            x0 (torch.Tensor): The starting points.
            y (torch.Tensor): Additional conditioning information.
            steps (int): Number of steps for the solver.
            return_intermediate (bool, optional): Whether to return intermediate results. Defaults to False.
            solver_name (str, optional): The name of the solver to use. Defaults to 'euler'.
            solver_params (dict, optional): Additional parameters for the solver. Defaults to None.
            start_t (float, optional): The starting time for sampling. Defaults to 0.0.
        Returns:
            torch.Tensor: The sampled points.
        Usage: 
            x0 = torch.randn(batch_size, *input_sz).to(device)
            x1 = vf.sample(x0, y, steps=10)  # (batch_size, *input_sz)
            x1_inter = vf.sample(x0, y, steps=10, return_intermediate=True)  # List of intermediate results
        """
        model = WrappedModel(
            self.model,
            self.path,
            self.pred_type,
            cfg_interval=self.cfg_interval,
            cfg_scale=self.cfg_scale,
            eps=self.div_eps,
        )

        # Fixed-step explicit solvers (effective velocity per step is returned
        # when return_intermediate=True).
        if steps <= 0:
            raise ValueError(f"steps must be positive, got {steps}.")
        method = solver_name.lower()
        if method not in {"euler", "midpoint", "heun", "heun2"}:
            raise ValueError(
                f"Unsupported fixed-step solver '{solver_name}'. "
                "Choose one of: euler, midpoint, heun."
            )

        timesteps = torch.linspace(
            start_t, 1.0, steps + 1, device=x0.device, dtype=torch.float32
        )
        v_traj = []
        x_in = x0
        for i in range(steps):
            t_cur_scalar = timesteps[i]
            t_next_scalar = timesteps[i + 1]
            h = (t_next_scalar - t_cur_scalar).to(x_in.dtype)
            t_cur = t_cur_scalar.expand(x_in.shape[0])

            if method == "euler":
                v_eff = model(x_in, t_cur, y=y, **model_kwargs)
            elif method == "midpoint":
                k1 = model(x_in, t_cur, y=y, **model_kwargs)
                t_mid = (0.5 * (t_cur_scalar + t_next_scalar)).expand(x_in.shape[0])
                k2 = model(x_in + 0.5 * h * k1, t_mid, y=y, **model_kwargs)
                v_eff = k2
            else:  # explicit trapezoidal rule / second-order Heun
                k1 = model(x_in, t_cur, y=y, **model_kwargs)
                t_next = t_next_scalar.expand(x_in.shape[0])
                k2 = model(x_in + h * k1, t_next, y=y, **model_kwargs)
                v_eff = 0.5 * (k1 + k2)

            x_in = x_in + h * v_eff
            v_traj.append(v_eff)

        if return_intermediate:
            return x_in, v_traj
        return x_in
    
    def perturb(self, x1, x0, t):
        """Perturb the data points for training.
        Args:
            x1 (torch.Tensor): The ending points.
            x0 (torch.Tensor): The starting points.
            t (torch.Tensor): The time steps.
        Returns:
            torch.Tensor: The perturbed points.
        """
        path_sample = self.path.sample(t=t, x_0=x0, x_1=x1)
        return path_sample.x_t
