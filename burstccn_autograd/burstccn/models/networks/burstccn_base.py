from abc import abstractmethod, ABC

from omegaconf import DictConfig


class BaseBurstCCN(ABC):
    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg

        self.p_baseline = cfg.p_baseline
        self.error_scale = cfg.error_scale
        assert 0 < self.error_scale <= 1.0

        assert cfg.W.mode in ["random_init", "load_init"]
        assert cfg.Q.mode in ["sym_Y", "tied_Y", "sym_W", "tied_W", "random_init", "load_init"]
        assert cfg.Y.mode in ["sym_Q", "tied_Q", "sym_W", "tied_W", "random_init", "load_init"]

        self.W_mode = cfg.W.mode
        if self.W_mode == "random_init":
            self.W_scale = cfg.W.scale
        elif self.W_mode == "load_init":
            self.W_load_file = cfg.W.load_file
            self.W_scale = cfg.W.scale # default assumed

        self.Y_mode = cfg.Y.mode
        if self.Y_mode in ["sym_Q", "tied_Q", "sym_W", "tied_W", "random_init"]:
            self.Y_scale = cfg.Y.scale
        elif self.Y_mode == "load_init":
            self.Y_load_file = cfg.Y.load_file

        self.Q_mode = cfg.Q.mode
        if self.Q_mode in ["sym_Y", "tied_Y", "sym_W", "tied_W", "random_init"]:
            self.Q_scale = cfg.Q.scale
        elif self.Q_mode == "load_init":
            self.Q_load_file = cfg.Q.load_file

        self.hidden_activation_function = cfg.hidden_activation_function
        self.output_activation_function = cfg.output_activation_function

        self.forward_noise = getattr(cfg, "forward_noise", None)
        self.use_teacher = cfg.use_teacher

        self.optimiser_info = {
            prefix: cfg
            for prefix, cfg in [
                ("W", getattr(self.cfg.W, "optimiser", None)),
                ("Y", getattr(self.cfg.Y, "optimiser", None)),
                ("Q", getattr(self.cfg.Q, "optimiser", None)),
            ]
        }
        self.W_learning = self.optimiser_info['W'] is not None
        self.Y_learning = self.optimiser_info['Y'] is not None
        self.Q_learning = self.optimiser_info['Q'] is not None

        self.hidden_layer_kwargs = dict(p_baseline=self.p_baseline, Y_learning=self.Y_learning,
                                        Q_learning=self.Q_learning, activation_function=self.hidden_activation_function)
        self.output_layer_kwargs = dict(p_baseline=self.p_baseline, error_scale=self.error_scale, activation_function=self.output_activation_function)

        self.loggable_state_types = {'angle_bp', 'angle_fa', 'angle_WY', 'angle_QY', 'grad_norm', 'grad_norm_bp',
                                     'grad_norm_ratio_bp', 'grad_norm_fa', 'grad_norm_ratio_fa',
                                     'apical_magnitude', 'apical_variance',
                                     'burst_prob_change_magnitude', 'burst_prob_change_variance',
                                     'burst_rate_change_magnitude', 'burst_rate_change_variance',
                                     'event_rate_variance', 'event_rate_derivative_mean', 'event_rate_saturation_factor'
                                     }

    def _init_parameters(self):
        self._init_W_parameters()
        self._init_Q_Y_parameters()

    @abstractmethod
    def _init_W_parameters(self):
        pass

    @abstractmethod
    def _init_Q_Y_parameters(self):
        pass

    @abstractmethod
    def apply_weight_constraints(self):
        pass

    def backward(self, target):
        layers = self.get_layers()
        next_burst_rates, next_events_rates, feedback_scale = layers[-1].backward(target)
        for layer in layers[-2::-1]:
            next_burst_rates, next_events_rates, feedback_scale = layer.backward(next_burst_rates, next_events_rates, feedback_scale)


class BaseDalesBurstCCN(BaseBurstCCN, ABC):
    def __init__(self, cfg):
        super().__init__(cfg)

        self.optimiser_info = {
            prefix: cfg
            for prefix, cfg in [
                ("W_direct", getattr(self.cfg.W, "optimiser", None)),
                ("W_from_PV", getattr(self.cfg.W, "optimiser", None)),
                ("Y_from_SST1", getattr(self.cfg.Y, "optimiser", None)),
                ("Y_from_SST2", getattr(self.cfg.Y, "optimiser", None)),
                ("Q_direct", getattr(self.cfg.Q, "optimiser", None)),
                ("Q_from_NDNF", getattr(self.cfg.Q, "optimiser", None)),
            ]
        }