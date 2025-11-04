from abc import abstractmethod, ABC

from omegaconf import DictConfig


class BaseBurstprop(ABC):
    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg

        self.n_outputs = cfg.n_outputs
        self.p_baseline = cfg.p_baseline
        self.error_scale = cfg.error_scale
        assert 0 < self.error_scale <= 1.0

        self.W_mode = cfg.W.mode
        assert self.W_mode in ["random_init", "load_init"]

        if self.W_mode == "random_init":
            self.W_scale = cfg.W.scale
        elif self.W_mode == "load_init":
            self.W_load_file = cfg.W.load_file

        assert cfg.Y.mode in ["sym_W", "tied_W", "random_init"]
        assert cfg.rec.mode in ["random_init", "none", "load_init"]

        self.Y_mode = cfg.Y.mode
        self.Y_scale = cfg.Y.scale

        self.rec_mode = cfg.rec.mode
        if self.rec_mode == "random_init":
            self.rec_scale = cfg.rec.scale
        elif self.rec_mode == "load_init":
            self.rec_load_file = cfg.rec.load_file

        self.rec_input = self.rec_mode != 'none'

        self.forward_noise = getattr(cfg, "forward_noise", None)
        self.use_teacher = cfg.use_teacher

        self.optimiser_info = {
            prefix: cfg
            for prefix, cfg in [
                ("W", getattr(self.cfg.W, "optimiser", None)),
                ("Y", getattr(self.cfg.Y, "optimiser", None)),
                ("rec", getattr(self.cfg.rec, "optimiser", None)),
            ]
        }

        self.W_learning = self.optimiser_info['W'] is not None
        self.Y_learning = self.optimiser_info['Y'] is not None
        self.rec_learning = self.optimiser_info['rec'] is not None

        self.hidden_activation_function = cfg.hidden_activation_function
        self.output_activation_function = cfg.output_activation_function

        self.hidden_layer_kwargs = dict(p_baseline=self.p_baseline, Y_learning=self.Y_learning,
                                        rec_input=self.rec_input, rec_learning=self.rec_learning,
                                        activation_function=self.hidden_activation_function)
        self.output_layer_kwargs = dict(p_baseline=self.p_baseline, error_scale=self.error_scale,
                                        activation_function=self.output_activation_function)

        self.loggable_state_types = {'angle_bp', 'angle_fa', 'angle_WY',
                                     'grad_norm', 'grad_norm_bp', 'grad_norm_ratio_bp',
                                     'grad_norm_fa', 'grad_norm_ratio_fa',
                                     'burst_prob_change_magnitude', 'burst_prob_change_variance',
                                     'burst_rate_change_magnitude', 'burst_rate_change_variance',
                                     'event_rate_variance', 'event_rate_derivative_mean', 'event_rate_saturation_factor'
                                     }

    def _init_parameters(self):
        self._init_W_parameters()
        self._init_Y_parameters()
        if self.rec_input:
            self._init_rec_parameters()

    @abstractmethod
    def _init_W_parameters(self):
        pass

    @abstractmethod
    def _init_Y_parameters(self):
        pass

    @abstractmethod
    def _init_rec_parameters(self):
        raise NotImplementedError("")

    @abstractmethod
    def apply_weight_constraints(self):
        raise NotImplementedError("")

    def backward(self, target):
        layers = self.get_layers()
        next_burst_rates_t, next_burst_rates, feedback_scale = layers[-1].backward(target)
        for layer in layers[-2::-1]:
            next_burst_rates_t, next_burst_rates, feedback_scale = layer.backward(next_burst_rates_t, next_burst_rates, feedback_scale)