from abc import abstractmethod, ABC

from omegaconf import DictConfig


class BaseEDN(ABC):
    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg

        self.n_outputs = cfg.n_outputs

        self.lambda_intn = cfg.lambda_intn
        self.lambda_hidden = cfg.lambda_hidden
        self.lambda_output = cfg.lambda_hidden

        assert cfg.W.mode in ["random_init", "load_init"]
        assert cfg.Y.mode in ["sym_W", "tied_W", "random_init", "load_init"]
        assert cfg.pyr_intn.mode in ["sym_W", "tied_W", "random_init", "load_init"]
        assert cfg.intn_pyr.mode in ["sym_Y", "tied_Y", "random_init", "load_init"]

        self.W_mode = cfg.W.mode
        if self.W_mode == "random_init":
            self.W_scale = cfg.W.scale
        elif self.W_mode == "load_init":
            self.W_load_file = cfg.W.load_file

        self.Y_mode = cfg.Y.mode
        if self.Y_mode == "random_init":
            self.Y_scale = cfg.Y.scale
        elif self.Y_mode == "load_init":
            self.Y_load_file = cfg.Y.load_file

        self.pyr_intn_mode = cfg.pyr_intn.mode
        if self.pyr_intn_mode == "random_init":
            self.pyr_intn_scale = cfg.pyr_intn.scale
        elif self.pyr_intn_mode == "load_init":
            self.pyr_intn_load_file = cfg.pyr_intn.load_file

        self.intn_pyr_mode = cfg.intn_pyr.mode
        if self.intn_pyr_mode == "random_init":
            self.intn_pyr_scale = cfg.intn_pyr.scale
        elif self.intn_pyr_mode == "load_init":
            self.intn_pyr_load_file = cfg.intn_pyr.load_file

        self.hidden_activation_function = cfg.hidden_activation_function
        self.output_activation_function = cfg.output_activation_function

        self.forward_noise = getattr(cfg, "forward_noise", None)
        self.use_teacher = cfg.use_teacher

        self.optimiser_info = {
            prefix: cfg
            for prefix, cfg in [
                ("W", getattr(self.cfg.W, "optimiser", None)),
                ("Y", getattr(self.cfg.Y, "optimiser", None)),
                ("pyr_intn", getattr(self.cfg.pyr_intn, "optimiser", None)),
                ("intn_pyr", getattr(self.cfg.intn_pyr, "optimiser", None)),
            ]
        }

        self.W_learning = self.optimiser_info['W'] is not None
        self.Y_learning = self.optimiser_info['Y'] is not None
        self.pyr_intn_learning = self.optimiser_info['pyr_intn'] is not None
        self.intn_pyr_learning = self.optimiser_info['intn_pyr'] is not None

        self.hidden_layer_kwargs = dict(Y_learning=self.Y_learning, pyr_intn_learning=self.pyr_intn_learning,
                                        intn_pyr_learning=self.intn_pyr_learning, lambda_intn=self.lambda_intn,
                                        lambda_hidden=self.lambda_hidden,
                                        activation_function=self.hidden_activation_function)

        self.output_layer_kwargs = dict(lambda_output=self.lambda_output,
                                        activation_function=self.output_activation_function)

        self.loggable_state_types = ['angle_bp', 'angle_fa', 'angle_WY', 'angle_W_pyr_intn', 'angle_Y_intn_pyr',
                                     'grad_norm', 'grad_norm_bp', 'grad_norm_ratio_bp',
                                     'grad_norm_fa', 'grad_norm_ratio_fa',
                                     'event_rate_variance', 'event_rate_derivative_mean', 'event_rate_saturation_factor'
                                     ]

    def _init_parameters(self):
        self._init_W_parameters()
        self._init_Y_parameters()
        self._init_intn_parameters()

    @abstractmethod
    def _init_W_parameters(self):
        pass

    @abstractmethod
    def _init_Y_parameters(self):
        pass

    @abstractmethod
    def _init_intn_parameters(self):
        pass

    @abstractmethod
    def apply_weight_constraints(self):
        pass

    def backward(self, target):
        layers = self.get_layers()
        pyr_soma_t, pyr_soma_rate_t, feedback_scale = layers[-1].backward(target)
        for layer in layers[-2::-1]:
            pyr_soma_t, pyr_soma_rate_t, feedback_scale = layer.backward(pyr_soma_t, pyr_soma_rate_t, feedback_scale)