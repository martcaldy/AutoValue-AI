from src.mlp import build_mlp_model
from src.selected_mlp import build_selected_mlp


def test_selected_parameters():
    model = build_selected_mlp()
    net = model.regressor["regressor"]
    assert not hasattr(model, "regressor_")
    assert net.hidden_layer_sizes == (128, 64)
    assert net.learning_rate_init == 0.0005
    assert net.max_iter == 15 and net.n_iter_no_change == 16
    assert net.batch_size == 128 and net.alpha == 0.001
    assert net.random_state == 42
    assert net.activation == "relu" and net.solver == "adam"
    assert not net.early_stopping and not net.shuffle


def test_independent_from_previous_experiments():
    first = build_selected_mlp()
    first.regressor["regressor"].set_params(learning_rate_init=0.01)
    other = build_selected_mlp()
    assert other.regressor["regressor"].learning_rate_init == 0.0005
    assert first.regressor["preprocessing"] is not other.regressor["preprocessing"]
    assert first.transformer is not other.transformer
    assert build_mlp_model(20).regressor["regressor"].learning_rate_init == 0.001

