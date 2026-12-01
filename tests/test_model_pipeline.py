"""Exemple de test unitaire."""
import model_pipeline


def test_functions_exist():
    for name in (
        "prepare_data",
        "train_model",
        "save_model",
        "load_model",
        "evaluate_model",
    ):
        assert callable(getattr(model_pipeline, name))
