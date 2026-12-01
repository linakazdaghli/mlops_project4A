import argparse
import subprocess
import sys

from prefect import flow, task, get_run_logger

# Adaptez les imports selon vos fonctions réelles
from model_pipeline import (
    prepare_data,
    train_model,
    save_model,
    load_model,
    evaluate_model,
)
REPO_URL = "https://github.com/linakazdaghli/mlops_project4A.git"
FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]
from pathlib import Path

TEST_DIR = Path("tests")
TEST_FILE = TEST_DIR / "test_model_pipeline.py"


def run(cmd):
    """Exécute une commande shell et lève une erreur si elle échoue."""
    logger = get_run_logger()

    logger.info("Commande : %s", " ".join(cmd))
    subprocess.run(cmd, check=True)




@task(name="Récupérer le projet (git)", retries=2, retry_delay_seconds=10)
def fetch_project():
    logger = get_run_logger()
    if Path(".git").exists():
        run(["git", "pull", "origin", "main"])
    else:
        run(["git", "clone", "-b", "main", REPO_URL, "."])
    logger.info("Projet à jour")
# ---------- Tasks liées aux données / modèle ----------
@task(name="Installer les dépendances")
def install_dependencies():
    run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="Préparation des données")
def prepare():
    return prepare_data()  # retourne X_train, X_test, y_train, y_test


@task(name="Entraînement du modèle")
def train(X_train, y_train):
    return train_model(X_train, y_train)


@task(name="Sauvegarder le modèle")
def save(model, path="model.joblib"):
    save_model(model, path)
    return path


@task(name="Charger le modèle")
def load(path="model.joblib"):
    return load_model(path)


@task(name="Évaluer le modèle")
def evaluate(model, X_test, y_test):
    return evaluate_model(model, X_test, y_test)


# ---------- Tasks liées au code (Étape 04) ----------
@task(name="Formatage du code (black)")
def format_code():
    run([sys.executable, "-m", "black", *FILES])


@task(name="Qualité du code (pylint)")
def quality_code():
    run([sys.executable, "-m", "pylint", *FILES, "--exit-zero"])


@task(name="Sécurité du code (bandit)")
def security_check():
    """Analyse de sécurité limitée aux fichiers du projet."""
    cmd = [sys.executable, "-m", "bandit", "--exit-zero", *FILES]
    print("Commande :", " ".join(cmd))
    subprocess.run(cmd, check=True)


@task(name="Création d'un test unitaire")
def create_unit_test():
    if TEST_FILE.exists():
        return str(TEST_FILE)
    TEST_DIR.mkdir(exist_ok=True)
    TEST_FILE.write_text(
        '"""Exemple de test unitaire."""\n'
        "import model_pipeline\n\n\n"
        "def test_functions_exist():\n"
        "    for name in (\n"
        '        "prepare_data",\n'
        '        "train_model",\n'
        '        "save_model",\n'
        '        "load_model",\n'
        '        "evaluate_model",\n'
        "    ):\n"
        "        assert callable(getattr(model_pipeline, name))\n",
        encoding="utf-8",
    )
    return str(TEST_FILE)


@task(name="Exécution des tests unitaires (pytest)")
def unit_tests():
    run([sys.executable, "-m", "pytest", str(TEST_DIR), "-v"])


# ---------- Flows ----------
@flow(name="install")
def install_flow():
    install_dependencies()


@flow(name="code")
def code_flow():
    fetch_project()
    install_dependencies()
    format_code()
    quality_code()
    security_check()
    create_unit_test()
    unit_tests()


@flow(name="train")
def train_flow():
    X_train, X_test, y_train, y_test = prepare()
    model = train(X_train, y_train)
    save(model)


@flow(name="evaluate")
def evaluate_flow():
    X_train, X_test, y_train, y_test = prepare()
    model = load()
    return evaluate(model, X_test, y_test)


@flow(name="all")
def all_flow():
    code_flow()  # étapes code avant la préparation des données
    X_train, X_test, y_train, y_test = prepare()
    model = train(X_train, y_train)
    save(model)
    return evaluate(model, X_test, y_test)


@flow(name="clean")
def clean_flow():
    run(["rm", "-rf", "__pycache__", ".pytest_cache", "model.joblib"])


# ---------- Lancement en ligne de commande ----------
FLOWS = {
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,  # alias utilisé dans le sujet
    "evaluate": evaluate_flow,
    "code": code_flow,
    "install": install_flow,
    "clean": clean_flow,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
