"""Déploiements Prefect : planification quotidienne des flows du pipeline."""

from prefect import serve
from prefect.schedules import Cron

# adapte les noms importés à ceux de tes flows dans pipeline_prefect.py
from pipeline_prefect import all_flow, train_flow, evaluate_flow, code_flow

if __name__ == "__main__":
    daily_2am = Cron("0 2 * * *", timezone="Africa/Tunis")  # tous les jours à 02:00

    deploy_all = all_flow.to_deployment(
        name="ml-pipeline-all",
        schedule=daily_2am,
        tags=["full-pipeline", "mlops"],
    )
    deploy_train = train_flow.to_deployment(
        name="ml-pipeline-train",
        tags=["training", "mlops"],
    )
    deploy_evaluate = evaluate_flow.to_deployment(
        name="ml-pipeline-evaluate",
        tags=["evaluation", "mlops"],
    )
    deploy_code = code_flow.to_deployment(
        name="ml-pipeline-code",
        tags=["code-quality", "mlops"],
    )

    serve(deploy_all, deploy_train, deploy_evaluate, deploy_code)
