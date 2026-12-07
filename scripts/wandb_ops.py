#!/usr/bin/env python
"""
Small W&B helpers used by the CI pipeline runner.

  python scripts/wandb_ops.py info            # print entity and project URL
  python scripts/wandb_ops.py make_public     # set the project visibility to public
  python scripts/wandb_ops.py tag_reference   # alias clean_sample.csv:latest as "reference"
  python scripts/wandb_ops.py promote_best    # alias the best random_forest_export as "prod"
"""
import os
import sys

import wandb

PROJECT = os.environ.get("WANDB_PROJECT", "nyc_airbnb")


def _api():
    api = wandb.Api(timeout=60)
    entity = os.environ.get("WANDB_ENTITY") or api.default_entity
    return api, entity


def info():
    api, entity = _api()
    print(f"entity={entity}")
    print(f"project_url=https://wandb.ai/{entity}/{PROJECT}")


def make_public():
    api, entity = _api()
    mutation = wandb.apis.public.gql(
        """
        mutation UpsertModel($name: String!, $entityName: String!, $access: String) {
          upsertModel(input: {name: $name, entityName: $entityName, access: $access}) {
            model { name access }
          }
        }
        """
    )
    res = api.client.execute(
        mutation, variable_values={"name": PROJECT, "entityName": entity, "access": "USER_READ"}
    )
    print("project access:", res["upsertModel"]["model"])


def tag_reference():
    api, entity = _api()
    art = api.artifact(f"{entity}/{PROJECT}/clean_sample.csv:latest")
    if "reference" not in art.aliases:
        art.aliases.append("reference")
        art.save()
    print(f"clean_sample.csv:{art.version} aliases={art.aliases}")


def promote_best():
    """Pick the train_random_forest run with the lowest validation MAE and alias its model as prod."""
    api, entity = _api()
    runs = api.runs(f"{entity}/{PROJECT}", filters={"jobType": "train_random_forest", "state": "finished"})
    scored = [r for r in runs if "mae" in r.summary]
    if not scored:
        sys.exit("no finished train_random_forest runs with an mae summary")
    best = min(scored, key=lambda r: r.summary["mae"])
    print(f"best run {best.name} ({best.id}): mae={best.summary['mae']:.3f} r2={best.summary.get('r2', 0):.4f}")
    print(f"best config: max_tfidf_features={best.config.get('max_tfidf_features')}")
    models = [a for a in best.logged_artifacts() if a.type == "model_export"]
    if not models:
        sys.exit("best run logged no model_export artifact")
    model = models[0]
    if "prod" not in model.aliases:
        model.aliases.append("prod")
        model.save()
    print(f"{model.name} aliases={model.aliases}")
    for r in sorted(scored, key=lambda r: r.summary["mae"]):
        print(f"  {r.name:30s} mae={r.summary['mae']:.3f} r2={r.summary.get('r2', 0):.4f}")


if __name__ == "__main__":
    {"info": info, "make_public": make_public, "tag_reference": tag_reference,
     "promote_best": promote_best}[sys.argv[1]]()
