"""Run the existing MolmoBot trainer with the local optimizer-resume adapter."""
from pathlib import Path
import json
import os
import runpy

from lrl_molmospaces_extensions.training.resume import install_resume_adapter


if __name__ == '__main__':
    install_resume_adapter()
    recipe = json.loads(os.environ.get('LRL_HOUSE_TRAIN_RECIPE_JSON', '{}'))
    if recipe.get('training', {}).get('input_audit'):
        from lrl_molmospaces_extensions.training.inputs import install_input_audit
        install_input_audit(recipe)
    trainer = Path(__file__).resolve().parents[1] / 'MolmoBot/MolmoBot/launch_scripts/train_molmobot.py'
    runpy.run_path(str(trainer), run_name='__main__')
