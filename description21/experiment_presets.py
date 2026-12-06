"""Controlled ablations for the thesis's second research point.

Every preset keeps the same split, initialization, native SGIN objective and
training budget. Only the named interaction component is changed.
"""

EXPERIMENT_PRESETS = {
    'full': {'interaction-mode': 'qformer', 'disable-language-feedback': False, 'disable-visual-bridge': False},
    'no_language_feedback': {'interaction-mode': 'qformer', 'disable-language-feedback': True, 'disable-visual-bridge': False},
    'no_visual_bridge': {'interaction-mode': 'qformer', 'disable-language-feedback': False, 'disable-visual-bridge': True},
    'no_interaction': {'interaction-mode': 'qformer', 'disable-language-feedback': True, 'disable-visual-bridge': True},
    'residual_bridge': {'interaction-mode': 'residual', 'disable-language-feedback': False, 'disable-visual-bridge': False},
    'no_patch_relations': {'interaction-mode': 'qformer', 'disable-language-feedback': False,
                           'disable-visual-bridge': False, 'patch-context': 'none'},
    'no_score_to_language_gradient': {'interaction-mode': 'qformer', 'disable-language-feedback': False,
                                     'disable-visual-bridge': False, 'score-gradient-mode': 'detached'},
}


def experiment_options(name):
    if name not in EXPERIMENT_PRESETS:
        raise ValueError(f'Unknown preset {name!r}; choose from {list(EXPERIMENT_PRESETS)}')
    return dict(EXPERIMENT_PRESETS[name])
