LEVARE_V1_FAMILY = 'levare_v1'
LEVARE_V2_FAMILY = 'levare_v2'
LEVARE_SCHEMAS = {
    LEVARE_V1_FAMILY: 'maichart-levare-v1-checkpoint-v1',
    LEVARE_V2_FAMILY: 'maichart-levare-v2-checkpoint-v1',
}
LEVARE_FAMILIES = tuple(LEVARE_SCHEMAS)
CONTINUOUS_FAMILIES = ('chart_composer_v2', *LEVARE_FAMILIES)
GROUP_LOSSES = ('levare_group_loss', 'levare_recognition_loss', 'levare_selection_group_loss',
                'levare_interaction_loss', 'levare_execution_loss')

PHRASE_WRITER = 'levare_phrase_writer'
PHRASE_SELECTOR = 'levare_phrase_selector'
PHRASE_SCOPES = (PHRASE_WRITER, PHRASE_SELECTOR)

# The same names identify configuration fields, optimizer blocks, state
# dict prefixes and the individual versioned entries in training contracts.
MUSIC_MODULES = {
    'reprise': '乐句呼应学习',
    'phrasing': '采音与动作衔接',
    'motion_reprise': '乐句呼应的相对走向',
    'interval': '落音间隔预判',
    'response': '节奏与时长呼应',
    'partner': '双押配对',
    'alignment': '整组走向',
}


def music_policies():
    """Keep model imports out of the default configuration-only path."""
    from . import intervals, partners, phrasing, relative_motion, reprise, responses
    return dict(reprise=reprise.POLICY, phrasing=phrasing.POLICY, motion_reprise=relative_motion.POLICY,
                interval=intervals.POLICY, response=responses.POLICY, partner=partners.POLICY,
                alignment=relative_motion.SEQUENCE_POLICY)


def group_options(config):
    """Both preview and sampling construct datasets without calling __init__."""
    return {name: True for name in ('parallel_sweeps', 'author_context', 'preparation', *MUSIC_MODULES)
            if getattr(config, 'levare_' + name, False)}


def dataset_type(family):
    if family == LEVARE_V2_FAMILY:
        from .group_data import LevareV2Dataset
        return LevareV2Dataset
    if family == LEVARE_V1_FAMILY:
        from .data import LevareDataset
        return LevareDataset
    if family == 'chart_composer_v2':
        from maichart.composer_v2.stream_data import StreamDataset
        return StreamDataset
    raise ValueError(f'Unknown continuous composer family: {family}')
