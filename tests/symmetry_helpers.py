"""Small site symmetries for tests."""

from autodpd.odyssey.sites import check_permutations


def permutations_from_mirror_map(mirror_map):
    """The symmetry of a mirror map {site: its twin} as site permutations: the identity and the mirror."""
    n_sites = len(mirror_map)
    identity = tuple(range(n_sites))
    mirror = tuple(mirror_map[i] for i in range(n_sites))
    return check_permutations([identity] if mirror == identity else [identity, mirror], n_sites)
