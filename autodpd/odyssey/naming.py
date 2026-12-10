"""Deterministic, fixed-length job naming for beam-search candidates."""

import hashlib


class JobNamer:
    """Builds pyiron job names and decorated structures for a candidate
    (a frozenset of positions into `sites`).

    Job name = defect_name + chemical formula + a fixed-length hash of the site combination,
    so names stay short (~30 characters) however many solutes a configuration has; site labels
    joined into the name would pass the filesystem's filename limit for large n_solute. The
    sites of a job are in the results table ('Site_labels', 'Site_indices'), and
    `name_for_labels` gives the name for a chosen combination.
    """

    def __init__(self, defect_structure, indices, sites, solute, defect_name):
        self.defect_structure = defect_structure
        self.indices = indices
        self.sites = sites
        self.solute = solute
        self.defect_name = defect_name
        self._formula_by_n_solute = {}

    def formula(self, n_solute):
        if n_solute not in self._formula_by_n_solute:
            dummy = self.defect_structure.copy()
            dummy.symbols[self.indices[:n_solute]] = self.solute  # only the count matters for the formula
            self._formula_by_n_solute[n_solute] = dummy.get_chemical_formula()
        return self._formula_by_n_solute[n_solute]

    def name_for(self, candidate, n_solute):
        """Returns (job_name, sorted site-position tuple)."""
        site_tuple = tuple(sorted(candidate))
        site_hash = hashlib.md5(str(site_tuple).encode()).hexdigest()[:12]
        raw_name = f"{self.defect_name}_{self.formula(n_solute)}_{site_hash}"
        # sanitized the same way pyiron does internally; the hash itself never
        # contains '-' or '.', this only affects defect_name/formula
        return raw_name.replace("-", "m").replace(".", "d"), site_tuple

    def name_for_labels(self, site_labels):
        """Given site labels (e.g. ['0-3-0', '0--5-0']), return the exact
        job name for that configuration -- for pulling up a specific result
        directly without searching the job table."""
        position_of = {str(label): pos for pos, label in enumerate(self.sites)}
        unknown = [label for label in site_labels if str(label) not in position_of]
        if unknown:
            raise ValueError(f"unknown site label(s) {unknown}; the sites are {list(position_of)}")
        positions = frozenset(position_of[str(label)] for label in site_labels)
        job_name, _ = self.name_for(positions, len(positions))
        return job_name

    def structure_for(self, candidate):
        site_tuple = tuple(sorted(candidate))
        structure = self.defect_structure.copy()
        structure.symbols[self.indices[list(site_tuple)]] = self.solute
        return structure
