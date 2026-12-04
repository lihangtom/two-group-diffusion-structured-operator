
"""Regenerate reported core values after independent verification of their raw inputs."""
import json
from pathlib import Path
from evidence import registry, js, ROOT
from v5_evidence import Q
from v5_audit import run_v5
from booster_evidence import values
from booster_audit import run_booster
from primary_checks import CHECKS,linear,hotcheck
from check_tables import verify_tables

TOP=Path(__file__).resolve().parent

def run():
    linear();hotcheck();v5=run_v5();b=run_booster()
    claims=json.loads((TOP/'paper_claims.json').read_bytes())
    reg={**registry(),**values()}
    from v5_evidence import timing
    a=timing('M5','graph')
    assert a.n.nunique()==1
    reg['bst_v5timed']=dict(value=str(a.n.iloc[0]))
    for k,row in claims.items():
        assert reg[k]['value']==row['value'],(k,reg[k]['value'],row['value'])
    split=js(Q/'blind_manifest.json')
    keys=set(split['material_keys'])
    assert len(keys)==len(split['material_keys']) and set(split['center_keys'])<=keys
    for rel in split['excluded']:
        other=js(ROOT/rel)
        assert keys.isdisjoint(other['material_keys']) and keys.isdisjoint(other['center_keys']),rel
    return dict(primary_scalar_checks=int(sum(CHECKS.values())),
                v5_scalar_checks=int(v5['asserted_items']),booster_scalar_checks=int(b['checked_items']),
                core_value_concordance=len(claims),regenerated_tables=verify_tables(),
                v5_exclusion_manifests=len(split['excluded']),batch_limit=b['batch_limit'])
